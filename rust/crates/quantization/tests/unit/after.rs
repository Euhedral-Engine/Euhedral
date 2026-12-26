//! The marker pool's contract on the fake device: work runs after its marker and not before, and it counts in the
//! host while it is parked.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use test_host::host_settings;

use euhedral_core::frames::{Failure, FrameBox};
use euhedral_core::generics::{AbstractExecutor, LatticeReceiver, LatticeSource, LatticeTerminal};
use euhedral_core::impls::DefaultExecutor;
use euhedral_gpu::fake::{FakeFault, FakeGpu, FakeModule};
use euhedral_gpu::{
    Args, CompileOptions, Gpu, Lane, LaneEnqueue, Launch, Module, Stream, StreamOptions, open_shared_lanes,
};
use euhedral_graph::{LaneId, Marker, WorkPool};
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_io::AsyncIoOptions;

use super::{AfterMarker, WaitOutcome, waiting_spec};

const HANG: Duration = Duration::from_secs(60);

struct Rig {
    gpu: Arc<FakeGpu>,
    host: Arc<HostRuntime>,
    after: Arc<AfterMarker>,
    marker: Marker,
}

/// A marker the device has not reached, and a pool behind it.
fn rig() -> Rig {
    let gpu = FakeGpu::new();
    let lanes = open_shared_lanes(&gpu, &[("after", StreamOptions::default())]).unwrap();
    let host =
        Arc::new(HostRuntime::start(&host_settings(), AsyncIoOptions::default(), |frame, _| drop(frame)).unwrap());
    let after = AfterMarker::new(&host, &gpu, &lanes.queues, 1).unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).expect("lane 0"));
    let ((), marker) = lane.submit_marked(|_| Ok(())).unwrap();
    Rig {
        gpu,
        host,
        after,
        marker,
    }
}

/// Waits until the host's close has run to the lattice, which it does once every layer above it is empty.
fn drained(host: &HostRuntime) {
    let reached = Handoff::new();
    let tell = Arc::clone(&reached);
    assert!(host.on_complete(Box::new(move || tell.send(()))).is_ok());
    reached.wait(HANG).expect("the host never drained");
}

#[test]
fn work_runs_once_the_marker_is_reached_and_not_before() {
    let rig = rig();
    let ran = Arc::new(AtomicUsize::new(0));
    let reply = Handoff::new();
    let (count, tell) = (Arc::clone(&ran), Arc::clone(&reply));
    assert!(rig.after.after(rig.marker, move |ran| {
        count.fetch_add(1, Ordering::SeqCst);
        tell.send(ran);
    }));
    assert_eq!(ran.load(Ordering::SeqCst), 0, "the device has not reached the marker");
    rig.gpu.run_until_idle();
    assert!(reply.wait(HANG).expect("the work never ran"));
    assert_eq!(ran.load(Ordering::SeqCst), 1);
}

#[test]
fn a_graceful_close_waits_for_parked_work() {
    let rig = rig();
    let reply = Handoff::new();
    let tell = Arc::clone(&reply);
    assert!(rig.after.after(rig.marker, move |ran| tell.send(ran)));
    rig.host.close_gracefully(Instant::now() + HANG);
    assert!(rig.host.admit().is_some(), "parked work does not count for the close");
    rig.gpu.run_until_idle();
    assert!(reply.wait(HANG).expect("the work never ran"));
    drained(&rig.host);
}

#[test]
fn a_drained_host_refuses_the_work_and_tells_it_once_that_it_never_ran() {
    let rig = rig();
    rig.host.close_gracefully(Instant::now() + HANG);
    drained(&rig.host);
    let told = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&told);
    assert!(!rig.after.after(rig.marker, move |ran| {
        assert!(!ran);
        count.fetch_add(1, Ordering::SeqCst);
    }));
    assert_eq!(told.load(Ordering::SeqCst), 1);
}

#[test]
fn a_pool_that_refuses_the_offer_tells_the_work_once_that_it_never_ran() {
    let rig = rig();
    rig.after.pool.complete();
    let told = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&told);
    assert!(!rig.after.after(rig.marker, move |ran| {
        assert!(!ran);
        count.fetch_add(1, Ordering::SeqCst);
    }));
    assert_eq!(told.load(Ordering::SeqCst), 1);
}

#[test]
fn work_still_parked_when_the_pool_is_dropped_is_told_it_never_ran_and_frees_the_host() {
    let rig = rig();
    let reply = Handoff::new();
    let tell = Arc::clone(&reply);
    assert!(rig.after.after(rig.marker, move |ran| tell.send(ran)));
    rig.host.close_gracefully(Instant::now() + HANG);
    let Rig { host, after, .. } = rig;
    drop(after);
    assert!(!reply.wait(HANG).expect("the work was never told"));
    drained(&host);
}

#[test]
fn a_marker_from_another_queue_is_refused_even_when_its_lane_matches() {
    let local = rig();
    let foreign = rig();
    assert_eq!(foreign.marker.lane, local.marker.lane);
    let result = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&result);
    let accepted = local.after.after(foreign.marker, move |reached| {
        assert!(!reached);
        count.fetch_add(1, Ordering::SeqCst);
    });
    assert!(!accepted);
    assert_eq!(result.load(Ordering::SeqCst), 1);
}

struct Runner;

impl LatticeTerminal for Runner {
    fn add_upstream(&self, _: Arc<dyn LatticeSource>) {}
}

impl LatticeReceiver for Runner {
    fn push(&self, frame: FrameBox) {
        DefaultExecutor::new().run(frame);
    }

    fn on_complete(&self) {}

    fn on_error(&self, _: Failure) {}
}

fn check_faulted_marker(drain: impl Fn(&dyn LatticeSource)) {
    let gpu = FakeGpu::new();
    gpu.define("illegal", |_, _, _| Err(FakeFault::IllegalAddress));
    let module = FakeModule::from_source(&gpu, "// fake", &CompileOptions::default()).unwrap();
    let bad = module.kernel("illegal").unwrap();
    let (lanes, mut streams) = gpu.open_lanes(&["fault"], StreamOptions::default()).unwrap();
    let stream = &mut streams[0];
    stream
        .submit(|queue| {
            // SAFETY: the fake kernel touches no memory.
            unsafe { queue.launch(&bad, Launch::linear(1, 1), &Args::new()) }
        })
        .unwrap();
    let marker = stream.mark().unwrap();
    let host =
        Arc::new(HostRuntime::start(&host_settings(), AsyncIoOptions::default(), |frame, _| drop(frame)).unwrap());
    let pool = WorkPool::unattached(waiting_spec(&gpu, &lanes, 1)).unwrap();
    let source = Arc::clone(&pool.sources()[0]);
    source.clone().add_downstream(Arc::new(Runner));
    let after = AfterMarker {
        pool,
        host,
        lanes: Arc::clone(&lanes),
    };
    let reply = Handoff::new();
    let tell = Arc::clone(&reply);

    assert!(after.after_outcome(marker, move |outcome| tell.send(outcome)));
    drain(source.as_ref());
    assert!(!reply.is_set(), "the work must wait for the outstanding marker");
    assert!(gpu.step(), "the faulting launch never ran");
    assert!(gpu.poisoned().is_none(), "the timeline has yet to observe the fault");
    assert!(!lanes.is_dead());

    drain(source.as_ref());
    assert_eq!(reply.take(), Some(WaitOutcome::Dead));
    assert!(gpu.poisoned().is_some());
    assert!(
        lanes.reached(marker),
        "the faulted timeline exposes the issued frontier"
    );
}

#[test]
fn a_pushed_wait_observes_a_device_fault_and_never_reports_success() {
    check_faulted_marker(|source| source.request(1));
}

#[test]
fn a_pulled_wait_observes_a_device_fault_without_a_health_check_and_never_reports_success() {
    check_faulted_marker(|source| {
        let executor = DefaultExecutor::new();
        source.pull(&mut |frame| executor.run(frame), &mut |_| false, 1);
    });
}
