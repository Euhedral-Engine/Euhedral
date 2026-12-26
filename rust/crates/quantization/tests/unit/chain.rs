//! The chain's contract on the fake device: a stage runs only once the device retired the work before it, a chain
//! holds an admission of the host while it is parked, and an arm that cannot be made parks the state in the lane.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};
use test_host::host_settings;

use euhedral_core::ingest::DeadLetterReason;
use euhedral_gpu::fake::{FakeGpu, FakeStream};
use euhedral_gpu::{Gpu, GpuError, StreamOptions};
use euhedral_graph::LanePool;
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_io::AsyncIoOptions;

use super::{ChainError, ChainPool, Finished, Next, Parts, Stage, Unsettled, chain_pool, start, submit};

const HANG: Duration = Duration::from_secs(60);

#[derive(Debug)]
enum Failure {
    Device,
    Broken,
}

impl From<GpuError> for Failure {
    fn from(_: GpuError) -> Self {
        Failure::Device
    }
}

impl ChainError for Failure {
    fn broken(_: &str) -> Self {
        Failure::Broken
    }
}

struct LaneParts {
    pool: Arc<ChainPool<FakeStream>>,
    unsettled: Unsettled,
}

impl Parts<FakeStream> for LaneParts {
    fn pool(&self) -> &Arc<ChainPool<FakeStream>> {
        &self.pool
    }

    fn unsettled(&mut self) -> &mut Unsettled {
        &mut self.unsettled
    }
}

/// Counts how often it is dropped: what a chain's state owns.
struct Probe(Arc<AtomicUsize>);

impl Drop for Probe {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

type Ended = (FakeStream, LaneParts, Result<u32, Failure>);

struct Rig {
    gpu: Arc<FakeGpu>,
    lanes: Weak<LanePool>,
    host: Arc<HostRuntime>,
    pool: Arc<ChainPool<FakeStream>>,
    stream: Option<FakeStream>,
    parts: Option<LaneParts>,
    letters: Arc<Handoff<DeadLetterReason>>,
    stages: Arc<AtomicUsize>,
}

fn rig() -> Rig {
    let gpu = FakeGpu::new();
    let (lanes, mut streams) = gpu.open_lanes(&["chain"], StreamOptions::default()).unwrap();
    let letters = Handoff::new();
    let seen = Arc::clone(&letters);
    let host = Arc::new(
        HostRuntime::start(&host_settings(), AsyncIoOptions::default(), move |frame, reason| {
            seen.send(reason);
            drop(frame);
        })
        .unwrap(),
    );
    let pool = chain_pool::<FakeStream, _>(&host, &gpu, &lanes).unwrap();
    Rig {
        gpu,
        lanes: Arc::downgrade(&lanes),
        host,
        pool: Arc::clone(&pool),
        stream: Some(streams.remove(0)),
        parts: Some(LaneParts {
            pool,
            unsettled: Unsettled::default(),
        }),
        letters,
        stages: Arc::new(AtomicUsize::new(0)),
    }
}

impl Rig {
    /// Starts a chain of two stages on the lane: the first submits (nothing) and waits, the second ends with 7.
    fn begin(&mut self, probe: Probe) -> Arc<Handoff<Ended>> {
        let ended = Handoff::new();
        let report = Arc::clone(&ended);
        let (first, second) = (Arc::clone(&self.stages), Arc::clone(&self.stages));
        let wait: Stage<LaneParts, Probe, u32, Failure, FakeStream> = Box::new(move |stream, _, _| {
            first.fetch_add(1, Ordering::SeqCst);
            submit(stream, |_| Ok::<(), Failure>(()))?;
            Ok(Next::Wait(Box::new(move |_, _, _| {
                second.fetch_add(1, Ordering::SeqCst);
                Ok(Next::Done(7))
            })))
        });
        start(
            self.stream.take().expect("the lane's stream is home"),
            self.parts.take().expect("the lane's parts are home"),
            probe,
            |stream, parts| (stream, parts),
            Box::new(move |finished: Finished<(FakeStream, LaneParts), u32, Failure>| {
                let (stream, parts) = finished.lane;
                report.send((stream, parts, finished.result));
            }),
            wait,
        );
        ended
    }

    fn home(&mut self, ended: &Arc<Handoff<Ended>>) -> Result<u32, Failure> {
        let (stream, parts, result) = ended.wait(HANG).expect("the chain never ended");
        self.stream = Some(stream);
        self.parts = Some(parts);
        result
    }

    /// Waits until the host's close has run to the lattice, which it does once every layer above it is empty.
    fn drained(&self) {
        let reached = Handoff::new();
        let tell = Arc::clone(&reached);
        assert!(self.host.on_complete(Box::new(move || tell.send(()))).is_ok());
        reached.wait(HANG).expect("the host never drained");
    }
}

#[test]
fn the_next_stage_runs_only_after_the_device_retired_the_work_before_it() {
    let mut rig = rig();
    let ended = rig.begin(Probe(Arc::default()));
    assert_eq!(
        rig.stages.load(Ordering::SeqCst),
        1,
        "the first stage runs at once, the second waits"
    );
    rig.gpu.run_until_idle();
    assert!(matches!(rig.home(&ended), Ok(7)));
    assert_eq!(rig.stages.load(Ordering::SeqCst), 2);
}

#[test]
fn a_graceful_close_waits_for_a_parked_chain() {
    let mut rig = rig();
    let ended = rig.begin(Probe(Arc::default()));
    rig.host.close_gracefully(Instant::now() + HANG);
    // The chain is parked: the host still takes the work its stages spawn.
    assert!(
        rig.host.admit().is_some(),
        "a parked chain does not count for the close"
    );
    rig.gpu.run_until_idle();
    assert!(matches!(rig.home(&ended), Ok(7)));
    rig.drained();
}

#[test]
fn a_chain_started_on_a_drained_host_ends_with_the_refusal_before_its_first_stage() {
    let mut rig = rig();
    rig.host.close_gracefully(Instant::now() + HANG);
    rig.drained();
    let ended = rig.begin(Probe(Arc::default()));
    assert!(matches!(rig.home(&ended), Err(Failure::Broken)));
    assert_eq!(rig.stages.load(Ordering::SeqCst), 0, "no stage ran");
}

#[test]
fn an_unrun_retirement_reaches_dead_letters_and_releases_admission_without_reusing_scratch() {
    let mut rig = rig();
    let dropped = Arc::new(AtomicUsize::new(0));
    let _ended = rig.begin(Probe(Arc::clone(&dropped)));
    rig.host.close_gracefully(Instant::now() + HANG);
    rig.pool.retire.complete();
    rig.drained();
    assert!(matches!(rig.letters.wait(HANG), Ok(DeadLetterReason::SourceCompleted)));
    assert_eq!(
        dropped.load(Ordering::SeqCst),
        0,
        "the chain's scratch was never returned without a retirement ticket"
    );
}

#[test]
fn an_arm_that_is_refused_parks_the_state_until_a_later_retirement() {
    let mut rig = rig();
    let dropped = Arc::new(AtomicUsize::new(0));
    rig.parts.as_mut().unwrap().unsettled().refuse_next_arming();
    let refused = rig.begin(Probe(Arc::clone(&dropped)));
    assert!(matches!(rig.home(&refused), Err(Failure::Device)));
    assert_eq!(rig.parts.as_mut().unwrap().unsettled().len(), 1, "the state is parked");
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "work may still use it");

    let later = rig.begin(Probe(Arc::default()));
    rig.gpu.run_until_idle();
    assert!(matches!(rig.home(&later), Ok(7)));
    assert_eq!(rig.parts.as_mut().unwrap().unsettled().len(), 0);
    assert_eq!(
        dropped.load(Ordering::SeqCst),
        1,
        "the confirmed retirement released it"
    );
}

#[test]
fn a_pool_that_refuses_the_retirement_ends_the_chain_with_the_failure_and_parks_its_state() {
    let mut rig = rig();
    let dropped = Arc::new(AtomicUsize::new(0));
    rig.pool.retire.complete();
    let refused = rig.begin(Probe(Arc::clone(&dropped)));
    assert!(matches!(rig.home(&refused), Err(Failure::Device)));
    assert_eq!(
        rig.stages.load(Ordering::SeqCst),
        1,
        "only the stage that submitted ran"
    );
    assert_eq!(rig.parts.as_mut().unwrap().unsettled().len(), 1, "the state is parked");
    assert_eq!(dropped.load(Ordering::SeqCst), 0, "work may still use it");
}

#[test]
fn dropping_the_chain_pool_ends_its_pool_and_releases_its_lanes() {
    let Rig {
        pool,
        parts,
        host,
        lanes,
        ..
    } = rig();
    let ended = Handoff::new();
    let tell = Arc::clone(&ended);
    let retire = Arc::downgrade(&pool.retire);
    assert!(pool.retire.on_complete(Box::new(move || tell.send(()))).is_ok());
    assert!(!pool.retire.is_closing(), "a pool in use is open");
    assert!(lanes.upgrade().is_some(), "a pool in use holds its lanes");
    drop(parts);
    drop(pool);
    ended.wait(HANG).expect("the pool never ended");
    assert!(
        lanes.upgrade().is_none(),
        "the lanes must be released once the pool reports complete"
    );
    assert!(retire.upgrade().is_none(), "the pool must be released with its lanes");
    drop(host);
}

fn lane_stream() -> FakeStream {
    let (_, mut streams) = FakeGpu::new()
        .open_lanes(&["settle"], StreamOptions::default())
        .unwrap();
    streams.remove(0)
}

/// Stamps the step at which it is dropped.
struct Stamped(Arc<AtomicUsize>, Arc<AtomicUsize>);

impl Drop for Stamped {
    fn drop(&mut self) {
        self.0
            .store(self.1.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
    }
}

#[test]
fn a_settle_calls_its_hook_then_waits_then_releases_the_state() {
    let clock = Arc::new(AtomicUsize::new(0));
    let (hook_at, wait_at, released_at) = (
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let mut unsettled = Unsettled::default();
    unsettled.park(Box::new(Stamped(Arc::clone(&released_at), Arc::clone(&clock))));
    let stamp = |at: &Arc<AtomicUsize>| {
        let (at, clock) = (Arc::clone(at), Arc::clone(&clock));
        move || at.store(clock.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst)
    };

    unsettled.settle_after(stamp(&hook_at), || {
        stamp(&wait_at)();
        true
    });

    let (hook, wait, released) = (
        hook_at.load(Ordering::SeqCst),
        wait_at.load(Ordering::SeqCst),
        released_at.load(Ordering::SeqCst),
    );
    assert!(hook > 0 && wait > 0, "the hook and the wait each ran: {hook}, {wait}");
    assert_eq!(
        (hook, wait, released),
        (1, 2, 3),
        "the hook, then the wait, then the release of the state"
    );
    assert_eq!(unsettled.len(), 0);
}

#[test]
fn a_settle_through_a_stream_runs_its_hook_and_releases_the_state() {
    let dropped = Arc::new(AtomicUsize::new(0));
    let mut unsettled = Unsettled::default();
    unsettled.park(Box::new(Probe(Arc::clone(&dropped))));
    let (seen, calls) = (Arc::clone(&dropped), Arc::new(AtomicUsize::new(0)));
    let counted = Arc::clone(&calls);

    unsettled.settle(&mut lane_stream(), move || {
        assert_eq!(seen.load(Ordering::SeqCst), 0, "the state was released before the hook");
        counted.fetch_add(1, Ordering::SeqCst);
    });

    assert_eq!(calls.load(Ordering::SeqCst), 1, "the hook runs once");
    assert_eq!(dropped.load(Ordering::SeqCst), 1, "the state was released");
    assert_eq!(unsettled.len(), 0);
}

#[test]
fn a_settle_with_nothing_parked_does_not_wait() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);

    Unsettled::default().settle(&mut lane_stream(), move || {
        counted.fetch_add(1, Ordering::SeqCst);
    });

    assert_eq!(calls.load(Ordering::SeqCst), 0, "no wait, so no hook");
}

#[test]
fn a_missing_retirement_parks_both_chains_until_a_confirmed_settlement() {
    let mut rig = rig();
    let drops = Arc::new(AtomicUsize::new(0));
    rig.parts.as_mut().unwrap().unsettled().refuse_next_arming();
    let refused = rig.begin(Probe(Arc::clone(&drops)));
    assert!(matches!(rig.home(&refused), Err(Failure::Device)));

    let missing = rig.begin(Probe(Arc::clone(&drops)));
    rig.lanes.upgrade().unwrap().declare_dead();
    assert!(matches!(rig.home(&missing), Err(Failure::Device)));
    assert_eq!(rig.stages.load(Ordering::SeqCst), 2);
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    let unsettled = rig.parts.as_mut().unwrap().unsettled();
    unsettled.settle_after(|| {}, || false);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    rig.gpu.run_until_idle();
    unsettled.settle_after(|| {}, || true);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}
