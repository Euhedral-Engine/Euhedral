#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "the test thread, not a worker, receives what the tasks tell"
)]
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;
use test_host::host_settings;

use euhedral_core::frames::{Failure, FrameBox, FrameHeader, TypedFrame};
use euhedral_core::generics::{AbstractExecutor, LatticeReceiver, LatticeSource, LatticeTerminal};
use euhedral_core::impls::DefaultExecutor;
use euhedral_core::ingest::{DeadLetterHandle, DeadLetterReason, QueueIngestSink};
use euhedral_graph::testing::{FakeTimeline, StepClock};
use euhedral_graph::{WorkPool, WorkSource};
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_io::AsyncIoOptions;

use super::*;

const COST: Duration = Duration::from_millis(10);
const HANG: Duration = Duration::from_secs(60);

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The downstream of the pool's source: it keeps the frames the pool pushes, and the test runs them as a worker would.
#[derive(Default)]
struct Worker {
    pushed: Mutex<VecDeque<FrameBox>>,
}

impl LatticeTerminal for Worker {
    fn add_upstream(&self, _upstream: Arc<dyn LatticeSource>) {}
}

impl LatticeReceiver for Worker {
    fn push(&self, frame: FrameBox) {
        locked(&self.pushed).push_back(frame);
    }

    fn on_complete(&self) {}

    fn on_error(&self, _error: Failure) {}
}

/// A pool no lattice drives: the test asks it for frames and runs them.
struct Rig {
    tasks: Tasks,
    worker: Arc<Worker>,
    sources: Vec<Arc<WorkSource<EngineTask>>>,
    clock: Arc<StepClock>,
    timeline: Arc<FakeTimeline>,
    poisoned: Arc<AtomicBool>,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl Rig {
    fn new() -> Rig {
        Rig::with_partitions(1)
    }

    fn with_partitions(partitions: usize) -> Rig {
        let clock = StepClock::new();
        let (lanes, mut timelines) = FakeTimeline::pool_stepped(&["lane"], &clock);
        let poisoned = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&poisoned);
        let worker = Arc::new(Worker::default());
        let downstream = Arc::clone(&worker);
        let dead_letters = DeadLetterHandle::new(Arc::new(QueueIngestSink::new()), |_frame, _reason| {});
        let tasks = Tasks::on(
            partitions,
            1,
            dead_letters,
            move || flag.load(Ordering::Acquire),
            move |spec| {
                let pool = WorkPool::unattached(spec)?;
                for source in pool.sources() {
                    Arc::clone(source).add_downstream(Arc::clone(&downstream) as Arc<dyn LatticeReceiver>);
                }
                Ok(pool)
            },
        )
        .expect("the pool is built");
        let sources: Vec<_> = tasks.pool.sources().iter().map(Arc::clone).collect();
        tasks.watch(lanes).expect("the lanes open once");
        Rig {
            tasks,
            worker,
            sources,
            clock,
            timeline: timelines.remove(0),
            poisoned,
            log: Arc::default(),
        }
    }

    /// Runs every frame the pool has ready.
    fn drain(&self) {
        loop {
            for source in &self.sources {
                source.request(1);
            }
            let Some(frame) = locked(&self.worker.pushed).pop_front() else {
                return;
            };
            DefaultExecutor::new().run(frame);
        }
    }

    /// A task that logs `name` when it ran, and nothing when it ended unrun.
    fn logging(&self, name: &'static str) -> impl FnOnce() + Send + 'static {
        let log = Arc::clone(&self.log);
        move || locked(&log).push(name)
    }

    fn ran(&self) -> Vec<&'static str> {
        locked(&self.log).clone()
    }
}

#[test]
fn the_tasks_of_one_chain_reach_one_partition_and_run_in_the_order_they_were_offered() {
    // The pool's partitions are drained one after the other, so a chain whose tasks were spread over two partitions
    // would run out of the order it was offered in.
    let rig = Rig::with_partitions(3);
    let offered: Vec<(usize, usize)> = (0..5).flat_map(|step| (0..8).map(move |chain| (chain, step))).collect();
    let log = Arc::new(Mutex::new(Vec::new()));
    for &(chain, position) in &offered {
        let log = Arc::clone(&log);
        assert!(
            rig.tasks
                .run(Kind::Startup, chain, move || locked(&log).push((chain, position)))
        );
    }
    rig.drain();
    let ran = locked(&log).clone();
    assert_eq!(ran.len(), offered.len(), "a task was lost");
    for chain in 0..8 {
        let positions: Vec<usize> = ran.iter().filter(|(c, _)| *c == chain).map(|&(_, p)| p).collect();
        assert_eq!(positions, [0, 1, 2, 3, 4], "chain {chain} ran out of order");
    }
}

#[test]
fn a_task_behind_a_marker_waits_for_the_lane_and_lets_the_ready_task_of_its_chain_pass() {
    let rig = Rig::new();
    let marker = rig.timeline.submit(COST, &[]);
    assert!(rig.tasks.after(marker, step(Kind::Startup, 0, rig.logging("behind"))));
    assert!(rig.tasks.run(Kind::Startup, 0, rig.logging("ready")));
    rig.drain();
    assert_eq!(rig.ran(), ["ready"], "the lane has not reached the marker");
    rig.clock.advance_by(COST);
    rig.drain();
    assert_eq!(rig.ran(), ["ready", "behind"], "the lane reached the marker");
}

#[test]
fn a_poisoned_device_releases_the_tasks_waiting_on_its_lanes() {
    let rig = Rig::new();
    let marker = rig.timeline.submit(COST, &[]);
    assert!(rig.tasks.after(marker, step(Kind::Startup, 0, rig.logging("behind"))));
    rig.drain();
    assert!(rig.ran().is_empty());
    rig.poisoned.store(true, Ordering::Release);
    // The pool's health check runs when it is asked for a frame; the lanes it declares dead end the wait.
    rig.drain();
    rig.drain();
    assert_eq!(
        rig.ran(),
        ["behind"],
        "the lane never reaches the marker: the task runs to learn of it"
    );
}

#[test]
fn a_task_behind_a_marker_is_refused_before_the_lanes_open() {
    let (_lanes, timelines) = FakeTimeline::pool(&["lane"]);
    let marker = timelines[0].submit(COST, &[]);
    let dead_letters = DeadLetterHandle::new(Arc::new(QueueIngestSink::new()), |_frame, _reason| {});
    let tasks = Tasks::on(1, 1, dead_letters, || false, WorkPool::unattached).expect("the pool is built");
    assert!(!tasks.after(marker, step(Kind::Startup, 0, || {})));
}

#[test]
fn unordered_work_runs_on_the_pool() {
    let rig = Rig::new();
    assert!(rig.tasks.unordered(rig.logging("one")));
    assert!(rig.tasks.unordered(rig.logging("two")));
    rig.drain();
    let mut ran = rig.ran();
    ran.sort_unstable();
    assert_eq!(ran, ["one", "two"]);
}

/// A pool on a real lattice, and the letters its dead-letter handler was given.
struct Live {
    host: HostRuntime,
    tasks: Tasks,
    letters: Arc<Handoff<DeadLetterReason>>,
    clock: Arc<StepClock>,
    timeline: Arc<FakeTimeline>,
}

impl Live {
    fn new() -> Live {
        let settings = host_settings();
        let letters = Handoff::<DeadLetterReason>::new();
        let heard = Arc::clone(&letters);
        let host = HostRuntime::start(&settings, AsyncIoOptions::default(), move |frame, reason| {
            // Dropping the frame tells its work that it never ran.
            drop(frame);
            heard.send(reason);
        })
        .expect("the host starts");
        let clock = StepClock::new();
        let (lanes, mut timelines) = FakeTimeline::pool_stepped(&["lane"], &clock);
        let tasks =
            Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false).expect("the pool attaches");
        tasks.watch(lanes).expect("the lanes open once");
        Live {
            host,
            tasks,
            letters,
            clock,
            timeline: timelines.remove(0),
        }
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.host.close();
    }
}

/// A task that tells `told` whether it ran.
fn telling(told: &Arc<Handoff<bool>>) -> Task {
    let told = Arc::clone(told);
    TypedFrame::new(FrameHeader::new(0), EngineTask::new(move |ran| told.send(ran)))
}

#[test]
fn a_task_an_ended_pool_refuses_goes_to_the_dead_letters_unrun() {
    let live = Live::new();
    let ended = Handoff::<()>::new();
    let signal = Arc::clone(&ended);
    live.tasks
        .on_complete(Box::new(move || signal.send(())))
        .unwrap_or_else(|_| panic!("the pool reports its end once"));
    live.tasks.complete_gracefully();
    assert!(ended.wait(HANG).is_ok(), "the empty pool never ended");
    let told = Handoff::<bool>::new();
    assert!(!live.tasks.offer(telling(&told)), "the pool took no more tasks");
    assert!(
        matches!(live.letters.wait(HANG), Ok(DeadLetterReason::SourceCompleted)),
        "the refused task reached no dead letter"
    );
    assert_eq!(told.wait(HANG).ok(), Some(false), "the refused task ran");
}

#[test]
fn a_task_a_graceful_close_waits_on_runs_before_the_pool_ends() {
    let live = Live::new();
    let told = Handoff::<bool>::new();
    let marker = live.timeline.submit(COST, &[]);
    assert!(live.tasks.after(marker, telling(&told)));
    let ended = Handoff::<()>::new();
    let signal = Arc::clone(&ended);
    live.tasks
        .on_complete(Box::new(move || signal.send(())))
        .unwrap_or_else(|_| panic!("the pool reports its end once"));
    live.tasks.complete_gracefully();
    live.clock.advance_by(COST);
    assert_eq!(told.wait(HANG).ok(), Some(true), "the task behind the marker never ran");
    assert!(ended.wait(HANG).is_ok(), "the pool never ended after its task ran");
}

#[test]
fn a_forced_close_sends_the_tasks_a_pool_holds_to_the_dead_letters_unrun() {
    let live = Live::new();
    let told = Handoff::<bool>::new();
    let marker = live.timeline.submit(COST, &[]);
    assert!(live.tasks.after(marker, telling(&told)));
    live.tasks.complete();
    assert!(
        matches!(live.letters.wait(HANG), Ok(DeadLetterReason::SourceDropped)),
        "the held task reached no dead letter"
    );
    assert_eq!(
        told.wait(HANG).ok(),
        Some(false),
        "the held task was run, or lost without being told"
    );
}

#[test]
fn a_transition_settles_its_owned_state_when_the_body_panics_or_never_runs() {
    use crate::frames::transition;

    let outcomes = Arc::new(Mutex::new(Vec::new()));
    for (state, panics, killed, discarded) in [
        (1, false, false, false),
        (2, true, false, false),
        (3, false, true, false),
        (4, false, false, true),
    ] {
        let outcomes = Arc::clone(&outcomes);
        let mut frame = transition(
            Kind::Startup,
            0,
            state,
            move |state| {
                assert!(!panics, "the body failed");
                *state * 2
            },
            move |state, result| locked(&outcomes).push((state, result)),
        );
        if killed {
            assert!(frame.header_mut().lend_kill_switch(Arc::new(AtomicBool::new(false))));
            frame.kill();
        }
        if discarded {
            drop(frame);
        } else {
            DefaultExecutor::new().run(frame.into_box());
        }
    }
    assert_eq!(*locked(&outcomes), [(1, Some(2)), (2, None), (3, None), (4, None)]);
}
