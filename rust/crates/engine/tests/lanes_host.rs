//! The engine's lane submission on RustEE's shared lanes, on the fake backend: no GPU and no wall clock. A stage's wait
//! and its marked submission (`submit_on`, which `run_stage` is, and what it keeps of a failed submission), the lanes a startup opens, and a graph of two branches
//! run by several workers. Every wait is bounded, so a mutant that hangs fails fast.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "a test file: a failed unwrap is the failure, and the test locks its records and waits, bounded"
)]

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use euhedral_core::frames::{Failure, FrameBox};
use euhedral_core::generics::{AbstractExecutor, LatticeReceiver, LatticeSource, LatticeTerminal};
use euhedral_core::impls::DefaultExecutor;
use euhedral_data_structures::queues::{Consumer, MpmcQueue, Multi, Producer};
use euhedral_gpu::fake::{FakeGpu, FakeKernel, FakeModule, FakeOp, FakeQueue};
use euhedral_gpu::{
    Args, CompileOptions, Enqueue, GraphHold, LaneEnqueue, Launch, Module, Ran, SharedGraphCache, StreamOptions,
    open_shared_lanes,
};
use euhedral_graph::testing::StepClock;
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, EdgeKind, GraphRuntime, LaneId, QuantumOutcome, Stage, StageCx, StageError,
    StageGraph, StageGraphSpec, StageSpec, Submitted,
};
use euhedral_inference_engine::quantum::home::{home_of, lane_for};
use euhedral_inference_engine::quantum::whole::{Launches, Site, run_cached, run_held};
use euhedral_inference_engine::stages::{Unmarked, submit_on};

/// The longest any wait in this file takes.
const BOUND: Duration = Duration::from_secs(20);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A device whose kernels combine words: `combine(a, b, out, op)` writes `out = a + b` for op 0, `a * 2 + b` for op 1,
/// and `out = a + 1` (b ignored) for op 2.
fn gpu() -> Arc<FakeGpu> {
    let gpu = FakeGpu::new();
    gpu.define("combine", |memory, _launch, args| {
        let (a, b, out) = (
            args.read::<u64>(0).unwrap(),
            args.read::<u64>(1).unwrap(),
            args.read::<u64>(2).unwrap(),
        );
        let op = args.read::<u32>(3).unwrap();
        let x = u32::from_le_bytes(memory.bytes_mut(a, 4)?.try_into().unwrap());
        let y = u32::from_le_bytes(memory.bytes_mut(b, 4)?.try_into().unwrap());
        let value = match op {
            0 => x + y,
            1 => x * 2 + y,
            _ => x + 1,
        };
        memory.bytes_mut(out, 4)?.copy_from_slice(&value.to_le_bytes());
        Ok(())
    });
    gpu
}

fn kernel(gpu: &Arc<FakeGpu>) -> FakeKernel {
    FakeModule::from_source(gpu, "combine", &CompileOptions::default())
        .unwrap()
        .kernel("combine")
        .unwrap()
}

fn word(gpu: &FakeGpu, at: u64) -> u32 {
    u32::from_le_bytes(gpu.read(at, 4).try_into().unwrap())
}

fn combine<E: LaneEnqueue<Kernel = FakeKernel>>(
    enqueue: &mut E,
    kernel: &FakeKernel,
    words: [u64; 3],
    op: u32,
) -> Result<(), StageError> {
    // SAFETY: live fake allocations.
    unsafe {
        enqueue.launch(
            kernel,
            Launch::linear(1, 1),
            &Args::new().device(words[0]).device(words[1]).device(words[2]).arg(op),
        )
    }
    .map_err(|error| StageError::Fatal(error.to_string()))
}

/// The receiver of the graph's source: the frames a request delivers wait in its queue for the workers.
struct Collect(Producer<FrameBox, Multi>);

impl LatticeTerminal for Collect {
    fn add_upstream(&self, _upstream: Arc<dyn LatticeSource>) {}
}

impl LatticeReceiver for Collect {
    fn push(&self, frame: FrameBox) {
        assert!(self.0.offer(frame).is_ok(), "the delivery queue has room");
    }

    fn on_complete(&self) {}

    fn on_error(&self, _failure: Failure) {}
}

fn run_frame(frame: FrameBox) {
    DefaultExecutor::new().run(frame);
}

/// A frame the source holds; else a request of it, which delivers its frame to the receiver's queue.
fn refill(source: &dyn LatticeSource) -> Option<FrameBox> {
    let mut frame = None;
    source.pull(&mut |next| frame = Some(next), &mut |_| false, 1);
    if frame.is_none() {
        source.request(1);
    }
    frame
}

/// A quantum: the words its stages combine. `base` is `base`, `base + 4`, ... in the device's memory: the input, the
/// two branches' results and the join's.
struct Batch {
    words: [u64; 4],
}

/// One stage: combines two words into a third on its lane, after the markers the graph says to wait for.
struct Combine {
    kernel: FakeKernel,
    inputs: (usize, usize),
    out: usize,
    op: u32,
    /// How many times the stage was told the lane was busy.
    retries: Arc<AtomicUsize>,
    /// How many stages have submitted their work.
    submitted: Arc<AtomicUsize>,
}

/// The record a stage that has no quantum to keep it in gives `submit_on`.
fn nothing() -> Unmarked {
    Unmarked::new(8)
}

impl Stage<Batch, FakeQueue> for Combine {
    fn run(&self, batch: &Batch, cx: &StageCx<'_, FakeQueue>) -> Result<Submitted, StageError> {
        let lane = cx.lane_handle().expect("a stage with a lane");
        let words = [
            batch.words[self.inputs.0],
            batch.words[self.inputs.1],
            batch.words[self.out],
        ];
        let made = submit_on(&**lane, cx.waits.iter().copied(), &nothing(), |queue| {
            combine(queue, &self.kernel, words, self.op)
        });
        if matches!(made, Err(StageError::Retry)) {
            self.retries.fetch_add(1, Ordering::SeqCst);
        }
        if made.is_ok() {
            self.submitted.fetch_add(1, Ordering::SeqCst);
        }
        made.map(Submitted::marker)
    }
}

/// The graph of a quantum with two branches: `root` (lane 0) writes `in + 1`; `left` (lane 0) and `right` (lane 1)
/// read it; `join` (lane 0) combines them.
struct Rig {
    gpu: Arc<FakeGpu>,
    graph: Arc<StageGraph<Batch, FakeQueue>>,
    frames: Consumer<FrameBox, Multi>,
    source: Arc<dyn LatticeSource>,
    retired: Arc<Mutex<Vec<QuantumOutcome>>>,
    submitted: Arc<AtomicUsize>,
}

fn rig(markers: u32) -> Rig {
    let gpu = gpu();
    let kernel = kernel(&gpu);
    let specs = [("a", markers), ("b", markers)].map(|(name, markers)| {
        (
            name,
            StreamOptions {
                markers,
                ..StreamOptions::default()
            },
        )
    });
    let lanes = open_shared_lanes(&gpu, &specs).unwrap();
    let queue = MpmcQueue::<FrameBox>::bounded(1024);
    let frames: Consumer<FrameBox, Multi> = queue.consumer();
    let mut spec = StageGraphSpec::new();
    let mut stage = |name: &'static str, lane: u16| {
        spec.stage(StageSpec {
            name,
            lanes: vec![LaneId(lane)],
        })
    };
    let (root, left, right, join) = (stage("root", 0), stage("left", 0), stage("right", 1), stage("join", 0));
    for (from, to) in [(root, left), (root, right), (left, join), (right, join)] {
        spec.edge(from, to, EdgeKind::Submission).unwrap();
    }
    let retries = Arc::new(AtomicUsize::new(0));
    let submitted = Arc::new(AtomicUsize::new(0));
    let combine_stage = |inputs: (usize, usize), out: usize, op: u32| {
        Arc::new(Combine {
            kernel: kernel.clone(),
            inputs,
            out,
            op,
            retries: Arc::clone(&retries),
            submitted: Arc::clone(&submitted),
        }) as Arc<dyn Stage<Batch, FakeQueue>>
    };
    let retired = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&retired);
    let graph = StageGraph::new_unattached(
        spec,
        vec![
            // Word 0 holds the input: root writes word 0 + 1 into word 1 ...
            combine_stage((0, 0), 1, 2),
            // ... left writes word 1 * 2 + word 0 into word 2 ... (op 1: a * 2 + b)
            combine_stage((1, 0), 2, 1),
            // ... right writes word 1 + word 0 into word 3 ...
            combine_stage((1, 0), 3, 0),
            // ... and join writes word 2 + word 3 into word 3.
            combine_stage((2, 3), 3, 0),
        ],
        GraphRuntime {
            lanes: Arc::clone(&lanes.pool),
            clock: Clock::wall(),
            retries: Arc::default(),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        move |_batch: Batch, outcome| lock(&log).push(outcome),
    )
    .unwrap();
    let source = graph.source().expect("an unattached graph has a source");
    Arc::clone(&source).add_downstream(Arc::new(Collect(queue.producer())));
    Rig {
        gpu,
        graph,
        frames,
        source,
        retired,
        submitted,
    }
}

impl Rig {
    /// Starts `quanta` quanta whose input words are 1, 2, ... and runs them to retirement with `workers` threads
    /// polling the frames, while this thread runs the device and the completions. Returns what each quantum's join
    /// wrote.
    fn run(&self, quanta: usize, workers: usize) -> Vec<u32> {
        let batches: Vec<[u64; 4]> = (0..quanta)
            .map(|quantum| {
                let base = self.gpu.alloc(16);
                self.gpu.write(base, &(quantum as u32 + 1).to_le_bytes());
                [base, base + 4, base + 8, base + 12]
            })
            .collect();
        let stop = Arc::new(AtomicBool::new(false));
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let (frames, stop) = (self.frames.clone(), Arc::clone(&stop));
                thread::spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        match frames.poll() {
                            Some(frame) => run_frame(frame),
                            None => thread::yield_now(),
                        }
                    }
                })
            })
            .collect();
        for words in &batches {
            assert!(self.graph.start(Batch { words: *words }, [], None).is_ok());
        }
        let deadline = Instant::now() + BOUND;
        while lock(&self.retired).len() < quanta {
            assert!(Instant::now() < deadline, "the quanta did not retire in time");
            if let Some(frame) = refill(&*self.source) {
                run_frame(frame);
            }
            // The device runs only once every stage has submitted: every wait is then enqueued (a marker that has
            // run already is not waited for), and what the log shows of the waits does not depend on timing.
            if self.submitted.load(Ordering::SeqCst) >= 4 * quanta {
                self.gpu.run_until_idle();
            }
            thread::yield_now();
        }
        stop.store(true, Ordering::Release);
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(
            lock(&self.retired)
                .iter()
                .all(|outcome| *outcome == QuantumOutcome::Completed)
        );
        batches.iter().map(|words| word(&self.gpu, words[3])).collect()
    }
}

/// The two-branch quantum on four workers retires and equals what one worker makes: the join reads what both
/// branches wrote, whichever lane they ran on.
///
/// The fake runs the operations of all lanes in the order they were submitted, and a stage is submitted after its
/// predecessors, so the data alone would come out right with no wait at all. The device's log does not: the join, on
/// lane 0, must have waited for the marker of `right`, on lane 1, and `right` for the root's marker on lane 0, and
/// each marker waited for must have been made before the wait was reached. A join that skips its wait leaves no
/// `Await` on lane 0.
#[test]
fn a_two_branch_quantum_on_four_workers_equals_one_worker() {
    let quanta = 24;
    let single = rig(256).run(quanta, 1);
    let four_workers = rig(256);
    let four = four_workers.run(quanta, 4);
    // For input x: root writes x + 1 ... (op 2 of word 0): left = 2 * (x + 1) + x, right = (x + 1) + x, join = both.
    let expected: Vec<u32> = (1..=quanta as u32).map(|x| (2 * (x + 1) + x) + ((x + 1) + x)).collect();
    assert_eq!(single, expected, "one worker");
    assert_eq!(four, expected, "four workers");

    let log = four_workers.gpu.log();
    let waits = |lane: u16| -> Vec<u64> {
        log.iter()
            .filter_map(|op| match op {
                FakeOp::Await { lane: on, value } if *on == lane => Some(*value),
                _ => None,
            })
            .collect()
    };
    // Lane 1 holds `right`'s markers only (one a quantum), so every one of them is waited for by a join on lane 0,
    // after it was made; and `right`'s own wait is for a marker of lane 0.
    let marks: Vec<u64> = log
        .iter()
        .filter_map(|op| match op {
            FakeOp::Mark { lane: 1, value } => Some(*value),
            _ => None,
        })
        .collect();
    assert_eq!(marks.len(), quanta, "one marker of `right` a quantum");
    let join_waits = waits(0);
    for value in marks {
        let made = log.iter().position(|op| *op == FakeOp::Mark { lane: 1, value });
        let reached = log.iter().position(|op| *op == FakeOp::Await { lane: 0, value });
        assert!(
            made.is_some_and(|made| reached.is_some_and(|reached| made < reached)),
            "no join waited for marker {value} of lane 1, after it was made ({} waits on lane 0)",
            join_waits.len()
        );
    }
    assert!(!waits(1).is_empty(), "the right branches wait for the roots");
}

/// A lane whose ring has no free marker answers `Retry`, and nothing was submitted: the launch did not run, and once the
/// lane has completed work the same call goes through.
#[test]
fn a_busy_lane_makes_the_stage_retry_and_submits_nothing() {
    let gpu = gpu();
    let lanes = open_shared_lanes(
        &gpu,
        &[(
            "a",
            StreamOptions {
                markers: 2,
                ..StreamOptions::default()
            },
        )],
    )
    .unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).unwrap());
    // Two markers fill the ring: the device has run neither.
    let first = submit_on(&*lane, [], &nothing(), |_| Ok(())).unwrap();
    submit_on(&*lane, [], &nothing(), |_| Ok(())).unwrap();
    let launched = AtomicUsize::new(0);
    let busy = submit_on(&*lane, [], &nothing(), |_| {
        launched.fetch_add(1, Ordering::SeqCst);
        Ok(())
    });
    assert!(matches!(busy, Err(StageError::Retry)), "{busy:?}");
    assert_eq!(launched.load(Ordering::SeqCst), 0, "the launch did not run");
    // The device runs what the two markers queued and nothing else: the refused call enqueued neither work nor a mark.
    assert_eq!(gpu.run_until_idle(), 2, "nothing was submitted");
    // A marker of the lane's own is never waited for, and once the device has run the work, the stage goes through.
    let marker = submit_on(&*lane, [first], &nothing(), |_| {
        launched.fetch_add(1, Ordering::SeqCst);
        Ok(())
    })
    .unwrap();
    assert_eq!(launched.load(Ordering::SeqCst), 1);
    assert!(marker.value > first.value);
}

/// A launch that fails still publishes its marker, keeps it in the quantum's record, and the stage's error comes back:
/// the kernels it queued before failing are behind that marker.
#[test]
fn a_refused_launch_publishes_its_marker_keeps_it_and_returns_the_stages_error() {
    let gpu = gpu();
    let kernel = kernel(&gpu);
    let words = [gpu.alloc(4), gpu.alloc(4), gpu.alloc(4)];
    let lanes = open_shared_lanes(&gpu, &[("a", StreamOptions::default())]).unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).unwrap());
    let unmarked = Unmarked::new(1);
    assert_eq!(unmarked.latest(LaneId(0)), None);
    let refused = submit_on(&*lane, [], &unmarked, |queue| {
        combine(queue, &kernel, words, 2)?;
        Err(StageError::Corrupt("a bad packet".into()))
    });
    assert!(matches!(refused, Err(StageError::Corrupt(_))), "{refused:?}");
    let kept = unmarked
        .latest(LaneId(0))
        .expect("the failed submission's marker is kept");
    // The marker is on the device queue after the kernel, so a lane ordered behind it is ordered behind the kernel.
    gpu.run_until_idle();
    let log = gpu.log();
    let kernel_at = log.iter().position(|op| matches!(op, FakeOp::Launch { .. })).unwrap();
    let mark_at = log
        .iter()
        .position(|op| *op == FakeOp::Mark { lane: 0, value: kept })
        .expect("the marker was made");
    assert!(kernel_at < mark_at, "{log:?}");
    // A succeeding submission keeps nothing.
    let clean = Unmarked::new(1);
    submit_on(&*lane, [], &clean, |_| Ok(())).unwrap();
    assert_eq!(clean.latest(LaneId(0)), None);
}

/// A launch that panics after it queued work publishes its marker and keeps it, and the panic goes on.
#[test]
fn a_panicking_launch_publishes_its_marker_keeps_it_and_resumes_the_panic() {
    let gpu = gpu();
    let kernel = kernel(&gpu);
    let words = [gpu.alloc(4), gpu.alloc(4), gpu.alloc(4)];
    let lanes = open_shared_lanes(&gpu, &[("a", StreamOptions::default())]).unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).unwrap());
    let unmarked = Unmarked::new(1);
    let caught = catch_unwind(AssertUnwindSafe(|| {
        let _ = submit_on(&*lane, [], &unmarked, |queue| {
            combine(queue, &kernel, words, 2)?;
            panic!("the launch panicked");
        });
    }));
    assert!(caught.is_err(), "the panic is resumed");
    let kept = unmarked.latest(LaneId(0)).expect("the marker is kept");
    gpu.run_until_idle();
    assert!(gpu.log().contains(&FakeOp::Mark { lane: 0, value: kept }));
    // The lane is whole: the next submission goes through, behind the kept marker.
    let next = submit_on(&*lane, [], &Unmarked::new(1), |_| Ok(())).unwrap();
    assert!(next.value > kept);
}

/// Stages run as one submission of a lane end in one marker, and the launches before it queue in order.
#[test]
fn several_launches_in_one_submission_end_in_one_marker() {
    let gpu = gpu();
    let kernel = kernel(&gpu);
    let words = [gpu.alloc(4), gpu.alloc(4), gpu.alloc(4)];
    let lanes = open_shared_lanes(&gpu, &[("a", StreamOptions::default())]).unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).unwrap());
    let first = submit_on(&*lane, [], &nothing(), |_| Ok(())).unwrap();
    let marker = submit_on(&*lane, [], &nothing(), |queue| {
        // out = a + 1 three times over the same word: x = 0 -> 1 -> 2 -> 3 only if run in order.
        combine(queue, &kernel, [words[2], words[1], words[2]], 2)?;
        combine(queue, &kernel, [words[2], words[1], words[2]], 2)?;
        combine(queue, &kernel, [words[2], words[1], words[2]], 2)
    })
    .unwrap();
    assert_eq!(marker.value, first.value + 1, "one marker for the three launches");
    assert_eq!(gpu.run_until_idle(), 5, "two markers and three kernels");
    assert_eq!(word(&gpu, words[2]), 3);
}

/// A fixed start time for the quantum with `id`, so the tests do not depend on a clock.
fn clock_of(id: u64) -> u64 {
    id.wrapping_mul(1_000_003).wrapping_add(17)
}

/// The home of a quantum is taken from its id and start time: quanta spread over more than one home (and over all
/// of them, in proportion), and the same id and time have the same home.
#[test]
fn quanta_with_different_ids_have_different_homes() {
    for stage_lanes in [2usize, 3, 4, 7] {
        let mut counts = vec![0usize; stage_lanes];
        for id in 0..4000u64 {
            let home = home_of(id, clock_of(id), stage_lanes);
            assert!(home < stage_lanes, "home {home} of {stage_lanes} lanes");
            assert_eq!(
                home,
                home_of(id, clock_of(id), stage_lanes),
                "a quantum's home is a function of its id and time"
            );
            counts[home] += 1;
        }
        let even = 4000 / stage_lanes;
        for (home, count) in counts.iter().enumerate() {
            assert!(
                count.abs_diff(even) * 5 < even,
                "home {home} of {stage_lanes} has {count} of 4000 quanta"
            );
        }
    }
    assert_eq!(home_of(12345, 99, 1), 0, "one stage lane is every quantum's home");
}

/// A quantum's stages run on `(home + offset) mod stage_lanes`: a chain (one offset) keeps its lane, the branches of a
/// fan-out (different offsets, no more than the stage lanes) are on different lanes whatever the home, and no lane
/// outside the stage lanes is ever chosen.
#[test]
fn a_chain_keeps_its_lane_branches_stay_distinct_and_reserved_lanes_are_never_chosen() {
    let compute = 4;
    for id in 0..200u64 {
        let home = home_of(id, clock_of(id), compute);
        // A chain of three stages shares offset 1: the same lane each time.
        let chain: Vec<usize> = [1usize, 1, 1]
            .iter()
            .map(|&offset| lane_for(home, offset, compute))
            .collect();
        assert!(
            chain.windows(2).all(|pair| pair[0] == pair[1]),
            "the chain moved: {chain:?}"
        );
        // A fan-out as wide as the stage lanes: every branch on its own lane, the root on the home.
        let branches: Vec<usize> = (0..compute).map(|offset| lane_for(home, offset, compute)).collect();
        assert_eq!(branches[0], home);
        let mut sorted = branches.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), compute, "branches shared a lane: {branches:?}");
        // The lanes after the stage lanes (capture, owner, transfers) are never among them.
        assert!(
            branches.iter().all(|&lane| lane < compute),
            "a reserved lane was chosen: {branches:?}"
        );
    }
}

/// A quantum's launches as a graph body: one kernel writing `words[2] = words[0] + 1`, then, when `refuse`, a refusal.
struct Words {
    kernel: FakeKernel,
    words: [u64; 3],
    refuse: bool,
}

impl Launches<FakeGpu> for Words {
    fn launch<E: Enqueue<Kernel = FakeKernel>>(&mut self, enq: &mut E) -> Result<(), StageError> {
        combine(enq, &self.kernel, self.words, 2)?;
        if self.refuse {
            return Err(StageError::Fatal("the second stage refused".into()));
        }
        Ok(())
    }
}

/// A quantum run as a graph body is one marked submission on its lane, whether the cache ran it directly, recorded it
/// or replayed it, and every run computes from the words as they are then.
#[test]
fn a_quantum_run_as_a_graph_body_is_one_marked_submission_each_time() {
    let gpu = gpu();
    let words = [gpu.alloc(4), gpu.alloc(4), gpu.alloc(4)];
    let lanes = open_shared_lanes(&gpu, &[("a", StreamOptions::default())]).unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).unwrap());
    let cache = SharedGraphCache::<FakeGpu, u128>::with_capacity(4);
    cache.set_replay_as_recorded(true);
    let mut launches = Words {
        kernel: kernel(&gpu),
        words,
        refuse: false,
    };
    let mut ran = Vec::new();
    let mut last = None;
    for input in [10u32, 20, 30, 40] {
        gpu.write(words[0], &input.to_le_bytes());
        let mut hold = GraphHold::new();
        let (made, marker) = run_cached(
            &Site {
                gpu: &*gpu,
                lane: &*lane,
                waits: &[],
            },
            &cache,
            7,
            &mut launches,
            &mut hold,
        )
        .unwrap();
        assert_eq!(marker.lane, LaneId(0));
        gpu.run_until_idle();
        assert_eq!(
            word(&gpu, words[2]),
            input + 1,
            "{made:?}: the run computed from the current words"
        );
        if let Some(previous) = last.replace(marker) {
            assert!(marker.value > previous.value, "each run is a submission of its own");
        }
        ran.push(made);
    }
    assert_eq!(ran[0], Ran::Direct, "the first sight of a key runs directly");
    assert_eq!(ran[1], Ran::Recorded, "the second records");
    assert_eq!(&ran[2..], &[Ran::Replayed; 2], "then it replays");
    let stats = cache.stats();
    assert_eq!((stats.directs, stats.records, stats.replays), (1, 1, 2), "{stats:?}");
}

/// A body that fails after queueing work answers the body's own error (the lane is the home lane, which RustEE's
/// retirement covers); a lane with no free marker answers a retry and queues nothing.
#[test]
fn a_failure_in_a_graph_body_answers_its_error_and_a_busy_lane_retries() {
    let gpu = gpu();
    let words = [gpu.alloc(4), gpu.alloc(4), gpu.alloc(4)];
    let lanes = open_shared_lanes(
        &gpu,
        &[(
            "a",
            StreamOptions {
                markers: 2,
                ..StreamOptions::default()
            },
        )],
    )
    .unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).unwrap());
    let cache = SharedGraphCache::<FakeGpu, u128>::with_capacity(4);
    cache.set_replay_as_recorded(true);
    let mut launches = Words {
        kernel: kernel(&gpu),
        words,
        refuse: true,
    };
    let mut hold = GraphHold::new();
    let failed = run_cached(
        &Site {
            gpu: &*gpu,
            lane: &*lane,
            waits: &[],
        },
        &cache,
        1,
        &mut launches,
        &mut hold,
    );
    assert!(
        matches!(&failed, Err(StageError::Fatal(message)) if message == "the second stage refused"),
        "{failed:?}"
    );
    gpu.run_until_idle();

    // Both markers of the lane are held by submissions that have not run: the body is not queued.
    launches.refuse = false;
    for _ in 0..2 {
        submit_on(&*lane, [], &nothing(), |_| Ok(())).unwrap();
    }
    let mut hold = GraphHold::new();
    let retried = run_cached(
        &Site {
            gpu: &*gpu,
            lane: &*lane,
            waits: &[],
        },
        &cache,
        2,
        &mut launches,
        &mut hold,
    );
    assert!(matches!(retried, Err(StageError::Retry)), "{retried:?}");
}

/// A body that keeps a value, queues work, then panics.
struct Panics {
    kernel: FakeKernel,
    words: [u64; 3],
    kept: Arc<()>,
}

impl Launches<FakeGpu> for Panics {
    fn launch<E: Enqueue<Kernel = FakeKernel>>(&mut self, enq: &mut E) -> Result<(), StageError> {
        enq.keep(Box::new(Arc::clone(&self.kept)));
        combine(enq, &self.kernel, self.words, 2)?;
        panic!("the body panicked");
    }
}

/// A body that panics after it kept a value and queued work does not drop what the run kept: the quantum's store holds it
/// until the quantum drops it, after the queued work ran.
#[test]
fn a_panicking_graph_body_leaves_its_hold_in_the_store() {
    let gpu = gpu();
    let words = [gpu.alloc(4), gpu.alloc(4), gpu.alloc(4)];
    let lanes = open_shared_lanes(&gpu, &[("a", StreamOptions::default())]).unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).unwrap());
    let cache = SharedGraphCache::<FakeGpu, u128>::with_capacity(4);
    let kept = Arc::new(());
    let mut launches = Panics {
        kernel: kernel(&gpu),
        words,
        kept: Arc::clone(&kept),
    };
    let store = OnceLock::new();
    let caught = catch_unwind(AssertUnwindSafe(|| {
        run_held(
            &Site {
                gpu: &*gpu,
                lane: &*lane,
                waits: &[],
            },
            &cache,
            1,
            &mut launches,
            &store,
        )
    }));
    assert!(caught.is_err(), "the panic goes on");
    let hold = store.get().expect("the hold was stored before the panic went on");
    assert!(!hold.is_empty(), "the stored hold keeps what the run kept");
    assert_eq!(Arc::strong_count(&kept), 3, "the value the body kept is alive");
    gpu.run_until_idle();
    assert_eq!(
        Arc::strong_count(&kept),
        3,
        "the queued work ran and the hold still keeps the value"
    );
    drop(store);
    assert_eq!(Arc::strong_count(&kept), 2, "the quantum's drop releases it");
    drop(launches);
    assert_eq!(Arc::strong_count(&kept), 1);
}

/// Each execution increments the same state word. A fallback that executed twice would be observable.
struct Recurrent {
    kernel: FakeKernel,
    state: u64,
    kept: Arc<()>,
}

impl Launches<FakeGpu> for Recurrent {
    fn launch<E: Enqueue<Kernel = FakeKernel>>(&mut self, enq: &mut E) -> Result<(), StageError> {
        enq.keep(Box::new(Arc::clone(&self.kept)));
        combine(enq, &self.kernel, [self.state; 3], 2)
    }
}

#[test]
fn a_refused_recording_applies_the_recurrence_once_and_next_records_the_same_key() {
    for before in [true, false] {
        let gpu = gpu();
        let lanes = open_shared_lanes(&gpu, &[("home", StreamOptions::default())]).unwrap();
        let lane = lanes.pool.lane(LaneId(0)).unwrap();
        let site = Site {
            gpu: &*gpu,
            lane: &**lane,
            waits: &[],
        };
        let cache = SharedGraphCache::<FakeGpu, usize>::with_capacity(1);
        cache.set_replay_as_recorded(true);
        let mut body = Recurrent {
            kernel: kernel(&gpu),
            state: gpu.alloc(4),
            kept: Arc::new(()),
        };
        for (index, expected) in [Ran::Direct, Ran::Direct, Ran::Recorded, Ran::Replayed]
            .into_iter()
            .enumerate()
        {
            if index == 1 {
                if before {
                    gpu.fail_next_recording_before_the_body()
                } else {
                    gpu.fail_next_recording()
                }
            }
            let hold = OnceLock::new();
            assert_eq!(run_held(&site, &cache, 0, &mut body, &hold).unwrap().0, expected);
            assert!(!hold.get().unwrap().is_empty());
            gpu.run_until_idle();
            assert_eq!(word(&gpu, body.state), index as u32 + 1);
        }
        assert_eq!(cache.stats().failed_records, 1);
    }
}

#[test]
fn busy_replay_can_retry_but_a_rejected_wait_cannot_rerun_the_recurrence() {
    let gpu = gpu();
    let lanes = open_shared_lanes(
        &gpu,
        &[(
            "home",
            StreamOptions {
                markers: 2,
                ..Default::default()
            },
        )],
    )
    .unwrap();
    let lane = lanes.pool.lane(LaneId(0)).unwrap();
    let site = Site {
        gpu: &*gpu,
        lane: &**lane,
        waits: &[],
    };
    let cache = SharedGraphCache::<FakeGpu, usize>::with_capacity(1);
    cache.set_replay_as_recorded(true);
    let mut body = Recurrent {
        kernel: kernel(&gpu),
        state: gpu.alloc(4),
        kept: Arc::new(()),
    };
    for expected in [Ran::Direct, Ran::Recorded] {
        let hold = OnceLock::new();
        assert_eq!(run_held(&site, &cache, 0, &mut body, &hold).unwrap().0, expected);
        gpu.run_until_idle();
    }
    let marker = submit_on(&**lane, [], &nothing(), |_| Ok(())).unwrap();
    submit_on(&**lane, [], &nothing(), |_| Ok(())).unwrap();
    let hold = OnceLock::new();
    assert!(matches!(
        run_held(&site, &cache, 0, &mut body, &hold),
        Err(StageError::Retry)
    ));
    assert!(hold.get().is_none());
    gpu.run_until_idle();
    assert_eq!(run_held(&site, &cache, 0, &mut body, &hold).unwrap().0, Ran::Replayed);
    gpu.run_until_idle();
    assert_eq!(word(&gpu, body.state), 3);

    let mut unknown = marker;
    unknown.value = u64::MAX;
    let invalid = Site {
        waits: &[unknown],
        ..site
    };
    let failed = OnceLock::new();
    assert!(matches!(
        run_held(&invalid, &cache, 0, &mut body, &failed),
        Err(StageError::Fatal(_))
    ));
    assert!(failed.get().is_some());
    gpu.run_until_idle();
    assert_eq!(word(&gpu, body.state), 3);
    assert_eq!(cache.stats().replays, 1);
}

/// A recorded layer and its successor share one home lane. A cancel after the layer's submission
/// must retain the replay, even if the cache drops the instance before the device executes it.
struct RecordedLayer {
    gpu: Arc<FakeGpu>,
    cache: Arc<SharedGraphCache<FakeGpu, usize>>,
    state: u64,
    kernel: FakeKernel,
    kept: Arc<()>,
}

impl Stage<OnceLock<GraphHold>, FakeQueue> for RecordedLayer {
    fn run(&self, hold: &OnceLock<GraphHold>, cx: &StageCx<'_, FakeQueue>) -> Result<Submitted, StageError> {
        let lane = cx.lane_handle().unwrap();
        let site = Site {
            gpu: &*self.gpu,
            lane: &**lane,
            waits: &[],
        };
        let mut body = Recurrent {
            kernel: self.kernel.clone(),
            state: self.state,
            kept: Arc::clone(&self.kept),
        };
        let (ran, marker) = run_held(&site, &self.cache, 0, &mut body, hold)?;
        assert_eq!(ran, Ran::Replayed);
        Ok(Submitted::marker(marker))
    }
}

#[test]
fn cancellation_retires_the_recorded_layer_before_releasing_its_buffers() {
    let gpu = gpu();
    let lanes = open_shared_lanes(&gpu, &[("home", StreamOptions::default())]).unwrap();
    let lane = lanes.pool.lane(LaneId(0)).unwrap();
    let cache = Arc::new(SharedGraphCache::<FakeGpu, usize>::with_capacity(1));
    cache.set_replay_as_recorded(true);
    let kept = Arc::new(());
    let state = gpu.alloc(4);
    let kernel = kernel(&gpu);
    for expected in [Ran::Direct, Ran::Recorded] {
        let site = Site {
            gpu: &*gpu,
            lane: &**lane,
            waits: &[],
        };
        let mut body = Recurrent {
            kernel: kernel.clone(),
            state,
            kept: Arc::clone(&kept),
        };
        let hold = OnceLock::new();
        assert_eq!(run_held(&site, &cache, 0, &mut body, &hold).unwrap().0, expected);
        gpu.run_until_idle();
    }
    let stage = Arc::new(RecordedLayer {
        gpu: Arc::clone(&gpu),
        cache: Arc::clone(&cache),
        state,
        kernel,
        kept: Arc::clone(&kept),
    });
    let mut spec = StageGraphSpec::new();
    let first = spec.stage(StageSpec {
        name: "recorded",
        lanes: vec![LaneId(0)],
    });
    let next = spec.stage(StageSpec {
        name: "unreached",
        lanes: vec![LaneId(0)],
    });
    spec.edge(first, next, EdgeKind::Submission).unwrap();
    let retired = Arc::new(AtomicBool::new(false));
    let observed = Arc::clone(&retired);
    let graph = StageGraph::new_unattached(
        spec,
        vec![stage.clone(), stage],
        GraphRuntime {
            lanes: Arc::clone(&lanes.pool),
            clock: Clock::stepped(StepClock::new()),
            retries: Arc::default(),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        move |hold: OnceLock<GraphHold>, outcome| {
            assert!(matches!(outcome, QuantumOutcome::Killed));
            assert!(!hold.get().unwrap().is_empty());
            observed.store(true, Ordering::Release);
        },
    )
    .unwrap();
    let source = graph.source().unwrap();
    let queue = MpmcQueue::<FrameBox>::bounded(32);
    let frames = queue.consumer();
    Arc::clone(&source).add_downstream(Arc::new(Collect(queue.producer())));
    let cancel = Arc::new(AtomicBool::new(false));
    drop(
        graph
            .start_with_kill_switch(OnceLock::new(), [], None, Arc::clone(&cancel))
            .unwrap(),
    );
    let take = || refill(&*source).or_else(|| frames.poll());
    run_frame(take().expect("the layer is ready"));
    assert_eq!(cache.stats().replays, 1);
    cancel.store(true, Ordering::Release);
    cache.retain(|_| false);
    while let Some(frame) = take() {
        run_frame(frame);
    }
    assert!(!retired.load(Ordering::Acquire));
    assert_eq!(word(&gpu, state), 2);
    assert_eq!(Arc::strong_count(&kept), 3);
    // The graph can arm another notification as it settles its abandoned successor.
    while gpu.run_until_idle() != 0 {
        while let Some(frame) = take() {
            run_frame(frame);
        }
    }
    assert!(
        retired.load(Ordering::Acquire),
        "canceled replay outlived the drained lane"
    );
    assert_eq!(word(&gpu, state), 3);
    assert_eq!(Arc::strong_count(&kept), 2);
}
