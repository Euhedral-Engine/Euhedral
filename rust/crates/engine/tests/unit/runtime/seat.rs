//! How a graph seat fits a stage graph: the lanes outside the compute range are never a quantum's home, and a poisoned
//! device ends the quanta that wait on the timeline.
//!
//! That a reserved lane is never a root, for any hash, is RustEE's own contract (`stage_graph.rs`:
//! `a_reserved_lane_is_never_a_root_for_any_hash`); the tests here only prove that the seat reserves the right lanes
//! and installs the health check.

use euhedral_graph::testing::{FakeTimeline, StepClock};
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, GraphRuntime, LaneId, QuantumOutcome, RetryCounts, Stage, StageCx, StageError,
    StageGraph, StageGraphSpec, StageSpec, Submitted,
};
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

use super::*;

const HANG: Duration = Duration::from_secs(60);
/// The lanes of the pool: two compute lanes, then a transfer lane and the owner's.
const LANES: [&str; 4] = ["a", "b", "transfer", "owner"];
const COMPUTE: usize = 2;

fn host() -> Arc<HostRuntime> {
    let settings = Settings::with_model(ModelSettings::default());
    Arc::new(
        HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _reason| drop(frame))
            .expect("the host starts"),
    )
}

fn seat_on(host: &HostRuntime, poisoned: Arc<AtomicBool>) -> (GraphSeat, Vec<Arc<FakeTimeline>>) {
    let clock = StepClock::new();
    let (lanes, timelines) = FakeTimeline::pool_stepped(&LANES, &clock);
    let seat = GraphSeat {
        runtime: GraphRuntime {
            lanes,
            clock: Clock::stepped(clock),
            retries: Arc::new(RetryCounts::default()),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        lattice: Arc::clone(host.lattice()),
        partitions: NonZeroUsize::MIN,
        poisoned: Arc::new(move || poisoned.load(Ordering::Acquire)),
    };
    (seat, timelines)
}

/// The spec of one stage that any lane of the pool may run, fitted to `seat` with the compute lanes first.
fn fitted_spec(seat: &GraphSeat) -> StageGraphSpec {
    let mut spec = StageGraphSpec::new();
    spec.stage(StageSpec {
        name: "stage",
        lanes: (0..LANES.len()).map(|lane| LaneId(lane as u16)).collect(),
    });
    seat.fit(&mut spec, 0..COMPUTE);
    spec
}

/// A quantum that is told where its stage ran.
struct Ran(Arc<Handoff<Option<LaneId>>>);

struct Records;

impl Stage<Ran> for Records {
    fn run(&self, quantum: &Ran, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        quantum.0.send(cx.lane);
        Ok(Submitted::default())
    }
}

#[test]
fn a_quantum_is_never_rooted_on_a_lane_outside_the_compute_range_for_any_hash() {
    let host = host();
    let (seat, _timelines) = seat_on(&host, Arc::default());
    let graph = StageGraph::new(
        fitted_spec(&seat),
        vec![Arc::new(Records)],
        seat.runtime.clone(),
        &seat.lattice,
        seat.partitions,
        |_quantum: Ran, _outcome| {},
    )
    .expect("the graph builds");
    // Every lane is allowed to the stage, so only the seat's reservation keeps a hash off the transfer and owner lanes:
    // the last hash would land on the last lane of the pool.
    let mut hashes = vec![0, 1, u64::MAX - 1, u64::MAX];
    hashes.extend((0..LANES.len() as u128).map(|lane| ((lane << 64) / LANES.len() as u128) as u64));
    for hash in hashes {
        let ran_on = Handoff::new();
        drop(
            graph
                .start(Ran(Arc::clone(&ran_on)), [], Some(hash))
                .expect("the quantum starts"),
        );
        let lane = ran_on
            .wait(HANG)
            .unwrap_or_else(|_| panic!("the quantum of hash {hash} never ran"))
            .expect("the stage has a lane");
        assert!(
            usize::from(lane.0) < COMPUTE,
            "hash {hash} rooted a quantum on lane {}, outside the compute lanes",
            lane.0
        );
    }
}

/// A stage that queues work on its lane's timeline that the stepped clock never completes, and says it did.
struct Queues {
    timelines: Vec<Arc<FakeTimeline>>,
    queued: Arc<Handoff<()>>,
}

impl Stage<()> for Queues {
    fn run(&self, _quantum: &(), cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        let lane = cx.lane.expect("the stage has a lane");
        let marker = self.timelines[usize::from(lane.0)].submit(Duration::from_secs(3600), &[]);
        self.queued.send(());
        Ok(Submitted::marker(marker))
    }
}

#[test]
fn a_quantum_waiting_on_the_timeline_ends_failed_once_the_device_is_poisoned() {
    let host = host();
    let poisoned = Arc::new(AtomicBool::new(false));
    let (seat, timelines) = seat_on(&host, Arc::clone(&poisoned));
    let queued = Handoff::new();
    let ended = Handoff::new();
    let told = Arc::clone(&ended);
    let graph = StageGraph::new(
        fitted_spec(&seat),
        vec![Arc::new(Queues {
            timelines,
            queued: Arc::clone(&queued),
        })],
        seat.runtime.clone(),
        &seat.lattice,
        seat.partitions,
        move |_quantum: (), outcome: QuantumOutcome| told.send(outcome),
    )
    .expect("the graph builds");
    drop(graph.start((), [], Some(0)).expect("the quantum starts"));
    assert!(queued.wait(HANG).is_ok(), "the stage never queued its work");
    assert!(
        ended.wait(Duration::ZERO).is_err(),
        "the quantum ended while the timeline was healthy"
    );
    poisoned.store(true, Ordering::Release);
    let outcome = ended
        .wait(HANG)
        .unwrap_or_else(|_| panic!("a poisoned device never ended the quantum waiting on the timeline"));
    assert!(
        matches!(outcome, QuantumOutcome::TimelineFailed { .. }),
        "the quantum ended {outcome:?}"
    );
}
