//! The graphs of the captured variants run every quantum on its home lane, one graph for each variant, and a forced
//! close ends them with the leases their quanta hold.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use euhedral_graph::testing::{FakeTimeline, StepClock};
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, GraphRuntime, LaneId, QuantumOutcome, RetryCounts, Stage, StageCx, StageError,
    Submitted,
};
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

use super::*;
use crate::quantum::home::{hash_of, lane_of_hash};
use crate::runtime::Teardown;
use crate::tasks::Tasks;

const HANG: Duration = Duration::from_secs(60);
const STAGE_LANES: usize = 2;

/// A quantum that tells where its stage ran, and when it was dropped.
struct Probe {
    ran_on: Arc<Handoff<Option<LaneId>>>,
    released: Arc<Handoff<()>>,
}

impl Probe {
    fn new() -> Self {
        Self {
            ran_on: Handoff::new(),
            released: Handoff::new(),
        }
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        self.released.send(());
    }
}

/// A stage that says which lane it ran on.
struct Records;

impl Stage<Probe> for Records {
    fn run(&self, quantum: &Probe, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        quantum.ran_on.send(cx.lane);
        Ok(Submitted::default())
    }
}

/// A stage that waits for a time the stepped clock never reaches.
struct Waits {
    until: Instant,
}

impl Stage<Probe> for Waits {
    fn run(&self, _quantum: &Probe, _cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        Err(StageError::RetryAt(self.until))
    }
}

fn host_and_tasks() -> (Arc<HostRuntime>, Arc<Tasks>) {
    let settings = Settings::with_model(ModelSettings::default());
    let host = Arc::new(
        HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _reason| drop(frame))
            .expect("the host starts"),
    );
    let tasks = Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false)
        .map(Arc::new)
        .expect("the pool attaches");
    (host, tasks)
}

/// A seat on `host` with the stage lanes and one more lane, the owner's.
fn seat_of(host: &HostRuntime, clock: &Arc<StepClock>) -> GraphSeat {
    let (lanes, _timelines) = FakeTimeline::pool_stepped(&["a", "b", "owner"], clock);
    GraphSeat {
        runtime: GraphRuntime {
            lanes,
            clock: Clock::stepped(Arc::clone(clock)),
            retries: Arc::new(RetryCounts::default()),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        lattice: Arc::clone(host.lattice()),
        partitions: NonZeroUsize::MIN,
        poisoned: Arc::new(|| false),
    }
}

fn dropping() -> Retire<Probe> {
    Arc::new(|quantum: Probe, _outcome: QuantumOutcome| drop(quantum))
}

#[test]
fn one_graph_serves_each_captured_variant_and_runs_a_quantum_on_the_lane_its_hash_picks() {
    let (host, _tasks) = host_and_tasks();
    let clock = StepClock::new();
    let bodies: Vec<Option<Arc<dyn Stage<Probe>>>> = vec![Some(Arc::new(Records)), None, Some(Arc::new(Records))];
    let graphs = BodyGraphs::new(&seat_of(&host, &clock), STAGE_LANES, bodies, &dropping()).expect("the graphs build");
    assert!(graphs.get(0).is_some() && graphs.get(1).is_none() && graphs.get(2).is_some());
    assert_eq!(
        graphs.layers().count(),
        2,
        "a graph for each captured variant, and no more"
    );
    let graph = graphs.get(0).expect("the first variant has a body");
    // Which lane a hash picks is RustEE's contract (`start(hash)`); this proves the graph's compute lanes are the stage
    // lanes, so that the home's hash picks the home lane.
    let hash = hash_of(7, 3);
    let probe = Probe::new();
    let ran_on = Arc::clone(&probe.ran_on);
    drop(graph.start(probe, [], Some(hash)).expect("the quantum starts"));
    assert_eq!(
        ran_on.wait(HANG).ok(),
        Some(Some(LaneId(lane_of_hash(hash, STAGE_LANES) as u16))),
        "the quantum did not run on the lane its hash picks"
    );
}

#[test]
fn a_forced_close_ends_the_variant_graphs_and_the_leases_their_quanta_hold() {
    let (host, tasks) = host_and_tasks();
    let clock = StepClock::new();
    let until = Clock::stepped(Arc::clone(&clock)).now() + Duration::from_secs(3600);
    let bodies: Vec<Option<Arc<dyn Stage<Probe>>>> = vec![Some(Arc::new(Waits { until }))];
    let graphs = BodyGraphs::new(&seat_of(&host, &clock), STAGE_LANES, bodies, &dropping()).expect("the graphs build");
    let probe = Probe::new();
    let released = Arc::clone(&probe.released);
    let graph = graphs.get(0).expect("the variant has a body");
    drop(graph.start(probe, [], Some(0)).expect("the quantum starts"));
    let teardown = Teardown::with_cancel_bound(host, tasks, Duration::from_millis(10));
    teardown.hold_layers(graphs.layers().collect());
    // The quantum waits for ever, so the graceful close never ends: it is forced.
    teardown.close();
    assert!(
        released.wait(HANG).is_ok(),
        "the forced close left the quantum of a variant graph alive, holding what it held"
    );
}
