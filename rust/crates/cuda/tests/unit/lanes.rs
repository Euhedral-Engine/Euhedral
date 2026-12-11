use std::array::from_fn;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use euhedral_gpu::fake::FakeGpu;
use euhedral_graph::{LaneControl, RetireSlot};

use super::*;

const LANES: usize = 4;

/// A lane that is only a timeline: it has an identity and no control side.
#[derive(Debug)]
struct QueryLane {
    id: QueueId,
}

impl QueryLane {
    fn new() -> Self {
        Self { id: QueueId::next() }
    }
}

impl Timeline for QueryLane {
    fn id(&self) -> QueueId {
        self.id
    }

    fn completed(&self) -> u64 {
        0
    }

    fn name(&self) -> &str {
        "query"
    }
}

/// A home lane that records the markers it was ordered behind, and refuses the lanes of `refused` (a bit mask).
#[derive(Debug)]
struct HomeLane {
    id: QueueId,
    awaited: [OnceLock<Marker>; LANES],
    refused: AtomicU64,
}

impl HomeLane {
    fn new() -> Self {
        Self {
            id: QueueId::next(),
            awaited: from_fn(|_| OnceLock::new()),
            refused: AtomicU64::new(0),
        }
    }

    fn refusing(self, lane: u16) -> Self {
        self.refused.fetch_or(1 << lane, Ordering::Relaxed);
        self
    }

    fn awaited(&self, lane: u16) -> Option<Marker> {
        self.awaited[usize::from(lane)].get().copied()
    }
}

impl Timeline for HomeLane {
    fn id(&self) -> QueueId {
        self.id
    }

    fn completed(&self) -> u64 {
        0
    }

    fn name(&self) -> &str {
        "home"
    }

    fn control(&self) -> Option<&dyn LaneControl> {
        Some(self)
    }
}

impl LaneControl for HomeLane {
    fn await_marker(&self, marker: Marker) -> Result<(), ControlError> {
        if self.refused.load(Ordering::Relaxed) & (1 << marker.lane.0) != 0 {
            return Err(ControlError::Busy);
        }
        let _ = self.awaited[usize::from(marker.lane.0)].set(marker);
        Ok(())
    }

    fn notify_retired(&self, _slot: &Arc<RetireSlot>) -> Result<(), ControlError> {
        Err(ControlError::Invalid("the fake arms no retirement".into()))
    }

    fn confirm_retired(&self, _status: i32) -> Option<ControlError> {
        None
    }
}

/// The queues of the lanes of a quantum: lane 0 is the home lane's.
struct Queues {
    ids: [QueueId; LANES],
}

impl Queues {
    fn around(home: &HomeLane) -> Self {
        let mut ids = from_fn(|_| QueueId::next());
        ids[0] = home.id;
        Self { ids }
    }

    fn of(&self, lane: LaneId) -> Option<QueueId> {
        self.ids.get(usize::from(lane.0)).copied()
    }

    fn marker(&self, lane: u16, value: u64) -> Marker {
        Marker::new(self.ids[usize::from(lane)], LaneId(lane), value)
    }
}

#[test]
fn await_on_orders_home_behind_the_latest_marker_of_every_other_lane() {
    let home = HomeLane::new();
    let queues = Queues::around(&home);
    let unmarked = Unmarked::new(LANES);
    unmarked.record(queues.marker(1, 3));
    unmarked.record(queues.marker(1, 7));
    unmarked.record(queues.marker(1, 5));
    unmarked.record(queues.marker(3, 2));

    let errors = unmarked.await_on(&home, |lane| queues.of(lane));

    assert_eq!(errors, Vec::new());
    assert_eq!(
        home.awaited(1),
        Some(queues.marker(1, 7)),
        "the latest marker of lane 1"
    );
    assert_eq!(home.awaited(2), None, "lane 2 kept nothing");
    assert_eq!(home.awaited(3), Some(queues.marker(3, 2)), "the last lane is swept too");
    assert_eq!(unmarked.latest(LaneId(1)), None, "an ordered marker is dropped");
    assert_eq!(unmarked.latest(LaneId(3)), None);
}

#[test]
fn await_on_drops_the_home_lanes_own_marker_without_ordering_behind_it() {
    let home = HomeLane::new();
    let queues = Queues::around(&home);
    let unmarked = Unmarked::new(LANES);
    unmarked.record(queues.marker(0, 4));

    let errors = unmarked.await_on(&home, |lane| queues.of(lane));

    assert_eq!(errors, Vec::new());
    assert_eq!(home.awaited(0), None);
    assert_eq!(unmarked.latest(LaneId(0)), None);
}

#[test]
fn await_on_returns_missing_queue_and_still_sweeps_the_lanes_after_it() {
    let home = HomeLane::new();
    let queues = Queues::around(&home);
    let unmarked = Unmarked::new(LANES);
    unmarked.record(queues.marker(1, 3));
    unmarked.record(queues.marker(2, 5));

    let errors = unmarked.await_on(&home, |lane| (lane != LaneId(1)).then(|| queues.of(lane)).flatten());

    assert_eq!(errors, vec![UnmarkedError::MissingQueue { lane: LaneId(1) }]);
    assert_eq!(home.awaited(1), None);
    assert_eq!(
        home.awaited(2),
        Some(queues.marker(2, 5)),
        "lane 2 is ordered after lane 1 failed"
    );
    assert_eq!(unmarked.latest(LaneId(1)), Some(3), "the unreachable marker stays kept");
    assert_eq!(unmarked.latest(LaneId(2)), None);
}

#[test]
fn await_on_returns_await_failed_for_a_refused_lane_and_keeps_its_marker() {
    let home = HomeLane::new().refusing(1);
    let queues = Queues::around(&home);
    let unmarked = Unmarked::new(LANES);
    unmarked.record(queues.marker(1, 3));
    unmarked.record(queues.marker(2, 5));

    let errors = unmarked.await_on(&home, |lane| queues.of(lane));

    assert_eq!(
        errors,
        vec![UnmarkedError::AwaitFailed {
            lane: LaneId(1),
            source: ControlError::Busy,
        }]
    );
    assert_eq!(
        home.awaited(2),
        Some(queues.marker(2, 5)),
        "lane 2 is ordered after lane 1 refused"
    );
    assert_eq!(unmarked.latest(LaneId(1)), Some(3), "the refused marker stays kept");
    assert_eq!(unmarked.latest(LaneId(2)), None);
}

#[test]
fn await_on_a_query_only_home_orders_nothing_and_keeps_every_marker() {
    let home = QueryLane::new();
    let unmarked = Unmarked::new(LANES);
    unmarked.record(Marker::new(QueueId::next(), LaneId(1), 3));

    let errors = unmarked.await_on(&home, |_| Some(QueueId::next()));

    assert_eq!(errors, Vec::new());
    assert_eq!(unmarked.latest(LaneId(1)), Some(3));
}

#[test]
fn record_ignores_a_lane_the_record_does_not_cover() {
    let unmarked = Unmarked::new(2);

    unmarked.record(Marker::new(QueueId::next(), LaneId(2), 9));

    assert_eq!(unmarked.latest(LaneId(2)), None);
    assert_eq!(unmarked.latest(LaneId(0)), None);
}

fn pool(lanes: Vec<Arc<QueryLane>>) -> LanePool<QueryLane> {
    LanePool::typed(lanes).expect("1 to 64 lanes")
}

#[test]
fn a_pool_of_distinct_queues_is_accepted() {
    let lanes = pool(vec![Arc::new(QueryLane::new()), Arc::new(QueryLane::new())]);

    assert_eq!(check_distinct_queues(&lanes), Ok(()));
}

#[test]
fn a_queue_that_holds_two_lanes_is_refused_naming_both_lanes_and_the_queue() {
    let shared = Arc::new(QueryLane::new());
    let lanes = pool(vec![
        Arc::new(QueryLane::new()),
        shared.clone(),
        Arc::new(QueryLane::new()),
        shared.clone(),
    ]);

    let refusal = check_distinct_queues(&lanes).expect_err("lanes 1 and 3 are one queue");

    assert_eq!(
        refusal,
        LaneTableError::DuplicateQueue {
            first: LaneId(1),
            second: LaneId(3),
            queue: shared.id,
        }
    );
    let message = refusal.to_string();
    assert!(message.contains("lanes 1 and 3"), "{message}");
    assert!(message.contains(&shared.id.to_string()), "{message}");
}

#[test]
fn the_lane_set_has_the_compute_lanes_the_owners_and_the_transfer_lanes_and_reserves_the_last_two_groups() {
    let gpu = FakeGpu::new();

    let lanes = open_lane_set(&gpu, 3, 8, 2, 4).expect("the lanes open");

    assert_eq!(lanes.pool.len(), 3 + 1 + 2);
    assert_eq!(lanes.queues.len(), lanes.pool.len());
    assert_eq!(reserved_lanes(3, 2), (3..6).map(LaneId).collect::<Vec<_>>());
}

#[test]
fn a_lane_set_of_more_than_the_pool_holds_is_refused() {
    let gpu = FakeGpu::new();

    let Err(refusal) = open_lane_set(&gpu, 64, 8, 1, 4) else {
        panic!("65 lanes were opened");
    };

    assert!(matches!(refusal, GpuError::Invalid(_)), "{refusal:?}");
}

#[test]
fn a_ring_that_does_not_fit_32_bits_is_refused_naming_it() {
    let gpu = FakeGpu::new();
    let ring = usize::MAX;

    let Err(refusal) = open_lane_set(&gpu, 1, ring, 1, 4) else {
        panic!("a ring of {ring} markers was opened");
    };

    assert!(refusal.to_string().contains(&ring.to_string()), "{refusal}");
}
