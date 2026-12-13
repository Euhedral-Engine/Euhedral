//! The record of unmarked submissions and the lane set, through the crate's public API.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test file: a failed expectation is the failure"
)]

use std::array::from_fn;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use euhedral_gpu::fake::FakeGpu;
use euhedral_gpu::{GpuError, Lane};
use euhedral_graph::{ControlError, LaneControl, LaneId, Marker, QueueId, RetireSlot, Timeline};
use euhedral_inference_cuda::lanes::{Unmarked, UnmarkedError, open_lane_set};

const LANES: usize = 4;

/// A lane that is only a timeline: it has an identity and no control side.
#[derive(Debug)]
struct QueryLane {
    id: QueueId,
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
    unmarked.record(queues.marker(1, 3)).expect("the lane is in the record");
    unmarked.record(queues.marker(1, 7)).expect("the lane is in the record");
    unmarked.record(queues.marker(1, 5)).expect("the lane is in the record");
    unmarked.record(queues.marker(3, 2)).expect("the lane is in the record");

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
    unmarked.record(queues.marker(0, 4)).expect("the lane is in the record");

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
    unmarked.record(queues.marker(1, 3)).expect("the lane is in the record");
    unmarked.record(queues.marker(2, 5)).expect("the lane is in the record");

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
    unmarked.record(queues.marker(1, 3)).expect("the lane is in the record");
    unmarked.record(queues.marker(2, 5)).expect("the lane is in the record");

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
fn await_on_a_query_only_home_orders_nothing_keeps_every_marker_and_says_so() {
    let home = QueryLane { id: QueueId::next() };
    let unmarked = Unmarked::new(LANES);
    let marker = Marker::new(QueueId::next(), LaneId(1), 3);
    unmarked.record(marker).expect("lane 1 is in the record");

    let errors = unmarked.await_on(&home, |_| Some(QueueId::next()));

    assert_eq!(errors, vec![UnmarkedError::NoControl { queue: home.id }]);
    assert_eq!(unmarked.latest(LaneId(1)), Some(3));
}

#[test]
fn await_on_a_query_only_home_with_nothing_kept_has_nothing_to_report() {
    let home = QueryLane { id: QueueId::next() };

    assert_eq!(Unmarked::new(LANES).await_on(&home, |_| None), Vec::new());
}

#[test]
fn record_refuses_a_lane_the_record_does_not_cover_naming_it_and_keeps_nothing() {
    let unmarked = Unmarked::new(2);

    let refusal = unmarked.record(Marker::new(QueueId::next(), LaneId(2), 9));

    assert_eq!(
        refusal,
        Err(UnmarkedError::OutOfRange {
            lane: LaneId(2),
            lanes: 2
        })
    );
    assert_eq!(unmarked.latest(LaneId(2)), None);
    assert_eq!(unmarked.latest(LaneId(0)), None);
}

/// How many marked submissions the lane takes before it has no free marker.
fn markers_of(lane: &impl Lane) -> usize {
    let mut taken = 0;
    while lane.submit_marked(|_| Ok(())).is_ok() {
        taken += 1;
    }
    taken
}

#[test]
fn the_lane_set_gives_each_kind_of_lane_its_ring_and_names_the_lanes_to_reserve() {
    let gpu = FakeGpu::new();

    let opened = open_lane_set(&gpu, 2, 8, 3, 3).expect("the lanes open");

    assert_eq!(opened.reserved, (2..6).map(LaneId).collect::<Vec<_>>());
    let ring = |lane: u16| markers_of(&**opened.lanes.pool.lane(LaneId(lane)).expect("the lane exists"));
    let stage = ring(0);
    assert_eq!(ring(1), stage, "the compute lanes");
    assert_eq!(ring(2), stage, "the owner's lane");
    let transfer = ring(3);
    assert_ne!(transfer, stage, "a transfer lane has its own ring");
    assert_eq!(ring(4), transfer, "the transfer lanes");
    assert_eq!(
        ring(5),
        stage,
        "the last transfer lane takes the stage ring: the staging lane"
    );
}

#[test]
fn a_lane_set_that_does_not_fit_a_pool_is_refused_naming_the_counts_before_anything_opens() {
    let gpu = FakeGpu::new();

    for (compute, transfers) in [(60, 4), (usize::MAX, 1), (1, usize::MAX), (usize::MAX, usize::MAX)] {
        let Err(GpuError::Invalid(message)) = open_lane_set(&gpu, compute, 8, transfers, 4) else {
            panic!("{compute} compute lanes and {transfers} transfer lanes were opened");
        };
        assert!(message.contains(&compute.to_string()), "{message}");
        assert!(message.contains(&transfers.to_string()), "{message}");
    }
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
