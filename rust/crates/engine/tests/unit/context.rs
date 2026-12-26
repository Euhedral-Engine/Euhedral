use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use euhedral_graph::testing::{FakeTimeline, StepClock};
use euhedral_graph::{LanePoolBuilder, QueueId, Timeline};

use super::*;

const COST: Duration = Duration::from_millis(10);

#[test]
fn a_context_without_lanes_has_nothing_to_wait_for() {
    let (_lanes, timelines) = FakeTimeline::pool(&["lane"]);
    let marker = timelines[0].submit(COST, &[]);
    assert!(DeviceContext::default().is_over(marker));
}

#[test]
fn a_wait_is_over_once_the_lane_reached_the_marker() {
    let clock = StepClock::new();
    let (lanes, timelines) = FakeTimeline::pool_stepped(&["lane"], &clock);
    let marker = timelines[0].submit(COST, &[]);
    let context = DeviceContext::over(lanes);
    assert!(!context.is_over(marker), "the lane is behind the marker");
    clock.advance_by(COST);
    assert!(context.is_over(marker), "the lane reached the marker");
}

#[test]
fn a_poisoned_device_ends_every_wait_on_its_lanes() {
    let clock = StepClock::new();
    let (lanes, timelines) = FakeTimeline::pool_stepped(&["lane"], &clock);
    let marker = timelines[0].submit(COST, &[]);
    let context = DeviceContext::over(lanes);
    context.check_health(false);
    assert!(!context.is_over(marker), "a healthy device leaves the wait");
    context.check_health(true);
    assert!(
        context.is_over(marker),
        "the lanes are dead: the waiter runs to learn of it"
    );
    context.check_health(true);
    assert!(context.is_over(marker), "declaring again changes nothing");
}

#[test]
fn a_context_without_lanes_ignores_the_health_check() {
    DeviceContext::default().check_health(true);
}

#[test]
fn a_marker_reported_reached_by_a_poisoned_lane_cannot_confirm_readback() {
    let clock = StepClock::new();
    let (lanes, timelines) = FakeTimeline::pool_stepped(&["lane"], &clock);
    let marker = timelines[0].submit(COST, &[]);
    let context = DeviceContext::over(lanes);
    clock.advance_by(COST);

    assert!(context.confirmed(marker, || false));
    assert!(!context.confirmed(marker, || true));
    context.check_health(true);
    assert!(!context.confirmed(marker, || false));
}

#[derive(Debug)]
struct PoisonOnQuery {
    queue: QueueId,
    poisoned: Arc<AtomicBool>,
}

impl Timeline for PoisonOnQuery {
    fn id(&self) -> QueueId {
        self.queue
    }

    fn completed(&self) -> u64 {
        self.poisoned.store(true, Ordering::Release);
        self.issued()
    }

    fn issued(&self) -> u64 {
        1
    }

    fn name(&self) -> &str {
        "poison-on-query"
    }
}

#[test]
fn marker_confirmation_rejects_poison_discovered_by_the_query_itself() {
    let poisoned = Arc::new(AtomicBool::new(false));
    let queue = QueueId::next();
    let mut builder = LanePoolBuilder::new();
    let lane = builder.reserve(1).unwrap();
    builder
        .set(
            lane,
            Arc::new(PoisonOnQuery {
                queue,
                poisoned: Arc::clone(&poisoned),
            }),
        )
        .unwrap();
    let context = DeviceContext::over(builder.build().unwrap());
    assert!(!poisoned.load(Ordering::Acquire));
    assert!(!context.confirmed(Marker::new(queue, lane, 1), || poisoned.load(Ordering::Acquire)));
    assert!(poisoned.load(Ordering::Acquire));
}
