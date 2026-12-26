use std::time::Duration;

use euhedral_graph::testing::{FakeTimeline, StepClock};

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
