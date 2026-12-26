use super::*;
use std::time::Duration;

use euhedral_core::generics::AbstractExecutor;
use euhedral_core::impls::DefaultExecutor;
use euhedral_graph::testing::StepClock;

use crate::context::DeviceContext;
use crate::runtime::dense_release;

fn first_copy(rig: &Copying) -> (DiskTransfer, Arc<DiskLedger>) {
    let (copy, first) = (rig.copy(), rig.register());
    let _second = rig.register();
    rig.reads.end(0, Ok(100));
    assert!(rig.claim(&copy, Some(&first)));
    (copy, first)
}

fn assert_retained(rig: &Copying) {
    let error = dense_release(true, Some(&rig.tier)).unwrap_err();
    assert!(error.to_string().contains("a disk copy did not retire"));
    assert_eq!(rig.reads.started(), 1);
}

#[test]
fn a_disk_copy_refused_before_enqueue_returns_its_window_and_allows_dense_release() {
    let rig = Copying::new();
    let (copy, first) = first_copy(&rig);
    assert_eq!(
        rig.tier.enqueue_copy(&first, 0, || Err("enqueue refused")),
        Err("enqueue refused")
    );
    copy.ended(Some(&first));
    assert_eq!(rig.reads.started(), 2);
    assert!(dense_release(true, Some(&rig.tier)).is_ok());
}

#[test]
fn a_disk_write_with_no_recorded_marker_prevents_dense_release_and_window_reuse() {
    let rig = Copying::new();
    let (copy, first) = first_copy(&rig);
    rig.tier.enqueue_copy(&first, 0, || Ok::<(), io::Error>(())).unwrap();
    // The write was enqueued, but the lane failed to record its marker. There is no retirement frame.
    copy.ended(Some(&first));
    assert_retained(&rig);
}

#[test]
fn a_disk_write_releases_backing_and_window_only_after_a_late_marker_is_confirmed() {
    let rig = Copying::new();
    let (copy, first) = first_copy(&rig);
    let clock = StepClock::new();
    let (lanes, timelines) = FakeTimeline::pool_stepped(&["disk copy"], &clock);
    let cost = Duration::from_millis(1);
    let marker = timelines[0].submit(cost, &[]);
    let context = DeviceContext::over(lanes);

    rig.tier.enqueue_copy(&first, 0, || Ok::<(), io::Error>(())).unwrap();
    let frame = rig.tier.retirement_frame(
        0,
        &first,
        0,
        move || context.confirmed(marker, || false),
        || {
            panic!("a confirmed write quarantined its window");
        },
    );
    copy.ended(Some(&first));
    assert_retained(&rig);
    clock.advance_by(cost);
    DefaultExecutor::new().run(frame.into_box());
    assert_eq!(rig.reads.started(), 2);
    assert!(dense_release(true, Some(&rig.tier)).is_ok());
}

#[test]
fn dropping_an_unconfirmed_disk_retirement_keeps_backing_and_quarantines_the_window() {
    let rig = Copying::new();
    let (copy, first) = first_copy(&rig);
    let quarantined = Arc::new(AtomicBool::new(false));
    let told = Arc::clone(&quarantined);
    rig.tier.enqueue_copy(&first, 0, || Ok::<(), io::Error>(())).unwrap();
    let frame = rig.tier.retirement_frame(
        0,
        &first,
        0,
        || false,
        move || {
            told.store(true, Ordering::Release);
        },
    );
    drop(frame);
    copy.ended(Some(&first));
    assert!(quarantined.load(Ordering::Acquire));
    assert!(first.failure().unwrap().contains("not confirmed"));
    assert_retained(&rig);
}
