// A frame calls its closure once on every path: executed, killed, refused and dropped.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use euhedral_core::frames::FrameBox;
use euhedral_core::generics::AbstractExecutor;
use euhedral_core::impls::DefaultExecutor;

use super::*;

/// What the closures of one test saw: how often each answer came.
#[derive(Default)]
struct Calls {
    ran: AtomicUsize,
    did_not_run: AtomicUsize,
    body: AtomicUsize,
}

impl Calls {
    /// A closure that counts its answer and, when it ran, its body.
    fn work(self: &Arc<Self>) -> impl FnOnce(bool) + Send + 'static {
        let calls = Arc::clone(self);
        move |ran| {
            if ran {
                calls.body.fetch_add(1, Ordering::SeqCst);
                calls.ran.fetch_add(1, Ordering::SeqCst);
            } else {
                calls.did_not_run.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    fn seen(&self) -> (usize, usize, usize) {
        (
            self.ran.load(Ordering::SeqCst),
            self.did_not_run.load(Ordering::SeqCst),
            self.body.load(Ordering::SeqCst),
        )
    }
}

#[test]
fn an_executed_frame_runs_its_body_exactly_once() {
    let calls = Arc::new(Calls::default());
    DefaultExecutor::new().run(FrameBox::from(OnceFrame::ordered(7, calls.work())));
    assert_eq!(
        calls.seen(),
        (1, 0, 1),
        "(ran, did not run, body runs) of an executed frame"
    );
}

#[test]
fn a_killed_frame_reports_did_not_run_once_and_never_runs_its_body() {
    let calls = Arc::new(Calls::default());
    let mut frame = OnceFrame::unordered(3, calls.work());
    assert!(frame.header_mut().lend_kill_switch(Arc::new(AtomicBool::new(false))));
    let mut frame = FrameBox::from(frame);
    frame.kill();
    DefaultExecutor::new().run(frame);
    assert_eq!(
        calls.seen(),
        (0, 1, 0),
        "(ran, did not run, body runs) of a killed frame"
    );
}

#[test]
fn a_frame_dropped_without_running_reports_did_not_run_once() {
    let calls = Arc::new(Calls::default());
    drop(OnceFrame::ordered(7, calls.work()));
    assert_eq!(
        calls.seen(),
        (0, 1, 0),
        "(ran, did not run, body runs) of a dropped frame"
    );
}

#[test]
fn ordered_frames_carry_the_given_id_hash_and_unordered_frames_a_seeded_one() {
    let ordered = OnceFrame::ordered(41, |_| {});
    assert_eq!(ordered.header().id_hash(), 41, "the id hash of an ordered frame");
    assert!(ordered.header().is_ordered(), "an ordered frame routes by its id hash");

    let first = OnceFrame::unordered(1, |_| {});
    let again = OnceFrame::unordered(1, |_| {});
    let other = OnceFrame::unordered(2, |_| {});
    assert!(
        !first.header().is_ordered(),
        "an unordered frame routes by a seeded hash"
    );
    assert_eq!(
        first.header().routing_hash(),
        again.header().routing_hash(),
        "one seed gives one routing hash"
    );
    assert_ne!(
        first.header().routing_hash(),
        other.header().routing_hash(),
        "two seeds give two routing hashes"
    );
}

#[test]
fn a_body_that_panics_ends_its_frame_without_a_second_call() {
    let calls = Arc::new(Calls::default());
    let work = calls.work();
    let frame = OnceFrame::ordered(7, move |ran| {
        work(ran);
        panic!("the body failed");
    });
    DefaultExecutor::new().run(FrameBox::from(frame));
    assert_eq!(
        calls.seen(),
        (1, 0, 1),
        "(ran, did not run, body runs) of a body that panicked"
    );
}
