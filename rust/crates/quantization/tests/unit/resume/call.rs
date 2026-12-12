//! The continuation of a call: refused, dropped and finished steps.

use std::io;
use std::sync::atomic::AtomicUsize;

use super::*;

/// A call whose continuation records what it was given.
fn recording() -> (Call<u32>, Arc<Records>) {
    let records = Arc::new(Records::default());
    let sink = Arc::clone(&records);
    let call = Call::new(Box::new(move |result| {
        sink.take(result);
        idle()
    }));
    (call, records)
}

#[derive(Default)]
struct Records {
    calls: AtomicUsize,
    last: ClaimCell<Option<Result<u32, ResumeError>>>,
}

impl Records {
    fn take(&self, result: Result<u32, ResumeError>) {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(mut claim) = self.last.try_claim() {
            *claim = Some(result);
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn last(&self) -> Option<Result<u32, ResumeError>> {
        self.last.try_claim().and_then(|mut claim| claim.take())
    }
}

fn refusal<C>(then: C) -> Refused<C, ()> {
    Refused {
        error: io::Error::other("the engine refused"),
        then,
        buf: (),
    }
}

#[test]
fn a_step_refused_at_submit_returns_the_error_and_never_calls_the_continuation() {
    let (call, records) = recording();
    let outcome = call.submit((), |watch| Err(refusal(watch)));
    assert!(
        matches!(outcome, Err(ResumeError::Io(_))),
        "the refusal is the caller's error"
    );
    assert_eq!(
        records.calls(),
        0,
        "the call was not ended by a step that never started"
    );
}

#[test]
fn a_step_accepted_and_dropped_unrun_ends_the_call_with_closed() {
    let (call, records) = recording();
    let kept = Arc::new(ClaimCell::new(None));
    let slot = Arc::clone(&kept);
    let outcome = call.submit((), move |watch: Watch<u32, ()>| {
        if let Some(mut claim) = slot.try_claim() {
            *claim = Some(watch);
        }
        Ok::<(), Refused<(), ()>>(())
    });
    assert!(outcome.is_ok(), "the step was accepted");
    assert_eq!(
        records.calls(),
        0,
        "an accepted step that is pending does not end the call"
    );
    drop(kept.try_claim().and_then(|mut claim| claim.take()));
    assert_eq!(records.calls(), 1);
    assert!(matches!(records.last(), Some(Err(ResumeError::Closed))));
}

#[test]
fn a_step_that_ran_does_not_end_the_call_when_its_closure_goes_away() {
    let (call, records) = recording();
    let kept = Arc::new(ClaimCell::new(None));
    let slot = Arc::clone(&kept);
    let outcome = call.submit(7_u8, move |watch: Watch<u32, u8>| {
        if let Some(mut claim) = slot.try_claim() {
            *claim = Some(watch);
        }
        Ok::<(), Refused<(), ()>>(())
    });
    assert!(outcome.is_ok());
    let watch = kept.try_claim().and_then(|mut claim| claim.take());
    let (again, held) = watch.map(Watch::take).expect("the step's closure was kept");
    assert_eq!(held, 7, "the step gets back what it kept");
    assert_eq!(records.calls(), 0, "running a step does not end the call");
    drop(again.finish(Ok(5)));
    assert_eq!(records.calls(), 1);
    assert!(matches!(records.last(), Some(Ok(5))));
}

#[test]
fn a_later_step_refused_after_an_earlier_one_was_accepted_reports_its_error() {
    let (call, records) = recording();
    let first = call.submit((), |watch| {
        let (again, ()) = watch.take();
        drop(again);
        Ok::<(), Refused<(), ()>>(())
    });
    assert!(first.is_ok());
    let second = call.submit((), |watch| Err(refusal(watch)));
    let reported = call.fail(second);
    drop(reported);
    assert_eq!(records.calls(), 1, "the refused step ends the call with its error");
    assert!(matches!(records.last(), Some(Err(ResumeError::Io(_)))));
}

#[test]
fn the_continuation_runs_exactly_once_however_many_steps_end_the_call() {
    let (call, records) = recording();
    drop(call.finish(Ok(1)));
    drop(call.finish(Ok(2)));
    drop(call.fail::<()>(Err(ResumeError::Closed)));
    assert_eq!(records.calls(), 1);
    assert!(matches!(records.last(), Some(Ok(1))), "the first ending wins");
}
