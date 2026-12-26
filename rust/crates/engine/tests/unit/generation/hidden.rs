use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use std::time::Duration;

use euhedral_core::generics::AbstractExecutor;
use euhedral_core::impls::DefaultExecutor;
use euhedral_inference_runtime::Handoff;

use super::*;

struct Sink {
    calls: Arc<AtomicUsize>,
    fails: bool,
}

impl HiddenSink for Sink {
    fn rows(&mut self, _position: u64, _rows: usize, _hidden: &[u8], _logits: Option<&[u8]>) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        assert!(!self.fails, "injected application callback failure");
    }
}

fn delivery(calls: &Arc<AtomicUsize>, outcome: &Arc<AtomicUsize>, fails: bool) -> Task {
    let sink = Box::new(Sink {
        calls: Arc::clone(calls),
        fails,
    });
    let outcome = Arc::clone(outcome);
    deliver(
        0,
        sink,
        |sink| sink.rows(0, 1, &[0, 0], None),
        move |returned| {
            let result = if returned.is_some() { 2 } else { 1 };
            assert_eq!(outcome.swap(result, Ordering::Relaxed), 0);
        },
    )
}

#[test]
fn a_hidden_delivery_that_never_runs_reports_failure_without_calling_the_sink() {
    let calls = Arc::new(AtomicUsize::new(0));
    let outcome = Arc::new(AtomicUsize::new(0));
    drop(delivery(&calls, &outcome, false));
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(outcome.swap(0, Ordering::Relaxed), 1);

    let mut frame = delivery(&calls, &outcome, false);
    assert!(frame.header_mut().lend_kill_switch(Arc::new(AtomicBool::new(true))));
    DefaultExecutor::new().run(frame.into_box());
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(outcome.load(Ordering::Relaxed), 1);
}

#[test]
fn a_hidden_sink_is_returned_only_after_its_row_callback_succeeds() {
    let calls = Arc::new(AtomicUsize::new(0));
    let outcome = Arc::new(AtomicUsize::new(0));
    DefaultExecutor::new().run(delivery(&calls, &outcome, true).into_box());
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(outcome.swap(0, Ordering::Relaxed), 1);

    DefaultExecutor::new().run(delivery(&calls, &outcome, false).into_box());
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert_eq!(outcome.load(Ordering::Relaxed), 2);
}

#[test]
fn a_discarded_final_hidden_delivery_turns_a_length_outcome_into_a_failure() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut hidden = Hidden::new(Box::new(Sink {
        calls: Arc::clone(&calls),
        fails: false,
    }));
    let sink = hidden.sink.take().unwrap();
    let answer = Handoff::new();
    let told = Arc::clone(&answer);
    let frame = deliver(
        0,
        sink,
        |sink| sink.rows(0, 1, &[0, 0], None),
        move |returned| told.send(returned),
    );
    let mut outcome = GenerationOutcome {
        reason: FinishReason::Length,
        prompt_tokens: 1,
        generated: 1,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: 0,
    };
    drop(frame);
    assert_eq!(
        hidden.settle_delivery(answer.take().unwrap()),
        Some("delivery of the hidden rows did not finish")
    );
    assert!(!hidden.busy());
    hidden.apply_delivery_result(&mut outcome);
    assert_eq!(
        outcome.reason,
        FinishReason::Failed("delivery of the hidden rows did not finish".to_string())
    );
    assert_eq!(outcome.generated, 1);
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    for reason in [
        FinishReason::Cancelled,
        FinishReason::Failed("earlier quantum".to_string()),
    ] {
        outcome.reason = reason.clone();
        hidden.apply_delivery_result(&mut outcome);
        assert_eq!(outcome.reason, reason);
    }
}
