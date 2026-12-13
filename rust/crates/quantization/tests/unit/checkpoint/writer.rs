use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// A continuation that counts its calls and keeps what it was last told.
fn recording() -> (Arc<AtomicU64>, Arc<Handoff<String>>, Done<()>) {
    let calls = Arc::new(AtomicU64::new(0));
    let told = Handoff::new();
    let (counted, sink) = (Arc::clone(&calls), Arc::clone(&told));
    let then: Done<()> = Arc::new(move |result| {
        counted.fetch_add(1, Ordering::SeqCst);
        sink.send(result.map_or_else(|error| error.to_string(), |()| "ok".to_owned()));
    });
    (calls, told, then)
}

// Mutant caught: a guard that drops the continuation with it, or says something when the write ended itself.
#[test]
fn a_chain_dropped_unended_ends_the_call_and_one_that_ended_says_nothing() {
    let (calls, told, then) = recording();
    drop(Closing::new(then));
    assert_eq!(told.take(), Some(CheckpointError::Closed.to_string()));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let (calls, told, then) = recording();
    Closing::new(Arc::clone(&then)).end(Ok(()));
    drop(Closing::new(then).release());
    assert_eq!(told.take(), Some("ok".to_owned()));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

// Mutant caught: a removal that is discarded unrun and drops the failure with it (the caller waits for ever), or
// that reports twice.
#[test]
fn a_removal_dropped_unrun_reports_the_failure_and_the_file_left() {
    let (calls, told, then) = recording();
    drop(Removal {
        error: Some(CheckpointError::Invalid("boom".to_owned())),
        then,
    });
    assert_eq!(
        told.take().as_deref(),
        Some("boom; the .part file was not removed: the I/O engine is closed")
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let (calls, told, then) = recording();
    Removal {
        error: Some(CheckpointError::Invalid("boom".to_owned())),
        then,
    }
    .end(Ok(()));
    assert_eq!(told.take().as_deref(), Some("boom"));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
