use std::sync::atomic::{AtomicUsize, Ordering};

use euhedral_io::AsyncIo;

use super::*;

/// A `Next` that counts its calls.
fn counting<T: 'static>() -> (Arc<AtomicUsize>, Next<T>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    let next = Next::new(move |_| {
        counted.fetch_add(1, Ordering::SeqCst);
    });
    (calls, next)
}

fn closed_io() -> Arc<AsyncIo> {
    #[allow(clippy::unwrap_used, reason = "a test: a failed open stops it")]
    let io = AsyncIo::open().unwrap();
    io.complete();
    io
}

#[allow(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    reason = "a test: a failed open stops it, and the file only has to exist"
)]
fn some_file() -> Arc<OwnedFile> {
    // An anonymous temporary file: a path under the crate is not there in a sandboxed test run.
    Arc::new(OwnedFile::from(tempfile::tempfile().unwrap()))
}

// Mutant caught: a refused submission that leaves its `Next` armed, so the drop calls it with `Closed`.
#[test]
fn a_refused_open_length_or_read_returns_err_and_never_calls_next() {
    let io = closed_io();
    let (calls, next) = counting();
    assert!(open_read(&io, Path::new("absent"), next).is_err());
    let (length_calls, next) = counting();
    assert!(file_length(&io, some_file(), "file".to_owned(), next).is_err());
    let (read_calls, next) = counting();
    assert!(read_exact(&io, some_file(), 0, 4, "file".to_owned(), next).is_err());
    let counts = [calls, length_calls, read_calls].map(|calls| calls.load(Ordering::SeqCst));
    assert_eq!(counts, [0, 0, 0]);
}

// Mutant caught: an early refusal (a read of no bytes) that drops its `Next` armed.
#[test]
fn a_read_of_no_bytes_returns_err_and_never_calls_next() {
    let io = closed_io();
    let (calls, next) = counting();
    assert!(read_exact(&io, some_file(), 0, 0, "file".to_owned(), next).is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

// Mutant caught: a `Next` or `Closing` dropped uncalled that says nothing (the caller waits for ever), or that
// runs a second time after it was called.
#[test]
fn a_next_dropped_uncalled_is_told_the_closing_error_once() {
    let told = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&told);
    let next = Next::<()>::new(move |result| {
        assert!(matches!(result, Err(CheckpointError::Closed)));
        seen.fetch_add(1, Ordering::SeqCst);
    });
    drop(next);
    assert_eq!(told.load(Ordering::SeqCst), 1);

    let (calls, next) = counting::<()>();
    next.call(Ok(()));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
