//! The asynchronous file steps the checkpoint readers and the writer chain: open, length, positioned read.
//!
//! A step that the I/O engine or the runtime accepted and later discards unrun ends its call with
//! [`CheckpointError::Closed`] ([`Next`], [`Closing`]). RustEE may discard a frame from the tail of a pull, where a
//! worker must not push, so a continuation that is told `Closed` only records or reports the result: it never
//! offers or submits new work (the writer does not offer the removal of its `.part` file then; it says the file was
//! left). A function that returns `Err` started nothing: it disarms its [`Next`] and never calls it.

use std::io::Error as IoError;
use std::path::Path;
use std::sync::Arc;

use euhedral_inference_runtime::{Handoff, HostRuntime, raw_file};
use euhedral_io::{AsyncIo, IoDoneOwned, OpenSpec, OwnedFile};

use super::CheckpointError;
use crate::step::{Kind, follow};

/// Where a result goes: called once, from a frame, and must not wait.
pub type Done<T> = Arc<dyn Fn(Result<T, CheckpointError>) + Send + Sync>;

/// The continuation of a call while a chain holds it. A chain that is dropped without ending (a step that the runtime or
/// the I/O engine accepted and later discarded unrun, because it is closing) ends the call with
/// [`CheckpointError::Closed`], once. [`Closing::release`] takes the continuation back, for the step that ends the
/// call itself or for the call that returns `Err` and calls nothing.
pub(crate) struct Closing<T>(Option<Done<T>>);

impl<T> Closing<T> {
    pub(crate) fn new(then: Done<T>) -> Self {
        Self(Some(then))
    }

    /// The continuation; the guard is spent, and dropping it says nothing.
    pub(crate) fn release(mut self) -> Option<Done<T>> {
        self.0.take()
    }

    /// Ends the call with `result`.
    pub(crate) fn end(self, result: Result<T, CheckpointError>) {
        if let Some(then) = self.release() {
            then(result);
        }
    }
}

impl<T> Drop for Closing<T> {
    // This runs the caller's continuation inside a drop, on the thread of the runtime or engine that discards the step.
    fn drop(&mut self) {
        if let Some(then) = self.0.take() {
            then(Err(CheckpointError::Closed));
        }
    }
}

/// What follows a step: the result of one read or open, taken once. Dropped without being called (the step that
/// carried it was discarded unrun), it is called with [`CheckpointError::Closed`], so the chain it continues ends.
pub(crate) struct Next<T>(Option<Step<T>>);

/// The body of a [`Next`].
type Step<T> = Box<dyn FnOnce(Result<T, CheckpointError>) + Send>;

impl<T> Next<T> {
    pub(crate) fn new(next: impl FnOnce(Result<T, CheckpointError>) + Send + 'static) -> Self {
        Self(Some(Box::new(next)))
    }

    pub(crate) fn call(mut self, result: Result<T, CheckpointError>) {
        if let Some(next) = self.0.take() {
            next(result);
        }
    }

    /// Drops the step without calling it: the call that returns `Err` started nothing.
    fn disarm(mut self) {
        self.0.take();
    }

    /// Hands `start` the cell the submitted step takes `self` from, and starts it. A submission that returns `Err`
    /// dropped the step and says so by the error: `self` is not called then. A step dropped after the submission
    /// returned `Ok` drops the last holder, which calls `self` with `Closed`.
    fn submit(
        self,
        context: &str,
        start: impl FnOnce(Parked<T>) -> Result<(), IoError>,
    ) -> Result<(), CheckpointError> {
        let cell = Handoff::new();
        cell.send(self);
        start(Parked(Arc::clone(&cell))).map_err(|error| {
            if let Some(next) = cell.take() {
                next.disarm();
            }
            submit_error(context, error)
        })
    }
}

impl<T> Drop for Next<T> {
    fn drop(&mut self) {
        if let Some(next) = self.0.take() {
            next(Err(CheckpointError::Closed));
        }
    }
}

/// Where a submitted step finds its [`Next`].
struct Parked<T>(Arc<Handoff<Next<T>>>);

impl<T> Parked<T> {
    fn take(&self) -> Option<Next<T>> {
        self.0.take()
    }
}

/// The error a failed submission becomes.
pub(crate) fn submit_error(context: &str, error: IoError) -> CheckpointError {
    CheckpointError::io(context, error)
}

/// Opens without truncating. The writer checks the handle against its inputs before using it.
#[cfg(unix)]
pub(crate) fn open_temporary(
    io: &AsyncIo,
    _host: &HostRuntime,
    path: &Path,
    then: impl FnOnce(Result<OwnedFile, IoError>) + Send + 'static,
) -> Result<(), IoError> {
    use euhedral_io::Create;

    io.open_path(
        path,
        OpenSpec {
            read: true,
            write: true,
            create: Create::IfMissing,
            ..OpenSpec::default()
        },
        Box::new(move |opened| follow(Kind::Resolve, move || Some(opened), then)),
    )
    .map_err(|refused| refused.into_error())
}

/// The overlapped handle denies other writers until publication or cleanup. Delete sharing
/// lets the OS rename or remove the temporary file with its identity handle still open.
#[cfg(windows)]
#[allow(
    clippy::disallowed_methods,
    reason = "the host frame opens an overlapped file with exclusive write sharing"
)]
pub(crate) fn open_temporary(
    io: &AsyncIo,
    host: &HostRuntime,
    path: &Path,
    then: impl FnOnce(Result<OwnedFile, IoError>) + Send + 'static,
) -> Result<(), IoError> {
    use std::fs::OpenOptions;
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_DELETE: u32 = 4;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;

    if io.is_complete() {
        return Err(IoError::other("the I/O engine is closed"));
    }
    let path = path.to_owned();
    host.spawn_then(
        move |ran| {
            ran.then(|| {
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
                    .custom_flags(FILE_FLAG_OVERLAPPED | FILE_FLAG_OPEN_REPARSE_POINT)
                    .open(path)
                    .map(OwnedFile::from)
            })
        },
        then,
    )
    .map_err(|_| IoError::other("the host runtime is closed"))
}

/// Opens `path` for reading. `Err` started nothing, and `next` is never called.
pub(crate) fn open_read(io: &AsyncIo, path: &Path, next: Next<OwnedFile>) -> Result<(), CheckpointError> {
    let context = path.display().to_string();
    let failed = context.clone();
    next.submit(&failed, |parked| {
        io.open_path(
            path,
            OpenSpec::default(),
            Box::new(move |opened| {
                follow(
                    Kind::Resolve,
                    move || {
                        let next = parked.take()?;
                        let result =
                            opened.map_err(|error| CheckpointError::io(format!("cannot open {context}"), error));
                        Some((next, result))
                    },
                    |(next, result)| next.call(result),
                )
            }),
        )
        .map_err(IoError::from)
    })
}

/// Reads `len` bytes at `offset` of `file`; a file that ends first is an error. `file` stays open until `next` runs.
/// `Err` started nothing, and `next` is never called.
pub(crate) fn read_exact(
    io: &AsyncIo,
    file: Arc<OwnedFile>,
    offset: u64,
    len: usize,
    context: String,
    next: Next<Vec<u8>>,
) -> Result<(), CheckpointError> {
    if len == 0 {
        next.disarm();
        return Err(CheckpointError::Invalid(format!("{context}: a read of no bytes")));
    }
    let raw = raw_file(&file);
    let failed = context.clone();
    next.submit(&failed, |parked| {
        io.read_into(
            raw,
            offset,
            vec![0u8; len],
            Box::new(move |done: IoDoneOwned<Vec<u8>>| {
                follow(
                    Kind::Resolve,
                    move || Some((parked.take()?, finish(done, len, &context), file)),
                    |(next, result, _open)| next.call(result),
                )
            }),
        )
        .map_err(IoError::from)
    })
}

/// The memory of a finished read of `len` bytes, or why it failed.
pub(crate) fn finish<B>(done: IoDoneOwned<B>, len: usize, context: &str) -> Result<B, CheckpointError> {
    match (done.result, done.buf) {
        (Ok(moved), Some(memory)) if moved == len => Ok(memory),
        (Ok(moved), Some(_)) => Err(CheckpointError::Format(format!(
            "{context}: the file ends after {moved} of {len} bytes"
        ))),
        (Ok(_), None) => Err(CheckpointError::Invalid(format!("{context}: the read was abandoned"))),
        (Err(error), _) => Err(CheckpointError::io(format!("cannot read {context}"), error)),
    }
}

/// Reads a whole file: open, length, read. `then` gets its bytes. `Err` started nothing and never calls `then`.
pub(crate) fn read_file(io: &Arc<AsyncIo>, path: &Path, then: Done<Vec<u8>>) -> Result<(), CheckpointError> {
    let context = path.display().to_string();
    let io_next = Arc::clone(io);
    open_read(
        io,
        path,
        Next::new(move |opened| match opened {
            Err(error) => then(Err(error)),
            Ok(file) => sized(io_next, Arc::new(file), context, then),
        }),
    )
}

/// The length step of [`read_file`].
fn sized(io: Arc<AsyncIo>, file: Arc<OwnedFile>, context: String, then: Done<Vec<u8>>) {
    let report = Arc::clone(&then);
    let io_next = Arc::clone(&io);
    let again = Arc::clone(&file);
    let read_context = context.clone();
    let next = Next::new(move |length| match length {
        Err(error) => then(Err(error)),
        Ok(0) => then(Ok(Vec::new())),
        Ok(length) => match usize::try_from(length) {
            Err(_) => then(Err(CheckpointError::Invalid(format!(
                "{read_context}: {length} bytes do not fit in memory"
            )))),
            Ok(length) => {
                let report = Arc::clone(&then);
                let next = Next::new(move |bytes| then(bytes));
                if let Err(error) = read_exact(&io_next, file, 0, length, read_context, next) {
                    report(Err(error));
                }
            }
        },
    });
    if let Err(error) = file_length(&io, again, context, next) {
        report(Err(error));
    }
}

/// The length of `file`. `file` stays open until `next` runs. `Err` started nothing, and `next` is never called.
pub(crate) fn file_length(
    io: &AsyncIo,
    file: Arc<OwnedFile>,
    context: String,
    next: Next<u64>,
) -> Result<(), CheckpointError> {
    let raw = raw_file(&file);
    let failed = context.clone();
    next.submit(&failed, |parked| {
        io.file_len(
            raw,
            Box::new(move |length| {
                follow(
                    Kind::Resolve,
                    move || {
                        let next = parked.take()?;
                        let result =
                            length.map_err(|error| CheckpointError::io(format!("cannot size {context}"), error));
                        Some((next, result, file))
                    },
                    |(next, result, _open)| next.call(result),
                )
            }),
        )
        .map_err(IoError::from)
    })
}

#[cfg(test)]
#[path = "../../tests/unit/checkpoint/io.rs"]
mod tests;
