//! The resume file: the one file a long run overwrites in place and resumes from. It is a header of properties (what
//! the run is, how far it got, which sections hold whole data) and, after it, sections at fixed offsets.
//!
//! The order of a save is the caller's, and the file makes each step of it safe:
//! 1. check the header that will be written last ([`Header::check`]): a header that does not fit is found while the old
//!    state is whole;
//! 2. write a header that marks the sections about to change invalid ([`ResumeFile::set_header`]);
//! 3. write the sections ([`ResumeFile::write`]);
//! 4. make them durable ([`ResumeFile::sync`]);
//! 5. write the header that marks them valid; it is itself written between two durability barriers.
//!
//! A stop at any point leaves the old state or the new one, never a mix.
//!
//! Every call returns at once. It starts the work and hands its result to the continuation the caller gave, which
//! returns the frame that carries on. A call whose first step the I/O engine refuses returns that error and drops its
//! continuation. A later step that is refused is told to the continuation as an error. A step that the I/O engine
//! accepted and later discards unrun (it is closing) ends its call with [`ResumeError::Closed`]. Each continuation
//! waits in a take-once claim cell until a step ends the call, so it runs at most once; the one call whose
//! continuation does not run is a call that returned an error. A continuation may call [`ResumeFile::remove`] on the
//! handle it was started from, once the caller of the call has dropped its own: no step holds a handle while its
//! continuation runs.

mod call;
mod header;

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use euhedral_core::frames::FrameBox;
use euhedral_inference_runtime::{Handoff, raw_file};
use euhedral_io::{AsyncIo, Continuation, Create, IoBuf, IoDone, OpenSpec, OwnedFile};
use thiserror::Error;

use call::Call;
pub use header::Header;

use crate::step::idle;

/// Bytes of the header; the sections start after it.
pub const HEADER: u64 = 4096;

/// What can go wrong with a resume file.
#[derive(Debug, Error)]
pub enum ResumeError {
    #[error("{0}")]
    Io(#[from] io::Error),
    #[error("the I/O engine is closed: the call did not complete")]
    Closed,
    #[error("the resume header is {bytes} bytes, more than the {HEADER} it may take")]
    HeaderTooLarge { bytes: usize },
    #[error("the resume header is malformed: {why}")]
    HeaderText { why: String },
    #[error("the resume file ends at {at}, before the end of what was asked for")]
    ShortRead { at: u64 },
    #[error("the resume file has another handle in use")]
    Busy,
    #[error("the section runs past the largest file offset")]
    Offset,
}

/// What a call's continuation is told.
pub type Then<T> = Continuation<Result<T, ResumeError>>;

/// The file and the way to reach it.
struct Inner {
    file: OwnedFile,
    io: Arc<AsyncIo>,
    path: PathBuf,
}

/// A resume file. A handle is cheap to copy; the file closes with the last one.
#[derive(Clone)]
pub struct ResumeFile {
    inner: Arc<Inner>,
}

impl Debug for ResumeFile {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter
            .debug_struct("ResumeFile")
            .field("path", &self.inner.path)
            .finish_non_exhaustive()
    }
}

impl ResumeFile {
    /// Opens the file at `path`, creating it empty if it is missing.
    pub fn open(io: &Arc<AsyncIo>, path: &Path, then: Then<ResumeFile>) -> Result<(), ResumeError> {
        let spec = OpenSpec {
            read: true,
            write: true,
            create: Create::IfMissing,
            unix_mode: 0o644,
        };
        ResumeFile::open_with(io, path, spec, then)
    }

    /// Opens the file at `path` for reading only. A missing file is an I/O error of kind `NotFound` and nothing is
    /// created; a file the caller may not write opens. The calls that write, sync, truncate or remove then fail.
    pub fn open_read_only(io: &Arc<AsyncIo>, path: &Path, then: Then<ResumeFile>) -> Result<(), ResumeError> {
        let spec = OpenSpec {
            read: true,
            write: false,
            create: Create::Never,
            unix_mode: 0o644,
        };
        ResumeFile::open_with(io, path, spec, then)
    }

    fn open_with(io: &Arc<AsyncIo>, path: &Path, spec: OpenSpec, then: Then<ResumeFile>) -> Result<(), ResumeError> {
        let call = Call::new(then);
        let (io_held, path_held) = (Arc::clone(io), path.to_owned());
        call.submit((), move |watch| {
            let opened = move |opened: io::Result<OwnedFile>| {
                let (call, ()) = watch.take();
                call.finish(opened.map_err(ResumeError::Io).map(|file| ResumeFile {
                    inner: Arc::new(Inner {
                        file,
                        io: io_held,
                        path: path_held,
                    }),
                }))
            };
            io.open_path(path, spec, Box::new(opened))
        })
    }

    /// The length of the file in bytes.
    pub fn len(&self, then: Then<u64>) -> Result<(), ResumeError> {
        let (io, file) = (Arc::clone(&self.inner.io), raw_file(&self.inner.file));
        let call = Call::new(then);
        call.submit(self.clone(), move |watch| {
            let measured = move |len: io::Result<u64>| {
                let (call, held) = watch.take();
                drop(held);
                call.finish(len.map_err(ResumeError::Io))
            };
            io.file_len(file, Box::new(measured))
        })
    }

    /// Ends a call that has nothing to wait for: `then` runs as the continuation of a length query of the file, so
    /// its frame runs where every other continuation's does. The result of the query is not used.
    pub fn settled(&self, then: Then<()>) -> Result<(), ResumeError> {
        self.clone().resolve(Ok(()), &Call::new(then))
    }

    /// The header on disk: empty for a new file, and for one that is shorter than a header.
    pub fn header(&self, then: Then<Header>) -> Result<(), ResumeError> {
        let (io, file) = (Arc::clone(&self.inner.io), raw_file(&self.inner.file));
        let call = Call::new(then);
        call.submit(self.clone(), move |watch| {
            let measured = move |len: io::Result<u64>| {
                let (call, me) = watch.take();
                match len {
                    Err(error) => {
                        drop(me);
                        call.finish(Err(error.into()))
                    }
                    Ok(len) if len < HEADER => {
                        drop(me);
                        call.finish(Ok(Header::new()))
                    }
                    Ok(_) => {
                        let header = call.clone();
                        let bytes = Call::<Vec<u8>>::new(Box::new(move |bytes| {
                            header.finish(bytes.and_then(|bytes| Header::decode(&bytes)))
                        }));
                        let started = me.read_call(0, HEADER as usize, &bytes);
                        bytes.fail(started)
                    }
                }
            };
            io.file_len(file, Box::new(measured))
        })
    }

    /// Replaces the header with `header`, making the sections written before it durable first and the header itself
    /// durable after. The header is checked first: one that does not fit returns the error and touches nothing.
    pub fn set_header(&self, header: &Header, then: Then<()>) -> Result<(), ResumeError> {
        self.clone().set_header_owned(header, then)
    }

    /// [`set_header`](ResumeFile::set_header) that takes the caller's handle: the caller keeps none while the call runs.
    fn set_header_owned(self, header: &Header, then: Then<()>) -> Result<(), ResumeError> {
        let bytes = header.encode()?;
        let call = Call::new(then);
        let keep = self.clone();
        let barrier = {
            let call = call.clone();
            move |synced: Result<(), ResumeError>| {
                if let Err(error) = synced {
                    drop(keep);
                    return call.finish(Err(error));
                }
                let again = keep.clone();
                let last = call.clone();
                let written = Call::<u64>::new(Box::new(move |written| match written {
                    Ok(_) => {
                        let started = again.sync_call(&last);
                        last.fail(started)
                    }
                    Err(error) => {
                        drop(again);
                        last.finish(Err(error))
                    }
                }));
                let started = keep.write_call(0, bytes, &written);
                written.fail(started)
            }
        };
        self.sync_call(&Call::new(Box::new(barrier)))
    }

    /// Ends a file that is being written under a temporary name: writes `header` last, durably, then cuts the file to
    /// `len` bytes, makes it durable, closes it and renames it to `to`, replacing a file of that name. A stop at any point
    /// leaves `to` as it was or as the whole new file. The call takes the handle and the file must have no other: it ends
    /// with [`ResumeError::Busy`] otherwise. Errors of a step that could not start reach `then`; the call itself returns
    /// an error only when the header does not fit, and then `then` is dropped unrun.
    pub fn finish(self, header: &Header, len: u64, to: &Path, then: Then<()>) -> Result<(), ResumeError> {
        header.check()?;
        let parked = Handoff::new();
        parked.send(then);
        let (waiting, to_held, again) = (Arc::clone(&parked), to.to_owned(), self.clone());
        let sealed = Box::new(move |written: Result<(), ResumeError>| -> FrameBox {
            if let Err(error) = written {
                return end_parked(&waiting, Err(error));
            }
            let ending = Arc::clone(&waiting);
            let started = again.seal(len, &to_held, Box::new(move |result| end_parked(&ending, result)));
            match started {
                Ok(()) => idle(),
                Err(error) => end_parked(&waiting, Err(error)),
            }
        });
        self.set_header_owned(header, sealed)
    }

    /// Writes `bytes` at `offset`; `then` is told the offset after them.
    pub fn write(&self, offset: u64, bytes: Vec<u8>, then: Then<u64>) -> Result<(), ResumeError> {
        self.clone().write_call(offset, bytes, &Call::new(then))
    }

    fn write_call(self, offset: u64, bytes: Vec<u8>, call: &Call<u64>) -> Result<(), ResumeError> {
        let end = offset.checked_add(bytes.len() as u64).ok_or(ResumeError::Offset)?;
        let filled = bytes.len();
        if filled == 0 {
            return self.resolve(Ok(end), call);
        }
        let (io, file) = (Arc::clone(&self.inner.io), raw_file(&self.inner.file));
        call.submit(self, move |watch| {
            let written = move |done: IoDone| {
                let (call, held) = watch.take();
                drop(held);
                // The I/O engine resubmits a write that moved fewer bytes than asked, and reports a write that
                // moved none as an error, so a write that completes moved all of them.
                call.finish(done.result.map(|_| end).map_err(ResumeError::from))
            };
            io.write(file, offset, IoBuf { bytes, filled }, Box::new(written))
        })
    }

    /// [`write`](ResumeFile::write) that takes the handle and gives it back to the continuation with the offset after
    /// the bytes: the caller holds none while the call runs, so the continuation can be the file's last holder.
    pub fn write_through(self, offset: u64, bytes: Vec<u8>, then: Then<(ResumeFile, u64)>) -> Result<(), ResumeError> {
        let me = self.clone();
        let call = Call::new(Box::new(move |written: Result<u64, ResumeError>| {
            then(written.map(|end| (me, end)))
        }));
        self.write_call(offset, bytes, &call)
    }

    /// Reads `len` bytes at `offset`. A file that ends first is an error naming where.
    pub fn read(&self, offset: u64, len: usize, then: Then<Vec<u8>>) -> Result<(), ResumeError> {
        self.clone().read_call(offset, len, &Call::new(then))
    }

    fn read_call(self, offset: u64, len: usize, call: &Call<Vec<u8>>) -> Result<(), ResumeError> {
        if len == 0 {
            return self.resolve(Ok(Vec::new()), call);
        }
        offset.checked_add(len as u64).ok_or(ResumeError::Offset)?;
        let (io, file) = (Arc::clone(&self.inner.io), raw_file(&self.inner.file));
        call.submit(self, move |watch| {
            let read = move |done: IoDone| {
                let (call, held) = watch.take();
                drop(held);
                call.finish(match done.result {
                    Ok(moved) if moved == len => Ok(done.buf.bytes),
                    Ok(moved) => Err(ResumeError::ShortRead {
                        at: offset + moved as u64,
                    }),
                    Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
                        Err(ResumeError::ShortRead { at: offset })
                    }
                    Err(error) => Err(error.into()),
                })
            };
            let buffer = IoBuf {
                bytes: vec![0; len],
                filled: 0,
            };
            io.read(file, offset, buffer, Box::new(read))
        })
    }

    /// Makes everything written so far durable.
    pub fn sync(&self, then: Then<()>) -> Result<(), ResumeError> {
        self.clone().sync_call(&Call::new(then))
    }

    fn sync_call(self, call: &Call<()>) -> Result<(), ResumeError> {
        let (io, file) = (Arc::clone(&self.inner.io), raw_file(&self.inner.file));
        call.submit(self, move |watch| {
            let synced = move |result: io::Result<()>| {
                let (call, held) = watch.take();
                drop(held);
                call.finish(result.map_err(ResumeError::Io))
            };
            io.sync_data(file, Box::new(synced))
        })
    }

    /// Cuts the file back to `len` bytes.
    pub fn truncate(&self, len: u64, then: Then<()>) -> Result<(), ResumeError> {
        let (io, file) = (Arc::clone(&self.inner.io), raw_file(&self.inner.file));
        let call = Call::new(then);
        call.submit(self.clone(), move |watch| {
            let cut = move |result: io::Result<()>| {
                let (call, held) = watch.take();
                drop(held);
                call.finish(result.map_err(ResumeError::Io))
            };
            io.truncate(file, len, Box::new(cut))
        })
    }

    /// Closes the file and removes it: the end of a run that finished. It is an error ([`ResumeError::Busy`]) while
    /// another handle is open or a call on the file is in flight (a `sync` or `truncate` still running holds a handle
    /// until its continuation is about to run), because the file would not be closed; the handle this call took is
    /// spent either way. A continuation may call it on the handle its call was started from. A file that is already
    /// gone is removed as far as it can be.
    ///
    /// The file is closed first, so on Windows (where `AsyncIo` opens files shared for delete, and a removed file
    /// stays until its last handle closes) the removal is not left pending.
    pub fn remove(self, then: Then<()>) -> Result<(), ResumeError> {
        let Inner { file, io, path } = Arc::into_inner(self.inner).ok_or(ResumeError::Busy)?;
        drop(file);
        let call = Call::new(then);
        call.submit((), move |watch| {
            let removed = move |result: io::Result<()>| {
                let (call, ()) = watch.take();
                call.finish(match result {
                    Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
                    other => other.map_err(ResumeError::Io),
                })
            };
            io.unlink(&path, Box::new(removed))
        })
    }

    /// Ends a run whose file is the output: cuts the file back to `len` bytes, makes it durable, closes it and renames
    /// it to `to`, replacing a file of that name, durably. The same conditions as [`ResumeFile::remove`] apply: it is
    /// an error ([`ResumeError::Busy`]) while another handle is open or a call on the file is in flight, and the
    /// handle this call took is spent either way. The file is closed before it is renamed, and no handle of the call
    /// is left when `then` runs.
    pub fn seal(self, len: u64, to: &Path, then: Then<()>) -> Result<(), ResumeError> {
        let Inner { file, io, path } = Arc::into_inner(self.inner).ok_or(ResumeError::Busy)?;
        let seal = Seal {
            file,
            io,
            path,
            to: to.to_owned(),
            len,
        };
        seal.cut(&Call::new(then))
    }

    /// Ends `call` with `value` as the continuation of a length query of the file: a call with nothing to wait for.
    fn resolve<T: Send + 'static>(self, value: Result<T, ResumeError>, call: &Call<T>) -> Result<(), ResumeError> {
        let (io, file) = (Arc::clone(&self.inner.io), raw_file(&self.inner.file));
        call.submit(self, move |watch| {
            let turned = move |_: io::Result<u64>| {
                let (call, held) = watch.take();
                drop(held);
                call.finish(value)
            };
            io.file_len(file, Box::new(turned))
        })
    }
}

/// Ends a call whose continuation waits in `cell`: runs it with `result` unless a step already has.
fn end_parked(cell: &Handoff<Then<()>>, result: Result<(), ResumeError>) -> FrameBox {
    match cell.take() {
        Some(then) => then(result),
        None => idle(),
    }
}

/// The steps of [`ResumeFile::seal`], each started by the continuation of the one before it.
struct Seal {
    file: OwnedFile,
    io: Arc<AsyncIo>,
    path: PathBuf,
    to: PathBuf,
    len: u64,
}

impl Seal {
    /// Ends the call, from a continuation, with the error of the next step if that one could not start.
    fn continued(started: Result<(), ResumeError>, call: &Call<()>) -> FrameBox {
        match started {
            Ok(()) => idle(),
            Err(error) => call.finish(Err(error)),
        }
    }

    fn cut(self, call: &Call<()>) -> Result<(), ResumeError> {
        let (io, file, len) = (Arc::clone(&self.io), raw_file(&self.file), self.len);
        call.submit((), move |watch| {
            let cut = move |result: io::Result<()>| {
                let (call, ()) = watch.take();
                match result {
                    Ok(()) => {
                        let started = self.sync(&call);
                        Seal::continued(started, &call)
                    }
                    Err(error) => call.finish(Err(error.into())),
                }
            };
            io.truncate(file, len, Box::new(cut))
        })
    }

    fn sync(self, call: &Call<()>) -> Result<(), ResumeError> {
        let (io, file) = (Arc::clone(&self.io), raw_file(&self.file));
        call.submit((), move |watch| {
            let synced = move |result: io::Result<()>| {
                let (call, ()) = watch.take();
                match result {
                    Ok(()) => {
                        let started = self.rename(&call);
                        Seal::continued(started, &call)
                    }
                    Err(error) => call.finish(Err(error.into())),
                }
            };
            io.sync_data(file, Box::new(synced))
        })
    }

    /// The last step: the file is closed, so the name can change.
    fn rename(self, call: &Call<()>) -> Result<(), ResumeError> {
        let Seal { file, io, path, to, .. } = self;
        drop(file);
        call.submit((), move |watch| {
            let renamed = move |result: io::Result<()>| {
                let (call, ()) = watch.take();
                call.finish(result.map_err(ResumeError::Io))
            };
            io.rename_durable(&path, &to, Box::new(renamed))
        })
    }
}
