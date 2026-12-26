//! The calibration's files on the lattice: a file saved whole, and the hidden states in the resume file, a chunk at a
//! time. None of them touches the card.

use std::path::PathBuf;
use std::slice;
use std::sync::Arc;

use euhedral_core::frames::FrameBox;
use euhedral_inference_runtime::Handoff;
use euhedral_io::AsyncIo;

use super::CalibrateError;
use super::driver::{Once, Then, end, single};
use super::manifest::Manifest;
use super::plan::{resume_at, resume_header};
use crate::resume::{HEADER, Header, ResumeError, ResumeFile, Then as FileThen};
use crate::step::{Kind, follow, idle};

/// A range of memory the calls read the resume file into or write it from.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pointer: *mut u8,
    length: usize,
}

// SAFETY: the region is plain memory; the owner of `Region::new` promises that the calls touch it one after another.
unsafe impl Send for Region {}
// SAFETY: as for `Send`: nothing reads or writes the region while a call of this module does.
unsafe impl Sync for Region {}

impl Region {
    /// The `length` bytes at `pointer`.
    ///
    /// # Safety
    /// The bytes stay valid, and nothing else reads or writes them, while a call given the region is running.
    pub unsafe fn new(pointer: *mut u8, length: usize) -> Region {
        Region { pointer, length }
    }

    /// Bytes in the region.
    pub fn len(&self) -> usize {
        self.length
    }

    unsafe fn copy_from(self, at: usize, length: usize, bytes: &[u8]) {
        // SAFETY: the caller establishes that this range is within the region and is exclusively held.
        unsafe { slice::from_raw_parts_mut(self.pointer.add(at), length) }.copy_from_slice(bytes);
    }

    /// Whether the region holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }
}

/// What a save tells its caller; the frame it returns is what the file's call hands the I/O engine.
pub type Saved = Box<dyn FnOnce(Result<(), CalibrateError>) -> FrameBox + Send>;

fn finished(finish: &Handoff<Saved>, result: Result<(), CalibrateError>) -> FrameBox {
    match finish.take() {
        Some(finish) => finish(result),
        None => idle(),
    }
}

/// Writes `bytes` whole to `path`: to a temporary file next to it, made durable and renamed over `path`, so a stop
/// leaves the file of a finished save or none, and a temporary file left by a stop is never read as the file.
pub fn save(io: &Arc<AsyncIo>, path: PathBuf, bytes: Vec<u8>, then: Saved) {
    let finish = Arc::new(Handoff::<Saved>::empty());
    finish.send(then);
    let mut temporary = path.clone().into_os_string();
    temporary.push(".tmp");
    let open_finish = Arc::clone(&finish);
    let opened = ResumeFile::open(
        io,
        &PathBuf::from(temporary),
        Box::new(move |opened| match opened {
            Ok(file) => save_opened(file, path, bytes, &open_finish),
            Err(error) => finished(&open_finish, Err(CalibrateError::failed("open", error))),
        }),
    );
    if let Err(error) = opened {
        drop(finished(&finish, Err(CalibrateError::failed("open", error))));
    }
}

/// The rest of a save once its temporary file is open: writes `bytes`, then seals the file over `path`. The write takes
/// the handle and hands it to its continuation, so the seal's handle is the file's last whatever the order in which
/// the write finishes and this call returns.
pub fn save_opened(file: ResumeFile, path: PathBuf, bytes: Vec<u8>, finish: &Arc<Handoff<Saved>>) -> FrameBox {
    let len = bytes.len() as u64;
    let write_finish = Arc::clone(finish);
    let wrote = file.write_through(
        0,
        bytes,
        Box::new(move |wrote| {
            let sealing = match wrote {
                Ok((sealing, _end)) => sealing,
                Err(error) => return finished(&write_finish, Err(CalibrateError::failed("write", error))),
            };
            let seal_finish = Arc::clone(&write_finish);
            let renamed = sealing.seal(
                len,
                &path,
                Box::new(move |sealed| {
                    finished(
                        &seal_finish,
                        sealed.map_err(|error| CalibrateError::failed("seal", error)),
                    )
                }),
            );
            match renamed {
                Ok(()) => idle(),
                Err(error) => finished(&write_finish, Err(CalibrateError::failed("seal", error))),
            }
        }),
    );
    match wrote {
        Ok(()) => idle(),
        Err(error) => finished(finish, Err(CalibrateError::failed("write", error))),
    }
}

/// The resume operations used by calibration. Each accepted completion supplies a frame to dispatch.
pub trait StatesFile: Clone + Send + 'static {
    /// Reads the header.
    fn header(&self, then: FileThen<Header>) -> Result<(), ResumeError>;
    /// Replaces the header.
    fn set_header(&self, header: &Header, then: FileThen<()>) -> Result<(), ResumeError>;
    /// Writes `bytes` at `offset`; `then` gets the offset after them.
    fn write(&self, offset: u64, bytes: Vec<u8>, then: FileThen<u64>) -> Result<(), ResumeError>;
    /// Reads `len` bytes at `offset`.
    fn read(&self, offset: u64, len: usize, then: FileThen<Vec<u8>>) -> Result<(), ResumeError>;
}

impl StatesFile for ResumeFile {
    fn header(&self, then: FileThen<Header>) -> Result<(), ResumeError> {
        ResumeFile::header(self, then)
    }

    fn set_header(&self, header: &Header, then: FileThen<()>) -> Result<(), ResumeError> {
        ResumeFile::set_header(self, header, then)
    }

    fn write(&self, offset: u64, bytes: Vec<u8>, then: FileThen<u64>) -> Result<(), ResumeError> {
        ResumeFile::write(self, offset, bytes, then)
    }

    fn read(&self, offset: u64, len: usize, then: FileThen<Vec<u8>>) -> Result<(), ResumeError> {
        ResumeFile::read(self, offset, len, then)
    }
}

struct FileWork<T>(Option<Once<T>>);

impl<T> Drop for FileWork<T> {
    fn drop(&mut self) {
        if let Some(then) = self.0.take() {
            end(
                &then,
                Err(CalibrateError::failed("the resume file", ResumeError::Closed)),
            );
        }
    }
}

pub(super) fn from_file<T: Send + 'static, R: Send + 'static, P: Send + 'static>(
    result: Result<R, ResumeError>,
    then: Once<T>,
    context: &'static str,
    prepare: impl FnOnce(R) -> Result<P, CalibrateError> + Send + 'static,
    next: impl FnOnce(P, Once<T>) + Send + 'static,
) -> FrameBox {
    let value = match result {
        Ok(value) => value,
        Err(error) => {
            end(&then, Err(CalibrateError::failed(context, error)));
            return idle();
        }
    };
    let held = FileWork(Some(then));
    follow(
        Kind::Resolve,
        move || Some((held, prepare(value))),
        move |(mut held, result)| {
            if let Some(then) = held.0.take() {
                match result {
                    Ok(prepared) => next(prepared, then),
                    Err(error) => end(&then, Err(error)),
                }
            }
        },
    )
}

/// Where a run of `layers` layers starts, from the resume file and the directory's `manifest` ([`resume_at`]): at a
/// layer past 0 the file's states are read into `region` first; at 0 the region is left as it is, for the caller to
/// fill from the tokens.
pub fn resume<F: StatesFile>(
    file: &F,
    manifest: Manifest,
    layers: usize,
    region: Region,
    chunk: usize,
    then: Then<usize>,
) {
    let then = single(then);
    let failed = Arc::clone(&then);
    let reading = file.clone();
    let started = file.header(Box::new(move |header| {
        from_file(
            header,
            then,
            "the resume header",
            move |header| resume_at(&header, &manifest, layers),
            move |at, then| {
                if at == 0 {
                    end(&then, Ok(0));
                    return;
                }
                let ended = Arc::clone(&then);
                read_states(
                    &reading,
                    region,
                    chunk,
                    Box::new(move |read| end(&ended, read.map(|()| at))),
                );
            },
        )
    }));
    if let Err(error) = started {
        end(&failed, Err(CalibrateError::failed("the resume header", error)));
    }
}

/// Reads the states of the resume file into `region`, `chunk` bytes at a time.
pub fn read_states<F: StatesFile>(file: &F, region: Region, chunk: usize, then: Then<()>) {
    read_from(file.clone(), region, chunk.max(1), 0, single(then));
}

fn read_from<F: StatesFile>(file: F, region: Region, chunk: usize, at: usize, then: Once<()>) {
    if at >= region.length {
        end(&then, Ok(()));
        return;
    }
    let length = chunk.min(region.length - at);
    let failed = Arc::clone(&then);
    let next = file.clone();
    let started = file.read(
        HEADER + at as u64,
        length,
        Box::new(move |bytes| {
            from_file(
                bytes,
                then,
                "the resume states",
                move |bytes| {
                    if bytes.len() != length {
                        return Err(CalibrateError::Failed(format!(
                            "the resume states hold {} bytes at {at}, not {length}",
                            bytes.len()
                        )));
                    }
                    // SAFETY: the range is inside the region, which nothing else touches (the contract of `Region`).
                    unsafe { region.copy_from(at, length, &bytes) };
                    Ok(())
                },
                move |(), then| read_from(next, region, chunk, at + length, then),
            )
        }),
    );
    if let Err(error) = started {
        end(&failed, Err(CalibrateError::failed("the resume states", error)));
    }
}

/// Replaces the states of the resume file with `region`'s, as the point to resume after `done` layers from. The header
/// first names no layers and, only once every chunk is written, names `done`: a stop in between resumes from the start.
pub fn write_checkpoint<F: StatesFile>(file: &F, key: &str, region: Region, chunk: usize, done: usize, then: Then<()>) {
    let then = single(then);
    let failed = Arc::clone(&then);
    let next = file.clone();
    let key = key.to_owned();
    let started = file.set_header(
        &resume_header(&key, 0),
        Box::new(move |set| {
            from_file(set, then, "the resume header", Ok, move |(), then| {
                write_from(next, key, region, chunk.max(1), 0, done, then)
            })
        }),
    );
    if let Err(error) = started {
        end(&failed, Err(CalibrateError::failed("the resume header", error)));
    }
}

fn write_from<F: StatesFile>(
    file: F,
    key: String,
    region: Region,
    chunk: usize,
    at: usize,
    done: usize,
    then: Once<()>,
) {
    let failed = Arc::clone(&then);
    if at >= region.length {
        let started = file.set_header(
            &resume_header(&key, done),
            Box::new(move |set| {
                end(
                    &then,
                    set.map_err(|error| CalibrateError::failed("the resume header", error)),
                );
                idle()
            }),
        );
        if let Err(error) = started {
            end(&failed, Err(CalibrateError::failed("the resume header", error)));
        }
        return;
    }
    let length = chunk.min(region.length - at);
    // SAFETY: the range is inside the region, which nothing else touches (the contract of `Region`).
    let bytes = unsafe { slice::from_raw_parts(region.pointer.add(at), length) }.to_vec();
    let next = file.clone();
    let started = file.write(
        HEADER + at as u64,
        bytes,
        Box::new(move |wrote: Result<u64, ResumeError>| {
            from_file(wrote, then, "the resume states", Ok, move |_, then| {
                write_from(next, key, region, chunk, at + length, done, then)
            })
        }),
    );
    if let Err(error) = started {
        end(&failed, Err(CalibrateError::failed("the resume states", error)));
    }
}
