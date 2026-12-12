//! Reading a reference logits file through `AsyncIo`: the header and tokens, and the file the records are read from.

use std::io;
use std::path::Path;
use std::sync::Arc;

use euhedral_inference_runtime::{Handoff, OnceFrame, raw_file};
use euhedral_io::{AsyncIo, IoDoneOwned, OpenSpec, OwnedFile};

use super::format::{HEADER_BYTES, KldError, Reference};

/// The seed of the routing hash of the frames that read a reference.
const READING: u64 = 0x6b6c_6452;

impl Reference {
    /// Starts reading the reference at `path`: its header and tokens, and the check of the file's length against the
    /// records it must hold. The records are not read, and the file is closed again; [`open_records`] opens the file
    /// the records are read from, through the `AsyncIo` that reads them. The hand-off is set with the reference or with
    /// why not. Nothing waits here: the caller waits on the hand-off, from outside the lattice.
    pub fn read(io: &Arc<AsyncIo>, path: &Path) -> ReadHandoff {
        let handoff = Handoff::new();
        let sink = Sink {
            handoff: Arc::clone(&handoff),
            path: path.display().to_string().into(),
        };
        let (next, failed) = (Arc::clone(io), sink.clone());
        let then = Box::new(move |opened: io::Result<OwnedFile>| {
            let delivery = Delivery::new(sink);
            OnceFrame::unordered(READING, move |ran| match opened {
                _ if !ran => drop(delivery),
                Ok(file) => read_header(&next, file, delivery),
                Err(error) => delivery.fail("cannot open", &error),
            })
            .into_box()
        });
        if let Err(error) = io.open_path(path, OpenSpec::default(), then) {
            failed.fail("cannot start opening", error.error());
        }
        handoff
    }
}

/// The hand-off of [`Reference::read`].
pub type ReadHandoff = Arc<Handoff<Result<Reference, KldError>>>;

/// The hand-off of [`open_records`].
pub type RecordsHandoff = Arc<Handoff<Result<OwnedFile, KldError>>>;

/// Starts opening the file `path` for reading, through `io`. A file belongs to the `AsyncIo` that opened it (on Windows
/// to its completion port), so the records are read through the `AsyncIo` this one is given.
pub fn open_records(io: &Arc<AsyncIo>, path: &Path) -> RecordsHandoff {
    let handoff = Handoff::new();
    let (sink, name) = (Arc::clone(&handoff), path.display().to_string());
    let failed = (Arc::clone(&handoff), name.clone());
    let then = Box::new(move |opened: io::Result<OwnedFile>| {
        let delivered = Arc::clone(&sink);
        OnceFrame::unordered(READING, move |ran| {
            let result = match opened {
                _ if !ran => Err(KldError::Io(format!("{name}: the open was lost"))),
                opened => opened.map_err(|error| KldError::Io(format!("{name}: cannot open: {error}"))),
            };
            delivered.send(result);
        })
        .into_box()
    });
    if let Err(error) = io.open_path(path, OpenSpec::default(), then) {
        failed.0.send(Err(KldError::Io(format!(
            "{}: cannot start opening: {error}",
            failed.1
        ))));
    }
    handoff
}

/// Where the result of a [`Reference::read`] goes. Plain: nothing is sent until a continuation runs, so a submission
/// that fails reports its own cause.
#[derive(Clone)]
struct Sink {
    handoff: ReadHandoff,
    path: Arc<str>,
}

impl Sink {
    fn fail(&self, what: &str, error: &io::Error) {
        self.handoff
            .send(Err(KldError::Io(format!("{}: {what}: {error}", self.path))));
    }
}

/// The result of a read in a frame. A delivery dropped without a result reports that, so the caller never waits for a
/// frame that was lost.
struct Delivery {
    sink: Sink,
    sent: bool,
}

impl Delivery {
    fn new(sink: Sink) -> Delivery {
        Delivery { sink, sent: false }
    }

    /// The way back, for the next step: this delivery has done its part, and the next step makes its own.
    fn pass(mut self) -> Sink {
        self.sent = true;
        self.sink.clone()
    }

    fn send(mut self, result: Result<Reference, KldError>) {
        self.sent = true;
        self.sink.handoff.send(result);
    }

    fn fail(self, what: &str, error: &io::Error) {
        let message = format!("{}: {what}: {error}", self.sink.path);
        self.send(Err(KldError::Io(message)));
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        if !self.sent {
            self.sink
                .handoff
                .send(Err(KldError::Io(format!("{}: the read was lost", self.sink.path))));
        }
    }
}

/// Reads `wanted` bytes at `offset` of `file`; `next` gets them in a frame of its own. A file that ends first is
/// [`KldError::Truncated`] for `what`.
fn read_part(
    io: &Arc<AsyncIo>,
    file: OwnedFile,
    offset: u64,
    wanted: usize,
    what: &'static str,
    sink: Sink,
    next: impl FnOnce(OwnedFile, Vec<u8>, Delivery) + Send + 'static,
) {
    let before = offset as usize;
    let raw = raw_file(&file);
    let failed = sink.clone();
    let then = Box::new(move |done: IoDoneOwned<Vec<u8>>| {
        let delivery = Delivery::new(sink);
        OnceFrame::unordered(offset, move |ran| match (done.result, done.buf) {
            _ if !ran => drop(delivery),
            (Ok(read), Some(bytes)) if read == wanted => next(file, bytes, delivery),
            (Ok(read), _) => delivery.send(Err(KldError::Truncated {
                what,
                have: before + read,
                need: before + wanted,
            })),
            (Err(error), _) if error.kind() == io::ErrorKind::UnexpectedEof => {
                delivery.send(Err(KldError::Truncated {
                    what,
                    have: before,
                    need: before + wanted,
                }));
            }
            (Err(error), _) => delivery.fail(&format!("cannot read {what}"), &error),
        })
        .into_box()
    });
    // The file is held by the continuation, which lives until the read ends.
    if let Err(error) = io.read_into(raw, offset, vec![0u8; wanted], then) {
        failed.fail(&format!("cannot start reading {what}"), error.error());
    }
}

/// The first step: the header says how many tokens follow.
fn read_header(io: &Arc<AsyncIo>, file: OwnedFile, delivery: Delivery) {
    let next = Arc::clone(io);
    let sink = delivery.pass();
    read_part(
        io,
        file,
        0,
        HEADER_BYTES,
        "the header",
        sink,
        move |file, header, delivery| match Reference::parse_header(&header) {
            Ok((context, _, chunks)) => match Reference::checked_records_start(context, chunks) {
                Some(start) => read_length(&next, file, header, start, delivery),
                None => delivery.send(Err(KldError::Invalid(format!(
                    "the header names {chunks} chunks of {context} tokens, more than any file holds"
                )))),
            },
            Err(error) => delivery.send(Err(error)),
        },
    );
}

/// The second step: the file's length, so that a header that claims more than the file holds is refused before a
/// buffer for its tokens is allocated.
fn read_length(io: &Arc<AsyncIo>, file: OwnedFile, header: Vec<u8>, start: usize, delivery: Delivery) {
    let raw = raw_file(&file);
    let next = Arc::clone(io);
    let sink = delivery.pass();
    let failed = sink.clone();
    let then = Box::new(move |length: io::Result<u64>| {
        let delivery = Delivery::new(sink);
        OnceFrame::unordered(READING, move |ran| match length {
            _ if !ran => drop(delivery),
            Ok(length) if length >= start as u64 => read_tokens(&next, file, header, start, length, delivery),
            Ok(length) => delivery.send(Err(KldError::Truncated {
                what: "the chunks' tokens",
                have: usize::try_from(length).unwrap_or(usize::MAX),
                need: start,
            })),
            Err(error) => delivery.fail("cannot read the size", &error),
        })
        .into_box()
    });
    if let Err(error) = io.file_len(raw, then) {
        failed.fail("cannot start reading the size", error.error());
    }
}

/// The third step: the tokens, and then the check of the length against the records.
fn read_tokens(io: &Arc<AsyncIo>, file: OwnedFile, mut head: Vec<u8>, start: usize, length: u64, delivery: Delivery) {
    let sink = delivery.pass();
    read_part(
        io,
        file,
        HEADER_BYTES as u64,
        start - HEADER_BYTES,
        "the chunks' tokens",
        sink,
        move |_file, tokens, delivery| {
            head.extend_from_slice(&tokens);
            let reference = match Reference::parse(&head) {
                Ok(reference) => reference,
                Err(error) => return delivery.send(Err(error)),
            };
            let need = (reference.row_bytes() as u64)
                .checked_mul((reference.chunks() * reference.records()) as u64)
                .and_then(|records| records.checked_add(start as u64));
            match need {
                Some(need) if length >= need => delivery.send(Ok(reference)),
                _ => delivery.send(Err(KldError::Truncated {
                    what: "the records",
                    have: usize::try_from(length).unwrap_or(usize::MAX),
                    need: need.map_or(usize::MAX, |need| usize::try_from(need).unwrap_or(usize::MAX)),
                })),
            }
        },
    );
}
