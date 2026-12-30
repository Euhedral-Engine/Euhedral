//! The assembled artifact as a file: the header, the metadata and the table, each payload copied from its source in
//! chunks, then the tokenizer section at the end of the content. The file is written as `<name>.part`, made durable
//! and renamed once complete, so an interrupted run never leaves a truncated artifact under the final name.
//!
//! The file is sparse where the alignment leaves gaps (they read as zeros). No payload is held whole: each chunk is
//! read into a buffer, written, and the buffer is read into again.

use std::ffi::OsString;
use std::fs::File;
use std::io::{Error as IoError, ErrorKind};
use std::mem::take;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use euhedral_inference_edrl::WriteClaim;
use euhedral_inference_edrl::{
    ArtifactPlan, EdrlError, ObjectSpec, PAYLOAD_ALIGNMENT, TOKENIZER_ENTRIES, TokenizerTexts, encode_metadata,
    encode_tokenizer_section,
};
use euhedral_inference_runtime::{Handoff, HostRuntime, raw_file};
use euhedral_io::{AsyncIo, Create, IoBuf, IoDone, OpenSpec, OwnedFile};
use same_file::Handle;

use super::chunks::read_chunk;
use super::view::View;
use super::{AssembleError, Done};
use crate::checkpoint::CheckpointError;
use crate::checkpoint::io::{Closing, submit_error};
use crate::step::{Kind, follow, idle, step};

/// One payload to copy.
struct Job {
    name: String,
    file: Arc<OwnedFile>,
    from: u64,
    to: u64,
    bytes: u64,
}

/// Writes `view` as an artifact file at `out`, copying payloads in chunks of at most `copy_buffer_bytes`. `done` gets
/// the result once the file is complete under its final name, or has failed and left no `.part` file. The durability
/// and removal calls go through `io`; the comparison of the `.part` file with the sources runs as a frame of `host`.
/// If either closes before the data is made durable, or before a failed file can be removed, the error says that the
/// `.part` file was left. A source that is the `.part` file itself (under any name) is refused and left as it is.
/// `Err` started nothing.
pub fn write(
    io: &Arc<AsyncIo>,
    host: &Arc<HostRuntime>,
    view: &View,
    out: &Path,
    copy_buffer_bytes: usize,
    done: Done<()>,
) -> Result<(), AssembleError> {
    if copy_buffer_bytes == 0 {
        return Err(AssembleError::invalid("the copy buffer must be at least one byte"));
    }
    let claim = WriteClaim::take(out)?;
    write_claimed(io, host, view, out, copy_buffer_bytes, claim, done)
}

/// Writes using the destination claim held through preparation.
pub(crate) fn write_claimed(
    io: &Arc<AsyncIo>,
    host: &Arc<HostRuntime>,
    view: &View,
    out: &Path,
    copy_buffer_bytes: usize,
    claim: WriteClaim,
    done: Done<()>,
) -> Result<(), AssembleError> {
    claim.revalidate(out)?;
    let sources = source_handles(&view.sources)
        .map_err(|error| CheckpointError::io(format!("cannot compare {} with its sources", out.display()), error))?;
    match Handle::from_path(out) {
        Ok(named) if sources.contains(&named) => {
            return Err(AssembleError::invalid(format!(
                "{} is a source: the run would overwrite it",
                out.display()
            )));
        }
        Ok(_) => {}
        Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied) => {}
        Err(error) => return Err(CheckpointError::io(format!("cannot compare {}", out.display()), error).into()),
    }
    let named = |source: EdrlError| AssembleError::Artifact {
        path: out.display().to_string(),
        source,
    };
    let metadata = encode_metadata(&view.metadata).map_err(named)?;
    let specs: Vec<ObjectSpec> = view
        .pieces
        .iter()
        .map(|piece| ObjectSpec {
            name: piece.entry.name().to_owned(),
            shape: piece.entry.shape().to_vec(),
            dtype: piece.entry.dtype(),
            format: piece.entry.format(),
            layout: piece.entry.layout(),
            bytes: piece.entry.bytes(),
        })
        .collect();
    let plan = ArtifactPlan::new(metadata.len() as u64, &specs, PAYLOAD_ALIGNMENT).map_err(named)?;
    let table = plan.table().map_err(named)?;
    let mut head = Vec::with_capacity(plan.header().encode().len() + metadata.len() + table.len());
    head.extend_from_slice(&plan.header().encode());
    head.extend_from_slice(&metadata);
    head.extend_from_slice(&table);
    let tokenizer = view
        .tokenizer
        .as_ref()
        .ok_or_else(|| AssembleError::invalid("the base carries no tokenizer, which an artifact is written with"))?;
    let texts: Vec<&str> = TOKENIZER_ENTRIES
        .iter()
        .map(|name| {
            tokenizer
                .text(name)
                .ok_or_else(|| AssembleError::invalid(format!("the tokenizer section has no {name}")))
        })
        .collect::<Result<_, _>>()?;
    let tail = encode_tokenizer_section(&TokenizerTexts {
        tokenizer: texts[0],
        tokenizer_config: texts[1],
        chat_template: texts[2],
        special_tokens: texts[3],
    })
    .map_err(named)?;
    let jobs: Vec<Job> = view
        .pieces
        .iter()
        .zip(plan.entries())
        .map(|(piece, placed)| Job {
            name: piece.entry.name().to_owned(),
            file: Arc::clone(&piece.file),
            from: piece.entry.offset(),
            to: placed.offset(),
            bytes: piece.entry.bytes(),
        })
        .collect();
    let largest = jobs.iter().map(|job| job.bytes).max().unwrap_or(0);
    let buffer = usize::try_from(largest).map_or(copy_buffer_bytes, |largest| largest.min(copy_buffer_bytes));
    let mut part: OsString = out.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    // Opened without truncating: a source may be another name of this file, which the run must not cut. Read as well,
    // so that the identity of the file can be queried on every platform.
    let spec = OpenSpec {
        read: true,
        write: true,
        create: Create::IfMissing,
        ..OpenSpec::default()
    };
    let writing = Writing {
        io: Arc::clone(io),
        host: Arc::clone(host),
        claim,
        temporary: None,
        part: part.clone(),
        target: out.to_path_buf(),
        file: None,
        jobs,
        sources,
        job: 0,
        at: 0,
        chunk: copy_buffer_bytes,
        buffer: Vec::with_capacity(buffer),
        tail: Some((plan.content_end(), tail)),
        done: Closing::new(Arc::new(move |result| {
            done(result.unwrap_or_else(|error| Err(error.into())))
        })),
    };
    let pending = Handoff::new();
    pending.send(writing);
    let started = Arc::clone(&pending);
    let context = part.display().to_string();
    io.open_path(
        &part,
        spec,
        Box::new(move |opened| {
            follow(
                Kind::Resolve,
                move || Some((started.take()?, opened)),
                move |(writing, opened)| match opened {
                    Ok(file) => writing.start(file, head),
                    Err(error) => writing.end(Err(
                        CheckpointError::io(format!("cannot create {context}"), error).into()
                    )),
                },
            )
        }),
    )
    .map_err(|refused| {
        if let Some(writing) = pending.take() {
            drop(writing.done.release());
        }
        submit_error(&out.display().to_string(), refused.into_error()).into()
    })
}

/// The chain that writes the head, then each payload's chunks, then the tokenizer.
struct Writing {
    io: Arc<AsyncIo>,
    host: Arc<HostRuntime>,
    /// The exclusive lock on the output, until the chain has ended.
    claim: WriteClaim,
    temporary: Option<WriteClaim>,
    part: PathBuf,
    target: PathBuf,
    /// The `.part` file while it is open.
    file: Option<OwnedFile>,
    jobs: Vec<Job>,
    /// Every source file, until the comparison with the `.part` file takes them.
    sources: Vec<Handle>,
    job: usize,
    at: u64,
    chunk: usize,
    buffer: Vec<u8>,
    /// The tokenizer section and where it goes.
    tail: Option<(u64, Vec<u8>)>,
    done: Closing<Result<(), AssembleError>>,
}

impl Writing {
    /// A host frame compares the open temporary file with every source before claiming it for writing.
    fn start(mut self, file: OwnedFile, head: Vec<u8>) {
        let Ok(copy) = file.try_clone().map(File::from) else {
            let error = IoError::other("the handle cannot be duplicated");
            let context = format!(
                "cannot compare {} with the sources: the file was left",
                self.part.display()
            );
            return self.end(Err(CheckpointError::io(context, error).into()));
        };
        self.file = Some(file);
        let sources = take(&mut self.sources);
        let host = Arc::clone(&self.host);
        let cell = Handoff::new();
        cell.send(self);
        let waiting = Arc::clone(&cell);
        // A frame that is refused or discarded unrun is told so: the file is left, as when the I/O engine closes.
        let started = host.spawn_then(
            move |ran| {
                let writing = waiting.take()?;
                if !ran {
                    let context = format!(
                        "cannot compare {} with the sources: the host runtime is closed, the file was left",
                        writing.part.display()
                    );
                    writing.end(Err(CheckpointError::io(context, IoError::from(ErrorKind::Other)).into()));
                    return None;
                }
                let checked = check_temporary(&writing, &copy, &sources);
                Some((writing, checked))
            },
            move |(writing, found)| writing.checked(found, head),
        );
        // A refused frame is dropped here, and its closure is told: it ends the call.
        drop(started);
    }

    /// The sources are compared: refuse, or go on to empty the `.part` file.
    fn checked(mut self, found: Result<WriteClaim, AssembleError>, head: Vec<u8>) {
        match found {
            Ok(temporary) => self.temporary = Some(temporary),
            Err(error) => return self.end(Err(error)),
        }
        let Some(file) = self.file.take() else {
            return self.end(Err(AssembleError::invalid("the .part file is not open")));
        };
        let raw = raw_file(&file);
        self.file = Some(file);
        let io = Arc::clone(&self.io);
        let cell = Handoff::new();
        cell.send(self);
        let waiting = Arc::clone(&cell);
        // The file stays in the chain, open, until the continuation has run.
        let started = io.truncate(
            raw,
            0,
            Box::new(move |emptied| {
                follow(
                    Kind::Resolve,
                    move || Some((waiting.take()?, emptied)),
                    move |(writing, emptied)| match emptied {
                        Ok(()) => writing.begin(head),
                        Err(error) => {
                            let context = format!("cannot empty {}", writing.part.display());
                            writing.fail(CheckpointError::io(context, error).into());
                        }
                    },
                )
            }),
        );
        if let Err(refused) = started
            && let Some(writing) = cell.take()
        {
            let context = format!("cannot empty {}: the file was left", writing.part.display());
            writing.end(Err(CheckpointError::io(context, refused.into_error()).into()));
        }
    }

    /// Writes the head, then the data.
    fn begin(self, head: Vec<u8>) {
        let filled = head.len();
        self.put(head, filled, 0, false);
    }

    /// Hands the result over.
    fn end(self, result: Result<(), AssembleError>) {
        let Writing {
            done,
            claim,
            temporary,
            file,
            ..
        } = self;
        // Released before the result is handed over: the caller may write the same output again at once.
        drop((file, temporary, claim));
        done.end(Ok(result));
    }

    /// Ends the chain with `error`, once the `.part` file is removed (or cannot be: the I/O engine is closed).
    fn fail(mut self, error: AssembleError) {
        drop(self.file.take());
        #[cfg(unix)]
        if let Some(temporary) = &self.temporary
            && let Err(changed) = temporary.revalidate(&self.part)
        {
            return self.end(Err(changed.into()));
        }
        let Writing {
            io,
            part,
            done,
            claim,
            temporary,
            ..
        } = self;
        let pending = Handoff::new();
        pending.send((error, (claim, temporary), done));
        let reported = Arc::clone(&pending);
        let removed = io.unlink(
            &part,
            Box::new(move |removal| {
                if let Some((error, claim, done)) = reported.take() {
                    drop(claim);
                    done.end(Ok(Err(match removal {
                        Ok(()) => error,
                        Err(source) if source.kind() == ErrorKind::NotFound => error,
                        Err(source) => {
                            CheckpointError::io(format!("{error}; the .part file was not removed"), source).into()
                        }
                    })));
                }
                idle()
            }),
        );
        if removed.is_err()
            && let Some((error, claim, done)) = pending.take()
        {
            drop(claim);
            done.end(Ok(Err(CheckpointError::io(
                format!("{error}; the .part file was not removed"),
                IoError::other("the I/O engine is closed"),
            )
            .into())));
        }
    }

    /// Submits one write of `bytes[..filled]` at `offset`; the buffer comes back with it when `chunk` is set.
    fn put(self, bytes: Vec<u8>, filled: usize, offset: u64, chunk: bool) {
        let Some(raw) = self.file.as_ref().map(raw_file) else {
            return self.fail(AssembleError::invalid("the file is not open"));
        };
        let io = Arc::clone(&self.io);
        let cell = Handoff::new();
        cell.send(self);
        let started = Arc::clone(&cell);
        let submitted = io.write(
            raw,
            offset,
            IoBuf { bytes, filled },
            Box::new(move |written: IoDone| {
                follow(
                    Kind::Resolve,
                    move || {
                        let mut writing = cell.take()?;
                        if chunk {
                            writing.buffer = written.buf.bytes;
                        }
                        let result = match written.result {
                            Ok(moved) if moved == filled => Ok(()),
                            Ok(moved) => Err(CheckpointError::Format(format!(
                                "a write moved {moved} of {filled} bytes"
                            ))),
                            Err(error) => Err(CheckpointError::io("cannot write the artifact file", error)),
                        };
                        Some((writing, result))
                    },
                    |(writing, result)| match result {
                        Ok(()) => writing.next(),
                        Err(error) => writing.fail(error.into()),
                    },
                )
            }),
        );
        if let Err(refused) = submitted
            && let Some(writing) = started.take()
        {
            writing.fail(submit_error("the artifact file", refused.into_error()).into());
        }
    }

    /// Copies the next chunk, or writes the tokenizer, or finishes the file.
    fn next(mut self) {
        while self.job < self.jobs.len() && self.at >= self.jobs[self.job].bytes {
            self.job += 1;
            self.at = 0;
        }
        if self.job == self.jobs.len() {
            return match self.tail.take() {
                Some((offset, bytes)) => {
                    let filled = bytes.len();
                    self.put(bytes, filled, offset, false);
                }
                None => self.finish(),
            };
        }
        let job = &self.jobs[self.job];
        let n = usize::try_from(job.bytes - self.at).map_or(self.chunk, |left| left.min(self.chunk));
        let (file, from, to) = (Arc::clone(&job.file), job.from + self.at, job.to + self.at);
        let context = format!("{} (copying)", job.name);
        let (io, buffer) = (Arc::clone(&self.io), take(&mut self.buffer));
        let cell = Handoff::new();
        cell.send(self);
        let waiting = Arc::clone(&cell);
        let started = read_chunk(
            &io,
            file,
            from,
            n,
            buffer,
            context,
            Box::new(move |read| {
                let Some(mut writing) = waiting.take() else {
                    return;
                };
                match read {
                    Ok(bytes) => {
                        writing.at += n as u64;
                        writing.put(bytes, n, to, true);
                    }
                    Err(error) => writing.fail(error),
                }
            }),
        );
        if let Err(error) = started
            && let Some(writing) = cell.take()
        {
            writing.fail(error);
        }
    }

    /// Makes the data durable, closes the file and renames it to its final name.
    fn finish(mut self) {
        let Some(file) = self.file.take() else {
            return self.fail(AssembleError::invalid("the file is not open"));
        };
        let (io, raw) = (Arc::clone(&self.io), raw_file(&file));
        let cell = Handoff::new();
        cell.send(self);
        let waiting = Arc::clone(&cell);
        let started = io.sync_data(
            raw,
            Box::new(move |synced| {
                follow(
                    Kind::Resolve,
                    move || {
                        // A file that is open cannot be renamed on Windows.
                        drop(file);
                        Some((waiting.take()?, synced))
                    },
                    |(writing, synced)| match synced {
                        Ok(()) => writing.rename(),
                        Err(error) => {
                            let context = format!("cannot sync {}", writing.part.display());
                            writing.fail(CheckpointError::io(context, error).into());
                        }
                    },
                )
            }),
        );
        if let Err(refused) = started
            && let Some(writing) = cell.take()
        {
            let context = format!(
                "cannot sync {}: the .part file is complete and was left",
                writing.part.display()
            );
            writing.end(Err(CheckpointError::io(context, refused.into_error()).into()));
        }
    }

    /// Renames the finished `.part` file to its final name.
    fn rename(mut self) {
        let Some(temporary) = self.temporary.as_mut() else {
            return self.end(Err(AssembleError::invalid("the temporary output is unclaimed")));
        };
        if let Err(error) = temporary.prepare_replace(&self.part) {
            return self.end(Err(error.into()));
        }
        if let Err(error) = self.claim.prepare_replace(&self.target) {
            return self.fail(error.into());
        }
        let io = Arc::clone(&self.io);
        let (part, target) = (self.part.clone(), self.target.clone());
        let cell = Handoff::new();
        cell.send(self);
        let waiting = Arc::clone(&cell);
        let renamed = io.rename_durable(
            &part,
            &target,
            Box::new(move |result| {
                step(Kind::Resolve, move || {
                    let Some(writing) = waiting.take() else {
                        return;
                    };
                    match result {
                        Ok(()) => writing.end(Ok(())),
                        Err(error) => {
                            let context = format!("cannot rename {}", writing.part.display());
                            writing.fail(CheckpointError::io(context, error).into());
                        }
                    }
                })
            }),
        );
        if let Err(refused) = renamed
            && let Some(writing) = cell.take()
        {
            writing.fail(submit_error("the artifact file", refused.into_error()).into());
        }
    }
}

fn source_handles(sources: &[Arc<OwnedFile>]) -> Result<Vec<Handle>, IoError> {
    sources
        .iter()
        .map(|source| Handle::from_file(File::from(source.try_clone()?)))
        .collect()
}

fn check_temporary(writing: &Writing, file: &File, sources: &[Handle]) -> Result<WriteClaim, AssembleError> {
    let opened = file.try_clone().and_then(Handle::from_file).map_err(|error| {
        CheckpointError::io(
            format!(
                "cannot compare {} with the sources: the file was left",
                writing.part.display()
            ),
            error,
        )
    })?;
    if sources.contains(&opened) {
        return Err(AssembleError::invalid(format!(
            "{} is a source and the temporary name of the output: the run would overwrite its own source",
            writing.part.display()
        )));
    }
    Ok(writing.claim.claim_temporary(&writing.part, file)?)
}
