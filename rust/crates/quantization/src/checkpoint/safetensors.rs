//! The tensors of a Hugging Face checkpoint directory: `model.safetensors.index.json` and its shards, or a single
//! `model.safetensors`. Tensors are read with positioned reads, never memory-mapped: the checkpoints live on a shared
//! exFAT drive, where page faults on large mappings hung the kernel.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::io::{Error as IoError, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use euhedral_core::frames::FrameBox;
use euhedral_io::{AsyncIo, Continuation, IoDoneOwned, IoMemory, OwnedFile, Refused};
use serde_json::Value;

use euhedral_inference_runtime::{Handoff, raw_file};

use super::io::{self, Closing, Done, Next, file_length, open_read, read_exact, read_file};
use super::writer::Source;
use super::{CheckpointError, report};
use crate::step::{Kind, follow, idle};

/// The largest header a shard may declare.
pub const MAX_HEADER_BYTES: u64 = 1 << 30;

const INDEX: &str = "model.safetensors.index.json";
const SINGLE: &str = "model.safetensors";
const METADATA: &str = "__metadata__";

/// One tensor: its data type (`BF16`, `F32`, ...), shape, and byte range in its shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    shard: usize,
    /// Where the tensor's bytes start in its shard.
    pub offset: u64,
    pub bytes: u64,
}

impl Tensor {
    /// The number of elements: the product of the shape (1 for a scalar), or `None` when it does not fit in 64 bits.
    pub fn elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1u64, |count, dimension| count.checked_mul(*dimension))
    }
}

#[derive(Debug)]
struct Shard {
    name: String,
    file: Arc<OwnedFile>,
}

/// An open checkpoint: its tensors' metadata and its shard files.
#[derive(Debug)]
pub struct Safetensors {
    io: Arc<AsyncIo>,
    tensors: HashMap<String, Tensor>,
    shards: Vec<Shard>,
}

/// Part of a tensor to read: `memory.len()` bytes starting `skip` bytes into it.
#[derive(Debug)]
pub struct ReadRange<B> {
    pub tensor: String,
    pub skip: u64,
    pub memory: B,
}

/// The shard file names of an index, sorted and without repeats.
pub fn shard_names(index: &[u8]) -> Result<Vec<String>, CheckpointError> {
    let root: Value = serde_json::from_slice(index)
        .map_err(|error| CheckpointError::Format(format!("{INDEX} is not JSON: {error}")))?;
    let map = root
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| CheckpointError::Format(format!("{INDEX} has no weight_map")))?;
    let mut names = BTreeSet::new();
    for shard in map.values() {
        let name = shard
            .as_str()
            .ok_or_else(|| CheckpointError::Format(format!("{INDEX}: a weight_map value is not a file name")))?;
        names.insert(name.to_owned());
    }
    Ok(names.into_iter().collect())
}

/// The length of a shard's JSON header, from the 8 bytes that start the file.
pub fn header_length(shard: &str, prefix: &[u8]) -> Result<u64, CheckpointError> {
    let bytes: [u8; 8] = prefix
        .try_into()
        .map_err(|_| CheckpointError::Format(format!("{shard}: the file ends inside its header size")))?;
    let length = u64::from_le_bytes(bytes);
    if length == 0 || length > MAX_HEADER_BYTES {
        return Err(CheckpointError::Format(format!(
            "{shard}: bad header size {}",
            length as i64
        )));
    }
    Ok(length)
}

/// The tensors a shard's JSON header describes; `shard` is the index of the shard, `name` its file name and `file_len`
/// its size: a tensor that ends beyond it is refused.
pub fn parse_header(name: &str, shard: usize, header: &[u8], file_len: u64) -> Result<Vec<Tensor>, CheckpointError> {
    let bad = |what: String| CheckpointError::Format(format!("{name}: {what}"));
    let root: Value =
        serde_json::from_slice(header).map_err(|error| bad(format!("the header is not JSON: {error}")))?;
    let entries = root
        .as_object()
        .ok_or_else(|| bad("the header is not an object".to_owned()))?;
    let data = 8 + header.len() as u64;
    let mut tensors = Vec::with_capacity(entries.len());
    for (tensor, node) in entries {
        if tensor == METADATA {
            continue;
        }
        let dtype = node
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| bad(format!("{tensor} has no dtype")))?;
        let shape = node
            .get("shape")
            .and_then(Value::as_array)
            .and_then(|dimensions| dimensions.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>())
            .ok_or_else(|| bad(format!("{tensor} has no shape of non-negative sizes")))?;
        let (begin, end) = match node.get("data_offsets").and_then(Value::as_array).map(Vec::as_slice) {
            Some([begin, end]) => (begin.as_u64(), end.as_u64()),
            _ => (None, None),
        };
        let (Some(begin), Some(end)) = (begin, end) else {
            return Err(bad(format!("{tensor} has no data_offsets")));
        };
        if end < begin {
            return Err(bad(format!("{tensor} ends at {end}, before its start {begin}")));
        }
        let (Some(start), Some(stop)) = (data.checked_add(begin), data.checked_add(end)) else {
            return Err(bad(format!("{tensor} has offsets that overflow")));
        };
        if stop > file_len {
            return Err(bad(format!(
                "{tensor} ends at {stop}, past the end of the file at {file_len}"
            )));
        }
        tensors.push(Tensor {
            name: tensor.clone(),
            dtype: dtype.to_owned(),
            shape,
            shard,
            offset: start,
            bytes: end - begin,
        });
    }
    Ok(tensors)
}

impl Safetensors {
    /// Opens the checkpoint in `directory`: its index and the header of each shard are read, and `then` gets the
    /// checkpoint. `Err` started nothing.
    pub fn open(io: &Arc<AsyncIo>, directory: &Path, then: Done<Safetensors>) -> Result<(), CheckpointError> {
        let index = directory.join(INDEX);
        let directory = directory.to_path_buf();
        let next_io = Arc::clone(io);
        read_file(
            io,
            &index,
            Arc::new(move |bytes| {
                let names = match bytes {
                    Ok(bytes) => shard_names(&bytes),
                    Err(CheckpointError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                        Ok(vec![SINGLE.to_owned()])
                    }
                    Err(error) => Err(error),
                };
                match names {
                    Ok(names) => Opening {
                        io: Arc::clone(&next_io),
                        directory: directory.clone(),
                        queue: names.into(),
                        shards: Vec::new(),
                        tensors: HashMap::new(),
                        then: Arc::clone(&then),
                    }
                    .advance(),
                    Err(error) => then(Err(error)),
                }
            }),
        )
    }

    /// Opens the safetensors files `names` of `directory` as one checkpoint, with no index: each file's header is
    /// read, and `then` gets the checkpoint. A tensor that two files hold belongs to the later one. `Err` started
    /// nothing.
    pub fn open_files(
        io: &Arc<AsyncIo>,
        directory: &Path,
        names: Vec<String>,
        then: Done<Safetensors>,
    ) -> Result<(), CheckpointError> {
        if names.is_empty() {
            return Err(CheckpointError::Invalid("no files to open".to_owned()));
        }
        Opening {
            io: Arc::clone(io),
            directory: directory.to_path_buf(),
            queue: names.into(),
            shards: Vec::new(),
            tensors: HashMap::new(),
            then,
        }
        .advance();
        Ok(())
    }

    /// The `AsyncIo` that opened the shards, which every read goes through.
    pub fn io(&self) -> &Arc<AsyncIo> {
        &self.io
    }

    /// The tensor called `name`.
    pub fn tensor(&self, name: &str) -> Result<&Tensor, CheckpointError> {
        self.tensors
            .get(name)
            .ok_or_else(|| CheckpointError::MissingTensor(name.to_owned()))
    }

    /// The names of all tensors, in no particular order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The file name of the shard that holds `tensor`.
    pub fn shard_of(&self, tensor: &Tensor) -> &str {
        &self.shards[tensor.shard].name
    }

    /// Reads `memory.len()` bytes of tensor `name` starting `skip` bytes into it, into `memory`.
    pub fn read<B: IoMemory>(
        self: &Arc<Self>,
        name: &str,
        skip: u64,
        memory: B,
        then: Done<B>,
    ) -> Result<(), CheckpointError> {
        let ranges = vec![ReadRange {
            tensor: name.to_owned(),
            skip,
            memory,
        }];
        self.read_ranges(
            ranges,
            Arc::new(move |result| then(result.map(|mut all| all.remove(0)))),
        )
    }

    /// A source of tensor `name` for a [`SafetensorsWriter`](super::writer::SafetensorsWriter): each chunk it is asked
    /// for is read from the checkpoint into the chunk's buffer, so the tensor is never resident whole.
    pub fn source(self: &Arc<Self>, name: &str) -> Result<Source, CheckpointError> {
        self.tensor(name)?;
        let store = Arc::clone(self);
        let name = name.to_owned();
        Ok(Arc::new(move |offset, buffer, done| {
            store.read(&name, offset, buffer, done)
        }))
    }

    /// Reads all of tensor `name` into `memory`, which must be exactly its size.
    pub fn read_tensor<B: IoMemory>(
        self: &Arc<Self>,
        name: &str,
        memory: B,
        then: Done<B>,
    ) -> Result<(), CheckpointError> {
        let tensor = self.tensor(name)?;
        if memory.len() as u64 != tensor.bytes {
            return Err(CheckpointError::Invalid(format!(
                "{name} holds {} bytes, not {}",
                tensor.bytes,
                memory.len()
            )));
        }
        self.read(name, 0, memory, then)
    }

    /// Reads several ranges at once; `then` gets their memories in the order of `ranges`. Every range is checked first.
    /// `Err` started nothing. A failure after the first read began reaches `then`, once every read has ended.
    pub fn read_ranges<B: IoMemory>(
        self: &Arc<Self>,
        ranges: Vec<ReadRange<B>>,
        then: Done<Vec<B>>,
    ) -> Result<(), CheckpointError> {
        if ranges.is_empty() {
            return Err(CheckpointError::Invalid("a read of no ranges".to_owned()));
        }
        let mut places = Vec::with_capacity(ranges.len());
        for range in &ranges {
            let tensor = self.tensor(&range.tensor)?;
            let len = range.memory.len() as u64;
            if len == 0 || range.skip.checked_add(len).is_none_or(|end| end > tensor.bytes) {
                return Err(CheckpointError::Invalid(format!(
                    "{}: range {}+{} outside {} bytes",
                    range.tensor, range.skip, len, tensor.bytes
                )));
            }
            let offset = tensor.offset.checked_add(range.skip).ok_or_else(|| {
                CheckpointError::Invalid(format!("{}: the offset {} overflows", range.tensor, range.skip))
            })?;
            places.push((tensor.shard, offset));
        }
        submit_ranges(ranges, places, then, self, |(shard, offset), memory, then| {
            self.io
                .read_into(raw_file(&self.shards[shard].file), offset, memory, then)
        })
    }
}

type ReadReply<B> = Continuation<IoDoneOwned<B>>;
type ReadOffer<B> = Result<(), Refused<ReadReply<B>, B>>;

fn submit_ranges<B: IoMemory, K: Send + Sync + 'static>(
    ranges: Vec<ReadRange<B>>,
    places: Vec<(usize, u64)>,
    then: Done<Vec<B>>,
    keep_open: &Arc<K>,
    mut offer: impl FnMut((usize, u64), B, ReadReply<B>) -> ReadOffer<B>,
) -> Result<(), CheckpointError> {
    let count = ranges.len();
    let lengths = ranges.iter().map(|range| range.memory.len()).collect();
    let names = ranges.iter().map(|range| range.tensor.clone()).collect();
    let mut reads = ranges.into_iter().zip(places);
    let Some((last, place)) = reads.next_back() else {
        return Err(CheckpointError::Invalid("a read of no ranges".to_owned()));
    };
    let gather = Arc::new(Gather {
        slots: (0..count).map(|_| Slot(OnceLock::new())).collect(),
        lengths,
        names,
        then: Closing::new(then),
    });
    for (index, (range, place)) in reads.enumerate() {
        let token = Arc::clone(&gather);
        let keep_open = Arc::clone(keep_open);
        if let Err(refused) = offer(
            place,
            range.memory,
            Box::new(move |done| {
                let _open = keep_open;
                finish_range(token, index, done)
            }),
        ) {
            return refuse_ranges(gather, index, refused.into_error());
        }
    }

    // An accepted last offer owns the submitter's reference before its callback can run.
    // The submitter can finish the gather only on refusal.
    let waiting = Handoff::new();
    waiting.send(gather);
    let last_read = Arc::clone(&waiting);
    let keep_open = Arc::clone(keep_open);
    let last_index = count - 1;
    if let Err(refused) = offer(
        place,
        last.memory,
        Box::new(move |done| {
            let _open = keep_open;
            match last_read.take() {
                Some(token) => finish_range(token, last_index, done),
                None => idle(),
            }
        }),
    ) {
        let error = refused.into_error();
        if let Some(gather) = waiting.take() {
            return refuse_ranges(gather, last_index, error);
        }
    }
    Ok(())
}

fn finish_range<B: IoMemory>(token: Arc<Gather<B>>, index: usize, done: IoDoneOwned<B>) -> FrameBox {
    match complete(token, index, Outcome::Done(done)) {
        Some(finished) => follow(
            Kind::Resolve,
            move || Some(finished.collect()),
            |(then, result)| then.end(result),
        ),
        None => idle(),
    }
}

fn refuse_ranges<B>(gather: Arc<Gather<B>>, index: usize, error: IoError) -> Result<(), CheckpointError> {
    if index == 0 {
        let refusal = io::submit_error(&gather.names[index], error);
        if let Some(gather) = Arc::into_inner(gather) {
            drop(gather.then.release());
        }
        return Err(refusal);
    }

    for rest in index..gather.slots.len() {
        let reason = CheckpointError::io(&gather.names[rest], IoError::new(error.kind(), error.to_string()));
        let _ = gather.slots[rest].0.set(Outcome::Failed(reason));
    }
    if let Some(finished) = Arc::into_inner(gather) {
        finished.deliver();
    }
    Ok(())
}

/// How one range ended.
enum Outcome<B> {
    Done(IoDoneOwned<B>),
    Failed(CheckpointError),
}

/// A cell written once, by the read that owns the index, and emptied by whoever holds the last reference.
struct Slot<T>(OnceLock<T>);

// SAFETY: a slot is only ever set (through `OnceLock`'s own synchronisation) and later taken by value once the last
// reference to the gather is the only one left (`Arc::into_inner`); no reference to its content is ever shared, so
// `T: Send` is all it takes to move the content between threads.
unsafe impl<T: Send> Sync for Slot<T> {}

/// The reads of one `read_ranges`: their outcomes, and where the result goes. Each read holds one `Arc` of it; the
/// one that drops the last delivers.
struct Gather<B> {
    slots: Vec<Slot<Outcome<B>>>,
    lengths: Vec<usize>,
    names: Vec<String>,
    then: Closing<Vec<B>>,
}

/// Records one outcome and gives up the reference; the gather comes back to whoever held the last.
fn complete<B>(token: Arc<Gather<B>>, index: usize, outcome: Outcome<B>) -> Option<Gather<B>> {
    let _ = token.slots[index].0.set(outcome);
    Arc::into_inner(token)
}

type GatherResult<B> = (Closing<Vec<B>>, Result<Vec<B>, CheckpointError>);

impl<B> Gather<B> {
    fn deliver(self) {
        let (then, result) = self.collect();
        then.end(result);
    }

    fn collect(self) -> GatherResult<B> {
        let Gather {
            slots,
            lengths,
            names,
            then,
        } = self;
        let mut memories = Vec::with_capacity(slots.len());
        let mut failure = None;
        for (index, slot) in slots.into_iter().enumerate() {
            let result = match slot.0.into_inner() {
                Some(Outcome::Done(done)) => io::finish(done, lengths[index], &names[index]),
                Some(Outcome::Failed(error)) => Err(error),
                None => Err(CheckpointError::Invalid(format!(
                    "{}: the read never ended",
                    names[index]
                ))),
            };
            match result {
                Ok(memory) => memories.push(memory),
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        let result = match failure {
            Some(error) => Err(error),
            None => Ok(memories),
        };
        (then, result)
    }
}

/// The chain that reads each shard's header, one after the other.
struct Opening {
    io: Arc<AsyncIo>,
    directory: PathBuf,
    queue: VecDeque<String>,
    shards: Vec<Shard>,
    tensors: HashMap<String, Tensor>,
    then: Done<Safetensors>,
}

impl Opening {
    /// Opens the next shard, or hands over the checkpoint when none is left.
    fn advance(mut self) {
        let Some(name) = self.queue.pop_front() else {
            let store = Safetensors {
                io: Arc::clone(&self.io),
                tensors: self.tensors,
                shards: self.shards,
            };
            (self.then)(Ok(store));
            return;
        };
        let path = self.directory.join(&name);
        let io = Arc::clone(&self.io);
        let failed = Arc::clone(&self.then);
        let next = Next::<OwnedFile>::new(move |opened| match opened {
            Ok(file) => self.sized_file(name, Arc::new(file)),
            Err(error) => (self.then)(Err(error)),
        });
        if let Err(error) = open_read(&io, &path, next) {
            report(&failed, error);
        }
    }

    /// Takes the file's length, which every offset in the header is checked against.
    fn sized_file(self, name: String, file: Arc<OwnedFile>) {
        let io = Arc::clone(&self.io);
        let failed = Arc::clone(&self.then);
        let again = Arc::clone(&file);
        let context = name.clone();
        let next = Next::<u64>::new(move |length| match length {
            Ok(length) => self.opened(name, file, length),
            Err(error) => (self.then)(Err(error)),
        });
        if let Err(error) = file_length(&io, again, context, next) {
            report(&failed, error);
        }
    }

    /// Reads the 8 bytes that give the header's length.
    fn opened(self, name: String, file: Arc<OwnedFile>, file_len: u64) {
        let io = Arc::clone(&self.io);
        let failed = Arc::clone(&self.then);
        let again = Arc::clone(&file);
        let next = Next::<Vec<u8>>::new(move |prefix| match prefix {
            Ok(prefix) => self.sized(name, file, file_len, &prefix),
            Err(error) => (self.then)(Err(error)),
        });
        if let Err(error) = read_exact(&io, again, 0, 8, "a shard's header size".to_owned(), next) {
            report(&failed, error);
        }
    }

    /// Reads the header.
    fn sized(self, name: String, file: Arc<OwnedFile>, file_len: u64, prefix: &[u8]) {
        let length = match header_length(&name, prefix).and_then(|length| {
            usize::try_from(length).map_err(|_| CheckpointError::Format(format!("{name}: header too large")))
        }) {
            Ok(length) => length,
            Err(error) => {
                (self.then)(Err(error));
                return;
            }
        };
        if length as u64 > file_len.saturating_sub(8) {
            (self.then)(Err(CheckpointError::Format(format!(
                "{name}: the header of {length} bytes does not fit the {file_len} bytes of the file"
            ))));
            return;
        }
        let io = Arc::clone(&self.io);
        let failed = Arc::clone(&self.then);
        let again = Arc::clone(&file);
        let context = format!("the header of {name}");
        let next = Next::<Vec<u8>>::new(move |header| match header {
            Ok(header) => self.parsed(name, file, file_len, &header),
            Err(error) => (self.then)(Err(error)),
        });
        if let Err(error) = read_exact(&io, again, 8, length, context, next) {
            report(&failed, error);
        }
    }

    /// Takes the shard's tensors and goes on to the next shard.
    fn parsed(mut self, name: String, file: Arc<OwnedFile>, file_len: u64, header: &[u8]) {
        match parse_header(&name, self.shards.len(), header, file_len) {
            Ok(tensors) => {
                for tensor in tensors {
                    self.tensors.insert(tensor.name.clone(), tensor);
                }
                self.shards.push(Shard { name, file });
                self.advance();
            }
            Err(error) => (self.then)(Err(error)),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/checkpoint/safetensors.rs"]
mod tests;
