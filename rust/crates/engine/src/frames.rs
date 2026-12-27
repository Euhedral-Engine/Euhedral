//! Engine host frames carry work and its continuation. Routing is independent of their logical kind and chain.

use std::sync::atomic::{AtomicU64, Ordering};

use euhedral_core::frames::{FrameHeader, TypedFrame};
use euhedral_hashing::hasher_api;

use crate::tasks::EngineTask;

static NEXT_TASK_SEED: AtomicU64 = AtomicU64::new(0);

/// What a frame of this engine does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The steps of the startup that follow one another: open, index, plan, allocate, assemble, ready.
    Startup,
    /// The reads of the trellis segment companions.
    Segments,
    /// One chain of the weight upload: its read completions.
    UploadRead,
    /// One chain of the weight upload: its piece checks on the host.
    UploadCheck,
    /// One chain of the weight upload: its copies on the device.
    UploadCopy,
    /// One chain of the weight upload: its copy completions.
    UploadDone,
    /// The arrival of a teacher-forced step's logits row.
    Logits,
    /// The selection of a sampled request's token from its logits row, on the host.
    Sample,
    /// The running of the work a parked quantum waited for on the owner's lane.
    Reaped,
    /// The preparation of a constrained request's next mask, on the host, while the device computes the row it applies to.
    Prepare,
    /// The completions of the reads of the disk window, one chain per slot.
    DiskRead,
    /// The completions of the copies out of the disk window, one chain per slot.
    DiskCopy,
    /// The completions of the parts of one routed-expert record's read, one chain per part.
    ExpertRead,
    /// The completions of the reads of one gather's n-gram rows, one chain per row.
    NgramRead,
    /// The copy of a routed-expert record out of the host tier into a staging buffer.
    ExpertCopy,
    /// The delivery of a hidden-rows request's rows to its sink.
    Hidden,
    /// The submission of a routed expert's copy to the device on the copy lane.
    ExpertSubmit,
    /// The retirement of a routed expert's copy: its staging buffer is free and its load ends.
    ExpertRetire,
    /// The device repair after a two-row Flash verification rejects its proposal.
    FlashPrefixRepair,
}

/// The id hash of a frame of `kind` on chain `chain`: distinct per kind and chain, mixed so that the chains spread
/// over the lattice's partitions.
fn id_hash(kind: Kind, chain: usize) -> u64 {
    hasher_api::mix(((kind as u64) << 32) | chain as u64 | 1 << 63)
}

/// A frame of the engine's host work: a closure that runs once, after a marker of a lane when it has one.
pub(crate) type Task = TypedFrame<EngineTask>;

/// A task of `kind` on `chain` that runs `work` once, if it runs at all.
pub(crate) fn step(kind: Kind, chain: usize, work: impl FnOnce() + Send + 'static) -> Task {
    TypedFrame::new(unordered_header(id_hash(kind, chain)), EngineTask::new(once(work)))
}

/// A task with no logical chain.
pub(crate) fn unordered_step(work: impl FnOnce() + Send + 'static) -> Task {
    TypedFrame::new(unordered_header(0), EngineTask::new(once(work)))
}

/// `work` as the closure of a task: it runs only when the task does.
fn once(work: impl FnOnce() + Send + 'static) -> impl FnOnce(bool) + Send + 'static {
    move |ran| {
        if ran {
            work();
        }
    }
}

/// A task that publishes the result of its body from its finalizer. An unrun or panicked body has no result.
pub(crate) fn transition<T, R>(
    kind: Kind,
    chain: usize,
    state: T,
    body: impl FnOnce(&mut T) -> R + Send + 'static,
    settle: impl FnOnce(T, Option<R>) + Send + 'static,
) -> Task
where
    T: Send + 'static,
    R: Send + 'static,
{
    TypedFrame::new(
        unordered_header(id_hash(kind, chain)),
        EngineTask::transition(state, body, settle),
    )
}

pub(crate) fn unordered_header(id: u64) -> FrameHeader {
    let mut header = FrameHeader::new(id);
    header.randomize_hash(NEXT_TASK_SEED.fetch_add(1, Ordering::Relaxed));
    header
}
