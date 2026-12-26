//! The closure frames the evaluation's I/O continuations return.

use std::sync::atomic::{AtomicU64, Ordering};

use euhedral_core::frames::{FrameBox, FrameHeader};
use euhedral_hashing::hasher_api;
use euhedral_inference_runtime::OnceFrame;

static SEEDS: AtomicU64 = AtomicU64::new(0);

/// What a frame of this crate is: the kind goes into the id hash with the step.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    /// A reference record arrived.
    Arrived = 1,
    /// The continuation of a finished call on a file.
    Resolve = 5,
}

/// A frame that runs `work` once, with unordered placement. A frame ended without running drops
/// `work` unrun, and with it whatever `work` holds.
pub(crate) fn frame(kind: Kind, step: usize, work: impl FnOnce() + Send + 'static) -> FrameBox {
    OnceFrame::unordered(
        hasher_api::mix(((kind as u64) << 32) | step as u64 | 1 << 63) ^ SEEDS.fetch_add(1, Ordering::Relaxed),
        move |ran| {
            if ran {
                work();
            }
        },
    )
    .into_box()
}

pub(crate) fn resolve_header() -> FrameHeader {
    let mut header = FrameHeader::new(Kind::Resolve as u64);
    header.randomize_hash(SEEDS.fetch_add(1, Ordering::Relaxed));
    header
}
