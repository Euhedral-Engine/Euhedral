//! The closure frames the library's calls return from their continuations.

use euhedral_core::frames::{DummyFrame, FrameBox};
use euhedral_hashing::hasher_api;
use euhedral_inference_runtime::OnceFrame;

/// What a frame of this library is, for its id hash.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    /// The continuation of a finished call.
    Resolve = 3,
    /// The append of one answered sequence to the corpus.
    Corpus = 4,
}

/// A frame of `kind` that runs `work` once, or drops it unrun when the frame is ended without running.
pub(crate) fn step(kind: Kind, work: impl FnOnce() + Send + 'static) -> FrameBox {
    OnceFrame::ordered(hasher_api::mix((kind as u64) << 32 | 1 << 63), move |ran| {
        if ran {
            work();
        }
    })
    .into_box()
}

/// A frame that does nothing: what a completion returns when it has handed the chain to another call.
pub(crate) fn idle() -> FrameBox {
    DummyFrame::boxed()
}
