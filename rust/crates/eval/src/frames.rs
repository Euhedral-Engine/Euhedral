//! The closure frames the evaluation's I/O continuations return.

use euhedral_core::frames::FrameBox;
use euhedral_hashing::hasher_api;
use euhedral_inference_runtime::OnceFrame;

/// What a frame of this crate is: the kind goes into the id hash with the step.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    /// A reference record arrived.
    Arrived = 1,
    /// The continuation of a finished call on a file.
    Resolve = 5,
}

/// A frame that runs `work` once, with an id hash distinct per kind and step. A frame ended without running drops
/// `work` unrun, and with it whatever `work` holds.
pub(crate) fn frame(kind: Kind, step: usize, work: impl FnOnce() + Send + 'static) -> FrameBox {
    OnceFrame::ordered(
        hasher_api::mix(((kind as u64) << 32) | step as u64 | 1 << 63),
        move |ran| {
            if ran {
                work();
            }
        },
    )
    .into_box()
}
