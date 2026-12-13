//! The small frames of the server: a closure called once, on a worker or, when the frame never runs, with `false`.

use std::sync::atomic::{AtomicU64, Ordering};

use euhedral_core::frames::FrameBox;
use euhedral_inference_runtime::OnceFrame;

/// The seed of the next frame's routing hash.
static SEEDS: AtomicU64 = AtomicU64::new(0);

/// A frame that calls `work(true)` once on a worker, or `work(false)` once, on whichever thread drops it, if it never
/// ran: so a continuation inside it is called exactly once whatever the lattice does with the frame. Each frame has a
/// routing hash of its own, so no two are tied to one worker's order.
pub(crate) fn once_or_refused(work: impl FnOnce(bool) + Send + 'static) -> FrameBox {
    OnceFrame::unordered(SEEDS.fetch_add(1, Ordering::Relaxed), work).into_box()
}

/// A frame that calls `work` once on a worker. A frame that never runs does not call it.
pub(crate) fn once(work: impl FnOnce() + Send + 'static) -> FrameBox {
    once_or_refused(move |ran| {
        if ran {
            work();
        }
    })
}
