//! The closure frames the library's calls return from their continuations.

use std::sync::atomic::{AtomicU64, Ordering};

use euhedral_core::frames::{DummyFrame, Frame, FrameBox, FrameError, FrameHeader, TypedFrame};
use euhedral_hashing::hasher_api;
use euhedral_inference_runtime::OnceFrame;

static SEEDS: AtomicU64 = AtomicU64::new(0);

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
    OnceFrame::unordered(
        hasher_api::mix((kind as u64) << 32 | 1 << 63) ^ SEEDS.fetch_add(1, Ordering::Relaxed),
        move |ran| {
            if ran {
                work();
            }
        },
    )
    .into_box()
}

/// A frame that does nothing: what a completion returns when it has handed the chain to another call.
pub(crate) fn idle() -> FrameBox {
    let mut header = FrameHeader::new(0);
    header.randomize_hash(SEEDS.fetch_add(1, Ordering::Relaxed));
    FrameBox::new(header, DummyFrame)
}

/// An I/O result whose completed host step hands ownership to the next operation.
pub(crate) fn follow<T, W, N>(kind: Kind, work: W, next: N) -> FrameBox
where
    T: Send + 'static,
    W: FnOnce() -> Option<T> + Send + 'static,
    N: FnOnce(T) + Send + 'static,
{
    let mut header = FrameHeader::new(kind as u64);
    header.randomize_hash(SEEDS.fetch_add(1, Ordering::Relaxed));
    TypedFrame::new(
        header,
        Follow {
            work: Some(work),
            ready: None,
            next: Some(next),
        },
    )
    .into_box()
}

struct Follow<T, W, N> {
    work: Option<W>,
    ready: Option<T>,
    next: Option<N>,
}

impl<T, W, N> Frame for Follow<T, W, N>
where
    T: Send + 'static,
    W: FnOnce() -> Option<T> + Send + 'static,
    N: FnOnce(T) + Send + 'static,
{
    fn execute(&mut self, _: &mut FrameHeader) -> Result<(), FrameError> {
        self.ready = self.work.take().and_then(|work| work());
        Ok(())
    }

    fn do_finally(mut frame: TypedFrame<Self>) {
        if let Some(ready) = frame.ready.take()
            && let Some(next) = frame.next.take()
        {
            next(ready);
        }
    }
}
