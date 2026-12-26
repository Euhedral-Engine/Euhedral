//! The small frames of the server: a closure called once, on a worker or, when the frame never runs, with `false`.

use std::sync::atomic::{AtomicU64, Ordering};

use euhedral_core::frames::{Frame, FrameBox, FrameError, FrameHeader, TypedFrame};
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

/// Delivers work on a worker or on refusal, and acknowledges delivery from finalization or drop.
pub(crate) fn delivery(work: impl FnOnce() + Send + 'static, done: impl FnOnce() + Send + 'static) -> FrameBox {
    let mut header = FrameHeader::new(0);
    header.randomize_hash(SEEDS.fetch_add(1, Ordering::Relaxed));
    TypedFrame::new(
        header,
        Delivery {
            work: Some(Box::new(work)),
            _done: Acknowledge(Some(Box::new(done))),
        },
    )
    .into_box()
}

struct Delivery {
    work: Option<Box<dyn FnOnce() + Send>>,
    _done: Acknowledge,
}

impl Frame for Delivery {
    fn execute(&mut self, _: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(work) = self.work.take() {
            work();
        }
        Ok(())
    }
}

impl Drop for Delivery {
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            work();
        }
    }
}

struct Acknowledge(Option<Box<dyn FnOnce() + Send>>);

impl Drop for Acknowledge {
    fn drop(&mut self) {
        if let Some(done) = self.0.take() {
            done();
        }
    }
}

/// Runs a step and transfers its result to the successor from the finalizer. A step dropped unrun receives false.
pub(crate) fn transition<T, W, N>(work: W, next: N) -> FrameBox
where
    T: Send + 'static,
    W: FnOnce(bool) -> Option<T> + Send + 'static,
    N: FnOnce(T) + Send + 'static,
{
    let mut header = FrameHeader::new(0);
    header.randomize_hash(SEEDS.fetch_add(1, Ordering::Relaxed));
    TypedFrame::new(
        header,
        Transition {
            work: Some(work),
            ready: None,
            next: Some(next),
        },
    )
    .into_box()
}

struct Transition<T, W: FnOnce(bool) -> Option<T>, N> {
    work: Option<W>,
    ready: Option<T>,
    next: Option<N>,
}

impl<T, W, N> Frame for Transition<T, W, N>
where
    T: Send + 'static,
    W: FnOnce(bool) -> Option<T> + Send + 'static,
    N: FnOnce(T) + Send + 'static,
{
    fn execute(&mut self, _: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(work) = self.work.take() {
            self.ready = work(true);
        }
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

impl<T, W: FnOnce(bool) -> Option<T>, N> Drop for Transition<T, W, N> {
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            drop(work(false));
        }
    }
}
