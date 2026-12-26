//! The closure frame: a closure that runs once on a lattice worker, or is told that it never ran.

use std::fmt;
use std::time::Instant;

use euhedral_core::frames::{Frame, FrameError, FrameHeader, TypedFrame};
use euhedral_graph::{Deferrable, Wait};

/// The id hash of every unordered frame; its routing hash is this mixed with the frame's seed.
const UNORDERED_ID: u64 = 0x6f6e_6365;

/// What a frame calls once: `true` when the frame ran on a worker, `false` when it never did.
pub(crate) type AfterWork = Box<dyn FnOnce() + Send>;
type Work = Box<dyn FnOnce(bool) -> Option<AfterWork> + Send>;

/// A frame that calls its closure exactly once, however the lattice treats it.
///
/// - Executed: the closure is called with `true`, on the worker that ran the frame.
/// - Refused by a source, killed before it ran (a killed frame runs `do_finally` and not `execute`) or dropped without
///   running: the closure is called with `false`, on the thread that finalizes or drops the frame, and nothing else of
///   the work runs.
///
/// So a continuation held by the closure (a hand-off to send, a count to release) is called once on every path.
/// Frames of one id hash ([`ordered`](Self::ordered)) run one at a time, in the order they were offered. Frames made by
/// [`unordered`](Self::unordered) spread over the lattice's partitions by their seeds.
///
/// A closure that panics while running ends its frame through `do_finally_with_error`; the closure is not called
/// again.
pub struct OnceFrame {
    work: Option<Work>,
    after: Option<AfterWork>,
}

impl OnceFrame {
    /// A frame that runs `work` once. Frames with the same `id_hash` run in the order offered, on one CPU.
    pub fn ordered(id_hash: u64, work: impl FnOnce(bool) + Send + 'static) -> TypedFrame<OnceFrame> {
        Self::frame(FrameHeader::new(id_hash), move |ran| {
            work(ran);
            None
        })
    }

    /// A frame that runs `work` once and keeps no order with other frames: its routing hash is derived from `seed`, so
    /// distinct seeds spread over the partitions.
    pub fn unordered(seed: u64, work: impl FnOnce(bool) + Send + 'static) -> TypedFrame<OnceFrame> {
        Self::transition(seed, move |ran| {
            work(ran);
            None
        })
    }

    pub(crate) fn transition(
        seed: u64,
        work: impl FnOnce(bool) -> Option<AfterWork> + Send + 'static,
    ) -> TypedFrame<OnceFrame> {
        let mut header = FrameHeader::new(UNORDERED_ID);
        header.randomize_hash(seed);
        Self::frame(header, work)
    }

    fn frame(
        header: FrameHeader,
        work: impl FnOnce(bool) -> Option<AfterWork> + Send + 'static,
    ) -> TypedFrame<OnceFrame> {
        TypedFrame::new(
            header,
            OnceFrame {
                work: Some(Box::new(work)),
                after: None,
            },
        )
    }
}

impl fmt::Debug for OnceFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OnceFrame")
            .field("pending", &self.work.is_some())
            .finish()
    }
}

impl Frame for OnceFrame {
    fn execute(&mut self, _header: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(work) = self.work.take() {
            self.after = work(true);
        }
        Ok(())
    }

    fn do_finally(mut frame: TypedFrame<Self>) {
        if let Some(after) = frame.after.take() {
            after();
        }
    }
}

impl Drop for OnceFrame {
    /// A frame that never ran tells its closure so: this runs when a killed frame is finalized, when a refused frame is
    /// dropped and when a pool lets go of a frame it held.
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            drop(work(false));
        }
    }
}

impl Deferrable for OnceFrame {
    fn wait(&self) -> Option<Wait> {
        None
    }

    fn is_ready(&self, _now: Instant) -> bool {
        true
    }
}

#[cfg(test)]
#[path = "../tests/unit/once.rs"]
mod tests;
