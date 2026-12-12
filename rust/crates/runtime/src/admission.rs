//! The count of a pool's admitted frames that a graceful close drains.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Set in the count once it is closed.
const CLOSED: usize = 1 << (usize::BITS - 1);

/// Counts admitted frames from their admission until they retire, and names the one call that drains the count after
/// it was closed.
///
/// - Open: [`admit`](Self::admit) counts a frame in.
/// - Closed with frames live: `admit` still counts a frame in, so a live frame's follow-up is admitted.
/// - Closed with none live: drained, and `admit` refuses from then on.
///
/// Exactly one call reports the drain: the [`close`](Self::close) that finds no frame live, or the
/// [`retire`](Self::retire) that takes the last one off a closed count. Thread safe.
#[derive(Debug, Default)]
pub(crate) struct Admissions {
    /// The live frames, with [`CLOSED`] set once closed.
    live: AtomicUsize,
}

impl Admissions {
    /// Counts one frame in and returns `true`; returns `false`, counting nothing, once the count is drained or holds
    /// `usize::MAX / 2` frames.
    pub(crate) fn admit(&self) -> bool {
        let mut count = self.live.load(Ordering::Acquire);
        while count != CLOSED && (count & !CLOSED) + 1 < CLOSED {
            match self
                .live
                .compare_exchange_weak(count, count + 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(now) => count = now,
            }
        }
        false
    }

    /// Takes one admitted frame off and returns whether that drained a closed count. Each [`admit`](Self::admit) that
    /// returned `true` is retired once.
    pub(crate) fn retire(&self) -> bool {
        let before = self.live.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(before & !CLOSED > 0, "a retire without an admission");
        before == CLOSED | 1
    }

    /// Closes the count and returns whether no frame was live, so this call drained it. Idempotent: only the first
    /// call can return `true`.
    pub(crate) fn close(&self) -> bool {
        self.live.fetch_or(CLOSED, Ordering::AcqRel) == 0
    }
}

#[cfg(test)]
#[path = "../tests/unit/admission.rs"]
mod tests;
