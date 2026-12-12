//! The continuation of a call, held until one step ends the call.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use euhedral_core::frames::FrameBox;
use euhedral_data_structures::sync::ClaimCell;
use euhedral_io::Refused;

use super::{ResumeError, Then};
use crate::step::idle;

/// A continuation that waits to be taken by whichever of the steps of a call ends the call, so that it runs once. A
/// step that is dropped without running (the runtime or the I/O engine is closing) ends the call with
/// [`ResumeError::Closed`]: see [`Call::submit`].
pub(super) struct Call<T>(Arc<ClaimCell<Option<Then<T>>>>);

impl<T> Clone for Call<T> {
    fn clone(&self) -> Call<T> {
        Call(Arc::clone(&self.0))
    }
}

impl<T> Call<T> {
    pub(super) fn new(then: Then<T>) -> Call<T> {
        Call(Arc::new(ClaimCell::new(Some(then))))
    }

    /// Ends the call with `result`: runs the continuation if no step has yet, and returns its frame.
    pub(super) fn finish(&self, result: Result<T, ResumeError>) -> FrameBox {
        let taken = self.0.try_claim().and_then(|mut claim| claim.take());
        match taken {
            Some(then) => then(result),
            None => idle(),
        }
    }

    /// Ends the call with the error of a step that could not start; a step that started is nothing to do.
    pub(super) fn fail<U>(&self, started: Result<U, ResumeError>) -> FrameBox {
        match started {
            Ok(_) => idle(),
            Err(error) => self.finish(Err(error)),
        }
    }

    /// Starts a step. `held` is what the step keeps until it runs; `start` gets the watch the step's closure must own
    /// and submits the closure.
    ///
    /// A submission that is refused hands the closure back and says so by the error: the watch says nothing then, and
    /// the call is not ended. A closure that is dropped after the submission was accepted ends the call with
    /// [`ResumeError::Closed`], whichever thread drops it.
    pub(super) fn submit<H, C, B>(
        &self,
        held: H,
        start: impl FnOnce(Watch<T, H>) -> Result<(), Refused<C, B>>,
    ) -> Result<(), ResumeError> {
        let armed = Arc::new(AtomicBool::new(true));
        let watch = Watch {
            held,
            ending: Ending {
                call: self.clone(),
                armed: Arc::clone(&armed),
            },
        };
        start(watch).map_err(|refused| {
            armed.store(false, Ordering::SeqCst);
            ResumeError::Io(refused.into_error())
        })
    }
}

/// What a step's closure owns: what the step keeps (`held`) and the duty to end the call if the closure is dropped
/// without running. `held` is dropped first, so a continuation that ends the call finds no handle of the step.
pub(super) struct Watch<T, H> {
    held: H,
    ending: Ending<T>,
}

impl<T, H> Watch<T, H> {
    /// The closure runs: the watch no longer ends the call. Returns the call and what the step kept.
    pub(super) fn take(self) -> (Call<T>, H) {
        let Watch { held, ending } = self;
        (ending.disarm(), held)
    }
}

struct Ending<T> {
    call: Call<T>,
    armed: Arc<AtomicBool>,
}

impl<T> Ending<T> {
    fn disarm(self) -> Call<T> {
        self.armed.store(false, Ordering::SeqCst);
        self.call.clone()
    }
}

impl<T> Drop for Ending<T> {
    // This runs the caller's continuation inside a drop, on the thread of the runtime or engine that discards the step.
    fn drop(&mut self) {
        if self.armed.load(Ordering::SeqCst) {
            drop(self.call.finish(Err(ResumeError::Closed)));
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/resume/call.rs"]
mod tests;
