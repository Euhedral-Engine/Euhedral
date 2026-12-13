//! The one place the run's startup and shutdown wait: the calling thread starts an asynchronous call and blocks until
//! the frame that ends it answers. A frame never uses this.
//!
//! A single call is bounded by [`LONGEST_CALL`]. The run, which may last days, is not bounded by a time: its frames
//! [`beat`](Reply::beat) at every window, update, read and write they finish, and [`follow`](Wait::follow) fails it
//! only when a whole [`STALL`] passes with no beat.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use euhedral_inference_runtime::Handoff;

use super::error::RunError;
use crate::resume::Then;
use crate::step::idle;

/// The longest the startup or the shutdown waits for one call: a bound on the wait, not a rate.
const LONGEST_CALL: Duration = Duration::from_secs(24 * 60 * 60);

/// How long a run may go without finishing any call before it counts as hung, unless the run is asked otherwise: a
/// window, an update, a read or a write takes seconds, and the largest piece of a save a few more.
pub const STALL: Duration = Duration::from_secs(30 * 60);

/// The waiting end.
pub struct Wait<T> {
    cell: Arc<Handoff<Result<T, RunError>>>,
    beats: Arc<AtomicU64>,
    halted: Arc<AtomicBool>,
}

/// The answering end: the first answer counts, and a call dropped without one answers that it ended.
pub struct Reply<T> {
    cell: Arc<Handoff<Result<T, RunError>>>,
    sent: AtomicBool,
    beats: Arc<AtomicU64>,
    halted: Arc<AtomicBool>,
}

impl<T> Debug for Wait<T> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("Wait").finish_non_exhaustive()
    }
}

impl<T> Debug for Reply<T> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("Reply").finish_non_exhaustive()
    }
}

/// A waiting end and the answering end that reaches it.
pub fn pair<T>() -> (Wait<T>, Arc<Reply<T>>) {
    let (cell, beats, halted) = (
        Handoff::new(),
        Arc::new(AtomicU64::new(0)),
        Arc::new(AtomicBool::new(false)),
    );
    let reply = Arc::new(Reply {
        cell: Arc::clone(&cell),
        sent: AtomicBool::new(false),
        beats: Arc::clone(&beats),
        halted: Arc::clone(&halted),
    });
    (Wait { cell, beats, halted }, reply)
}

/// Tells whether a run has stopped finishing calls: it has when the beats are the same at two looks.
#[derive(Debug)]
struct Watch {
    last: u64,
}

impl Watch {
    /// Looks at the beats; true when they have not moved since the look before.
    fn stalled(&mut self, beats: u64) -> bool {
        let same = beats == self.last;
        self.last = beats;
        same
    }
}

impl<T> Reply<T> {
    /// Tells the waiting end that the run finished a call, so that it is not hung. Fails when the waiting end had given
    /// the run up as hung before this call finished: the run then ends here, with its lane, instead of going on.
    pub fn beat(&self) -> Result<(), RunError> {
        self.beats.fetch_add(1, Ordering::Relaxed);
        if self.halted.load(Ordering::Acquire) {
            return Err(RunError::Broken(
                "the run was given up as hung, and ended at the first call that finished after".to_owned(),
            ));
        }
        Ok(())
    }

    /// Answers, unless an answer has been given.
    pub fn send(&self, answer: Result<T, RunError>) {
        if !self.sent.swap(true, Ordering::AcqRel) {
            self.cell.send(answer);
        }
    }
}

impl<T> Drop for Reply<T> {
    fn drop(&mut self) {
        self.send(Err(RunError::Broken("a call ended without answering".to_owned())));
    }
}

impl<T: Send + 'static> Wait<T> {
    /// Blocks until the call answers.
    #[allow(
        clippy::disallowed_methods,
        reason = "startup and shutdown: the calling thread is the binary's own, never a worker"
    )]
    pub fn block(self) -> Result<T, RunError> {
        self.cell
            .wait(LONGEST_CALL)
            .map_err(|_| RunError::Broken("a call did not answer in time".to_owned()))?
    }
}

impl<T: Send + 'static> Wait<T> {
    /// Blocks until the run answers, however long it takes, and gives it up only when it stops finishing calls: when
    /// the beats did not move over `stall`, the run is told to end at its next finished call, so that its lane comes
    /// back in the answer, and is waited for one more `stall`. The error names what never happened.
    #[allow(
        clippy::disallowed_methods,
        reason = "shutdown: the calling thread is the binary's own, never a worker"
    )]
    pub fn follow(self, stall: Duration) -> Result<T, RunError> {
        let mut watch = Watch {
            last: self.beats.load(Ordering::Relaxed),
        };
        loop {
            if let Ok(answer) = self.cell.wait(stall) {
                return answer;
            }
            if watch.stalled(self.beats.load(Ordering::Relaxed)) {
                self.halted.store(true, Ordering::Release);
                return self.cell.wait(stall).unwrap_or_else(|_| {
                    Err(RunError::Broken(format!(
                        "the run finished no window, update, read or write in {} seconds and did not end; its lane \
                         is in the call that never finished and was not closed",
                        stall.as_secs()
                    )))
                });
            }
        }
    }
}

/// The `Done` of a call that reports to `reply`.
pub fn done<T, E>(reply: &Arc<Reply<T>>) -> Arc<dyn Fn(Result<T, E>) + Send + Sync>
where
    T: Send + 'static,
    E: Into<RunError> + 'static,
{
    let reply = Arc::clone(reply);
    Arc::new(move |result| reply.send(result.map_err(Into::into)))
}

/// The continuation of a resume file's call that reports to `reply`.
pub fn then<T: Send + 'static>(reply: &Arc<Reply<T>>) -> Then<T> {
    let reply = Arc::clone(reply);
    Box::new(move |result| {
        reply.send(result.map_err(RunError::from));
        idle()
    })
}

/// Runs a call that starts with `start(reply)` and waits for its answer. A call that cannot start returns its error.
pub fn call<T, E>(start: impl FnOnce(Arc<Reply<T>>) -> Result<(), E>) -> Result<T, RunError>
where
    T: Send + 'static,
    E: Into<RunError>,
{
    let (wait, reply) = pair();
    start(reply).map_err(Into::into)?;
    wait.block()
}

#[cfg(test)]
#[path = "../../../tests/unit/mtp/train/wait.rs"]
mod tests;
