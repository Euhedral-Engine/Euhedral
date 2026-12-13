//! The search's host tasks (the members' fits and the RCO cells) as work on the host runtime's pool.

use std::sync::Arc;
use std::time::Duration;

use euhedral_inference_quantization::mixed::search::{Fan, SearchFailure};
use euhedral_inference_runtime::{Handoff, HostRuntime};

/// Why a task has no answer: its frame was dropped before it ran, or its closure ended without sending (it panicked).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Lost;

/// The sending end of one task's answer. Whoever holds it sends in `Drop` when nothing was sent, so the waiter hears
/// of a task that panicked or was dropped unrun at once, never after its bound.
struct Slot<T> {
    done: Arc<Handoff<Result<T, Lost>>>,
    sent: bool,
}

impl<T> Slot<T> {
    fn new(done: &Arc<Handoff<Result<T, Lost>>>) -> Slot<T> {
        Slot {
            done: Arc::clone(done),
            sent: false,
        }
    }

    fn send(mut self, answer: T) {
        self.sent = true;
        self.done.send(Ok(answer));
    }
}

impl<T> Drop for Slot<T> {
    fn drop(&mut self) {
        if !self.sent {
            self.done.send(Err(Lost));
        }
    }
}

/// Runs the tasks of the search on the host runtime's pool, `sinks` at a time, and joins them in the order they were given.
/// The calling thread, outside the lattice, waits for each wave, at most `longest_wave` for a task. A map holds an
/// admission of the host for its whole run, so a graceful close of the host waits for it, the waves it has yet to
/// offer included; a forced close drops the tasks queued, and the map fails naming the loss.
pub(super) struct HostFan {
    host: Arc<HostRuntime>,
    sinks: usize,
    longest_wave: Duration,
}

impl HostFan {
    /// Refuses no sinks and no time to wait: either would fail every wave.
    pub(super) fn new(host: Arc<HostRuntime>, sinks: usize, longest_wave: Duration) -> Result<HostFan, SearchFailure> {
        if sinks == 0 {
            return Err(SearchFailure::Host(
                "a host fan needs at least one sink, not 0".to_owned(),
            ));
        }
        if longest_wave.is_zero() {
            return Err(SearchFailure::Host(
                "a host fan needs a wave bound above 0 seconds, not 0".to_owned(),
            ));
        }
        Ok(HostFan {
            host,
            sinks,
            longest_wave,
        })
    }
}

impl Fan for HostFan {
    fn map<T: Send + 'static>(&self, tasks: Vec<Box<dyn FnOnce() -> T + Send>>) -> Result<Vec<T>, SearchFailure> {
        let lost = |why: &str| SearchFailure::Host(why.to_owned());
        let _admission = self
            .host
            .admit()
            .ok_or_else(|| lost("the host runtime takes no more work"))?;
        let mut answers = Vec::with_capacity(tasks.len());
        let mut waiting = tasks.into_iter();
        loop {
            let mut wave = Vec::with_capacity(self.sinks);
            for task in waiting.by_ref().take(self.sinks) {
                let done = Handoff::new();
                let slot = Slot::new(&done);
                // A task the pool drops unrun drops its slot, which sends the loss.
                let run = move |ran: bool| {
                    if ran {
                        slot.send(task());
                    }
                };
                if self.host.spawn_unordered(run).is_err() {
                    return Err(lost("the host runtime refused a task"));
                }
                wave.push(done);
            }
            if wave.is_empty() {
                return Ok(answers);
            }
            for done in wave {
                let answer = done
                    .wait(self.longest_wave)
                    .map_err(|_| lost("a host task did not come back in time"))?
                    .map_err(|Lost| lost("a host task panicked or was dropped before it ran"))?;
                answers.push(answer);
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test: a failed unwrap is the failure, and a hang deadline names what never happened"
)]
#[path = "../../tests/unit/allocate/fan.rs"]
mod tests;
