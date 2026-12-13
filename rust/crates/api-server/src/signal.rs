//! A change signal for tests: the fakes notify it when what a test observes changed, and the test blocks on it until
//! its condition holds. Nothing sleeps and nothing polls on a timer: a waiter wakes only on a change.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "test fixture: a test thread blocks on a condition variable, with a hang deadline"
)]

use std::fmt::{self, Debug, Formatter};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

/// Runs on the notifying thread at each change.
type Hook = Box<dyn Fn() + Send + Sync>;

/// Wakes the threads that wait for a change. Cheap to share: every holder notifies and waits on the same state.
#[derive(Default)]
pub struct Signal {
    changes: Mutex<u64>,
    changed: Condvar,
    active: AtomicUsize,
    waiting: AtomicUsize,
    peer_eofs: AtomicUsize,
    hook: OnceLock<Hook>,
}

impl Debug for Signal {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("Signal")
            .field("queue", &self.queue())
            .finish_non_exhaustive()
    }
}

impl Signal {
    /// Tells every waiter that something changed, after the hook ran. The change must be visible to a `condition`
    /// before this is called.
    pub fn notify(&self) {
        if let Some(hook) = self.hook.get() {
            hook();
        }
        *self.changes.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.changed.notify_all();
    }

    /// Runs `hook` on the notifying thread at each change from now on, before the waiters wake: a test sees the state
    /// at the very moment it was published, and acts in it. The hook may notify again, which runs it again on the same
    /// thread. `false` when a hook was set already; it stays.
    pub fn on_notify(&self, hook: impl Fn() + Send + Sync + 'static) -> bool {
        self.hook.set(Box::new(hook)).is_ok()
    }

    /// Stores how many generations run and how many requests wait for a slot, then notifies.
    pub fn record_queue(&self, active: usize, waiting: usize) {
        self.active.store(active, Ordering::Release);
        self.waiting.store(waiting, Ordering::Release);
        self.notify();
    }

    /// The generations that run and the requests that wait, as the last [`record_queue`](Signal::record_queue) left them.
    pub fn queue(&self) -> (usize, usize) {
        (
            self.active.load(Ordering::Acquire),
            self.waiting.load(Ordering::Acquire),
        )
    }

    /// Counts a client's half close that its answer acted on (ended the request or kept its stream), then notifies.
    pub fn record_peer_eof(&self) {
        self.peer_eofs.fetch_add(1, Ordering::AcqRel);
        self.notify();
    }

    /// How many half closes the answers acted on.
    pub fn peer_eofs(&self) -> usize {
        self.peer_eofs.load(Ordering::Acquire)
    }

    /// Blocks until `condition` holds, re-checking it after each change. The condition runs without the signal's lock
    /// held, so it may itself change things and notify. Returns whether it held: `false` means it still did not after
    /// `hang`, a hang the caller reports with what it was waiting for.
    pub fn wait(&self, hang: Duration, mut condition: impl FnMut() -> bool) -> bool {
        let end = Instant::now() + hang;
        loop {
            let seen = *self.changes.lock().unwrap_or_else(PoisonError::into_inner);
            if condition() {
                return true;
            }
            let mut changes = self.changes.lock().unwrap_or_else(PoisonError::into_inner);
            while *changes == seen {
                let left = end.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return false;
                }
                changes = self
                    .changed
                    .wait_timeout(changes, left)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }
    }
}
