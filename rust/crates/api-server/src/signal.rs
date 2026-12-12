//! A change signal for tests: the fakes notify it when what a test observes changed, and the test blocks on it until
//! its condition holds. Nothing sleeps and nothing polls on a timer: a waiter wakes only on a change.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "test fixture: a test thread blocks on a condition variable, with a hang deadline"
)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Wakes the threads that wait for a change. Cheap to share: every holder notifies and waits on the same state.
#[derive(Debug, Default)]
pub struct Signal {
    changes: Mutex<u64>,
    changed: Condvar,
    active: AtomicUsize,
    waiting: AtomicUsize,
}

impl Signal {
    /// Tells every waiter that something changed. The change must be visible to a `condition` before this is called.
    pub fn notify(&self) {
        *self.changes.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.changed.notify_all();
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
