//! The pool of idle sequences: which of the engine's sequences can take a request now.
//!
//! A request takes a sequence from the pool when it is admitted and holds a [`Lease`] on it until its run is dropped, so
//! that the sequence goes back on every end: finished, cancelled, failed, refused or withdrawn. A request whose owner
//! panicked twice leaves quanta in flight that can no longer be accounted for: its lease is forgotten, and the sequence
//! stays out of the pool for good, so that no next request races them. The state is one flag per sequence, taken and given back with atomic operations: no lock and no wait. The
//! lowest idle sequence is taken first, so requests that follow one another stay on the same sequence and its graphs.
//!
//! Whether a request is admitted depends on the pool alone, never on whether a turn of an owner holds its claim at the
//! moment.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use euhedral_inference_model::state::SequenceId;

/// The idle sequences of an engine.
#[derive(Debug)]
pub(crate) struct SequencePool {
    running: Vec<Arc<AtomicBool>>,
}

impl SequencePool {
    /// A pool of `sequences` sequences, all idle.
    pub(crate) fn new(sequences: usize) -> SequencePool {
        SequencePool {
            running: (0..sequences).map(|_| Arc::new(AtomicBool::new(false))).collect(),
        }
    }

    /// The number of sequences, idle or not.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.running.len()
    }

    /// Takes the lowest idle sequence, or `None` when every sequence is running a request.
    pub(crate) fn take(&self) -> Option<(SequenceId, Lease)> {
        self.running.iter().enumerate().find_map(|(index, flag)| {
            flag.compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .ok()
                .map(|_| (SequenceId(index), Lease { flag: Arc::clone(flag) }))
        })
    }

    /// How many sequences are running a request.
    #[cfg(test)]
    pub(crate) fn running(&self) -> usize {
        self.running.iter().filter(|flag| flag.load(Ordering::Acquire)).count()
    }
}

/// A sequence taken from the pool: dropping it gives the sequence back.
#[derive(Debug)]
pub(crate) struct Lease {
    flag: Arc<AtomicBool>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/generation/pool.rs"]
mod tests;
