//! Things given up by any thread, waiting for the owner of a lane to free them in stream order.

use std::fmt;

use euhedral_data_structures::queues::{Consumer, MpmcQueue, Multi, Producer};

use crate::DeviceBuffer;

/// Slots in one chunk of the queue. The queue is unbounded and grows by chunks, so this is the size of an allocation
/// step and never a limit: a buffer handed over is always taken.
const CHUNK: usize = 64;

/// The device buffers given up, handed from whichever thread dropped the last holder to the owner of the lane, which
/// frees them in stream order on that lane.
pub type ReleasedBuffers = Released<DeviceBuffer>;

/// A queue of items given up by any thread and taken by the one that frees them. Handing an item over never fails and
/// never waits; taking is by [`Released::drain`].
pub struct Released<T> {
    producer: Producer<T, Multi>,
    consumer: Consumer<T, Multi>,
}

impl<T> fmt::Debug for Released<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Released")
            .field("waiting", &self.consumer.size_long())
            .finish()
    }
}

impl<T> Default for Released<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Released<T> {
    pub fn new() -> Released<T> {
        let queue = MpmcQueue::<T>::new(CHUNK);
        Released {
            producer: queue.producer(),
            consumer: queue.consumer(),
        }
    }

    /// Hands `item` over. Any thread may call it. The queue is unbounded, so the offer is always taken; a refusal
    /// would be a defect in the queue, and is caught in debug builds (the item is dropped in release builds).
    pub fn give(&self, item: T) {
        let offered = self.producer.offer(item);
        debug_assert!(offered.is_ok(), "an unbounded queue refused an item");
    }

    /// Items handed over and not yet taken.
    pub fn waiting(&self) -> u64 {
        self.consumer.size_long()
    }

    /// Whether nothing waits.
    pub fn is_empty(&self) -> bool {
        self.consumer.is_empty()
    }

    /// Passes every waiting item to `release`, oldest first, and returns how many. If another thread is taking at the
    /// same moment it stops early: what is left is taken by the next call.
    pub fn drain(&self, release: impl FnMut(T)) -> u64 {
        self.consumer.drain_all(release)
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "the test starts threads to hand items over from several producers at once, and joins them"
)]
#[path = "../tests/unit/released.rs"]
mod tests;
