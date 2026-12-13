//! The order a sequence's work concludes in: admission order, whatever order it ends in.
//!
//! Work is [admitted](Conclusion::admit) when the owner publishes it, which offers a place in the order to a RustEE
//! [`Sequencer`] and hands the place to the work. The frame that ends the work completes the place with what it
//! ended with; work that is dropped without having ended passes its place, so the work behind it still concludes.
//! Whichever thread completes a place that heads the order concludes the ready prefix, in admission order, by calling
//! the function the order was built with ([`Conclusion::new`]) on that thread. That function must not wait.
//!
//! A value concludes at most once, when its position is reached.

use euhedral_graph::{Sequencer, Slot, Ticket};
use std::fmt;
use std::sync::Arc;

/// The places of a sequence's work, concluded in the order they were admitted.
pub(super) struct Conclusion<T: Send + 'static> {
    order: Arc<Sequencer<Arc<Ticket<T>>>>,
}

impl<T: Send + 'static> fmt::Debug for Conclusion<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Conclusion").finish_non_exhaustive()
    }
}

impl<T: Send + 'static> Conclusion<T> {
    /// An empty order that concludes each completed value through `concluded`, in admission order, on the thread that
    /// completes the place that makes it ready.
    pub(super) fn new(concluded: impl Fn(T) + Send + Sync + 'static) -> Conclusion<T> {
        Conclusion {
            order: Sequencer::ordered(concluded),
        }
    }

    /// The next position in the order. Complete the slot with the value when the work ends; dropping it passes the
    /// position.
    pub(super) fn admit(&self) -> Slot<T> {
        self.order.register()
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the recording fake is shared between the test and the function the order calls"
)]
#[path = "../../tests/unit/generation/conclusion.rs"]
mod tests;
