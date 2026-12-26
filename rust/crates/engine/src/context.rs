//! What a frame waiting on the device asks of it: whether a marker of a lane has been reached, and what ends every
//! such wait when the device has failed.

use std::sync::Arc;

use euhedral_graph::{LanePool, Marker};

/// The lanes a waiting frame watches, or none before they are opened. Cheap to clone; thread safe.
#[derive(Clone, Debug, Default)]
pub(crate) struct DeviceContext {
    lanes: Option<Arc<LanePool>>,
}

impl DeviceContext {
    /// The context of `lanes`.
    pub(crate) fn over(lanes: Arc<LanePool>) -> Self {
        Self { lanes: Some(lanes) }
    }

    /// Whether a wait behind `marker` is over: the lane reached it, or the lanes were declared dead (a faulted device
    /// never reaches it, and its waiters must run to learn that). A context without lanes has nothing to wait for.
    /// Never blocks.
    pub(crate) fn is_over(&self, marker: Marker) -> bool {
        self.lanes
            .as_ref()
            .is_none_or(|lanes| lanes.reached(marker) || lanes.is_dead())
    }

    /// Whether the device confirmed the marker. Query before checking health because the query can poison the device.
    pub(crate) fn confirmed(&self, marker: Marker, poisoned: impl FnOnce() -> bool) -> bool {
        self.lanes
            .as_ref()
            .is_some_and(|lanes| lanes.reached(marker) && !poisoned() && !lanes.is_dead())
    }

    /// Declares the lanes dead when the device `poisoned` them, which ends every wait on them (see
    /// [`is_over`](Self::is_over)). Idempotent; never blocks.
    pub(crate) fn check_health(&self, poisoned: bool) {
        if poisoned && let Some(lanes) = &self.lanes {
            lanes.declare_dead();
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/context.rs"]
mod tests;
