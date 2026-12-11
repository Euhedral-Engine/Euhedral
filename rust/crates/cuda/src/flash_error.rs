//! The refusal of a Flash-Next launch planner.

use thiserror::Error;

/// A launch or a stage the Flash-Next kernels refuse, with the value that broke the rule.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FlashError {
    #[error("{op}: {what}")]
    Refused { op: &'static str, what: String },
}

impl FlashError {
    /// The refusal of `op` for `what`.
    pub fn refused(op: &'static str, what: impl Into<String>) -> Self {
        Self::Refused { op, what: what.into() }
    }
}
