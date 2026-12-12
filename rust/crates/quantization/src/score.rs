//! The score kernel and the statistics of a score: what the scorer in the evaluation crate reduces a teacher-forced
//! run's logits rows to.
//!
//! - [`summary`]: the text of a score, and the statistics under it.
//! - [`device`]: the score kernel on a lane.

pub mod device;
pub mod summary;
