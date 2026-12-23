//! Scoring a candidate against a reference: the logits of an artifact, forced through the engine over the chunks of a
//! `.kld` file, reduced on the device to a KL divergence and a negative log likelihood per position, and summarised.
//!
//! - [`Scorer`]: groups rows from every run on the lane.
//! - [`score`]: the run over a reference's chunks.
//!
//! The engine hands a row to a sink as host bytes that are valid only for the call, so a row is copied, uploaded
//! with its reference record on the scorer's own lane and reduced there.

mod chunk;
mod run;
mod scorer;

pub use run::{Scored, Source, score};
pub use scorer::{GroupEnd, GroupLane, Refusal, Scorer};

/// The chunks a run forces together: `requested`, or as many as the engine holds sequences and the reference has
/// chunks, at most [`DEFAULT_BATCH`]. A request over what the engine holds is refused.
pub fn batch_for(requested: Option<usize>, sequences: usize, chunks: usize) -> Result<usize, String> {
    match requested {
        Some(0) => Err("--batch must be at least 1".to_owned()),
        Some(batch) if batch > sequences => Err(format!(
            "--batch {batch} is more than the {sequences} sequences the engine holds"
        )),
        Some(batch) => Ok(batch.min(chunks.max(1))),
        None => Ok(DEFAULT_BATCH.min(sequences).min(chunks).max(1)),
    }
}

/// The chunks forced together when `--batch` is not given.
pub const DEFAULT_BATCH: usize = 4;

#[cfg(test)]
#[path = "../tests/unit/score.rs"]
mod tests;
