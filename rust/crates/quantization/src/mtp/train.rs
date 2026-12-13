//! Training the drafter from a corpus of the base model's hidden states and tokens, as `quantize train-drafter` does.
//!
//! - [`load`]: the startup, which waits: the device, the drafter's parameters, the artifact, the corpus, the state.
//! - [`run`]: the run as frames, from the first window to the last save.
//! - [`lane`]: the lane's stream with the drafter, and what it runs for a window, an update and a read.
//! - [`data`]: the corpus in memory, checked, and its split into training and held-out sequences.
//! - [`state`]: where each part of the parameters lies in the saved files.
//! - [`progress`]: where a run is, what each outcome of the device does to it, and the header of the saved state.
//! - [`stage`]: the device inputs of a window and the rows its drafts are checked against.
//! - [`settings`]: the run's settings and their refusals, and the host arithmetic of windows, shuffle and schedule.

pub mod data;
pub mod error;
pub mod lane;
pub mod load;
pub mod options;
pub mod progress;
pub mod run;
pub mod settings;
pub mod stage;
pub mod state;
pub mod wait;
pub mod window;

use std::sync::Arc;
use std::time::Duration;

pub use error::RunError;
pub use lane::Lane;
pub use options::{Host, Log, Options};
pub use run::{Ended, Summary};
use wait::{Reply, pair};

/// Trains the drafter as `options` say: loads, runs and closes the lane. Waits for the run, so the caller is the
/// binary's own thread, never a worker.
pub fn train(options: &Options, host: &Host<'_>, log: &Log) -> Result<Summary, RunError> {
    let ready = load::load(options, host, log)?;
    drive(options.stall, |reply| {
        run::start(ready, options, host, Arc::clone(log), reply)
    })
}

/// Starts a run with `start`, follows it until it ends and closes the lane it gives back, here on the calling
/// thread. The run's error comes before the close's. A run that finishes no call over `stall` is told to end at its
/// next one, which returns its lane to be closed; one that never finishes a call fails, naming that no window, update,
/// read or write finished.
pub fn drive<L: Lane>(stall: Duration, start: impl FnOnce(Arc<Reply<Ended<L>>>)) -> Result<Summary, RunError> {
    let (wait, reply) = pair();
    start(reply);
    let ended = wait.follow(stall)?;
    let closed = ended.lane.close();
    let summary = ended.outcome?;
    closed?;
    Ok(summary)
}

#[cfg(test)]
#[path = "../../tests/unit/mtp/train.rs"]
mod tests;
