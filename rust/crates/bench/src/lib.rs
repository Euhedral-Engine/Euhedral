//! The benchmark: its configuration files and result rows, and the runner that measures this engine on the
//! deterministic prompt corpora of [`euhedral_inference_tokenizer::prompt`].
//!
//! The quality tools ([`score`], [`drift`]) read a llama.cpp reference (the quantization library's `kld`) or compare two
//! runs, scoring the engine's logits rows in `host` lake frames (its `rows`).
//!
//! The crate is a library and a thin binary. The library carries the no-wait rules of the workspace: nothing in it
//! prints, exits or reads the environment, and the few blocking file calls (the configuration, the tokenizer section,
//! the result file, the teacher-forced report) are named exceptions at their own definitions. The binary (`main.rs`)
//! parses the command line and prints. `run::run` and `dump::teacher_forced_report` wait on a hand-off for each request,
//! and are called only from the binary's main thread, which only starts requests and waits for them, as the engine's own
//! tests do.

#![cfg_attr(not(test), warn(unreachable_pub))]

pub mod artifact;
pub mod config;
pub mod cpus;
pub mod drift;
pub mod dump;
pub mod error;
pub mod metrics;
pub mod result;
pub mod run;
pub mod score;
pub mod tools;

use std::time::Duration;

use euhedral_inference_runtime::Handoff;

/// The longest a benchmark waits for one hand-off: a request, or the startup. Past it a holder lost its sending end.
const LONGEST_WAIT: Duration = Duration::from_secs(24 * 60 * 60);

/// Waits for `handoff` on the calling thread, which is outside the lattice (the binary's main thread, a test).
///
/// # Panics
///
/// When nothing was sent within a day.
#[allow(
    clippy::expect_used,
    reason = "a bench binary or test with a lost sender has nothing to continue with"
)]
pub fn await_value<T>(handoff: &Handoff<T>) -> T {
    handoff
        .wait(LONGEST_WAIT)
        .expect("a hand-off was never sent: a holder of its sending end was lost")
}
