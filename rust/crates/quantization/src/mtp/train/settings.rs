//! What a run is asked for, and the host arithmetic that follows from it: the windows of a sequence, the shuffle of
//! an epoch and the learning-rate schedule. Nothing here touches a device or a file.

use std::f64::consts::PI;

use thiserror::Error;

use euhedral_inference_runtime::java_random::Random;

/// Rows of draft-head logits computed at a time.
pub const HEAD_ROWS: u32 = 128;
/// The longest sequence of the corpus the key buffers hold (`generate` prompts are at most 4096 tokens, answers its
/// `--max-tokens`).
pub const MAX_POSITIONS: u32 = 16384;
/// The most drafts one lineage unrolls: the statistics of a run keep this many depths.
pub const MOST_DEPTHS: u32 = 16;
/// The seed of epoch 0's shuffle; epoch `n` takes `SHUFFLE_SEED + n`.
const SHUFFLE_SEED: i64 = 20_261_019;
/// The rate the schedule decays to, as a share of the set rate.
const RATE_FLOOR: f64 = 0.1;

/// Why the settings are refused.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SettingsError {
    #[error("{what} {value} is not valid: {rule}")]
    Invalid {
        what: &'static str,
        value: String,
        rule: &'static str,
    },
}

fn invalid(what: &'static str, value: impl ToString, rule: &'static str) -> SettingsError {
    SettingsError::Invalid {
        what,
        value: value.to_string(),
        rule,
    }
}

/// The settings of a run, without its paths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The drafts unrolled.
    pub depths: u32,
    /// The lineages of a window.
    pub rows: u32,
    /// The keys a window attends, at least `rows`.
    pub keys: u32,
    /// The trained lineages between two updates.
    pub tokens: u32,
    pub epochs: u32,
    pub projection_rate: f32,
    pub norm_rate: f32,
    /// The updates of the linear warm-up.
    pub warmup: u32,
    /// Every `holdout`-th sequence is held out.
    pub holdout: u32,
    /// An evaluation follows every this many updates; 0 evaluates only before and after training.
    pub evaluate_every: u32,
    /// The most sequences of the corpus to read; 0 reads them all.
    pub limit: usize,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            depths: 4,
            rows: 1024,
            keys: 4096,
            tokens: 16384,
            epochs: 1,
            projection_rate: 2e-5,
            norm_rate: 2e-5,
            warmup: 10,
            holdout: 50,
            evaluate_every: 50,
            limit: 0,
        }
    }
}

impl Settings {
    /// Refuses a setting the run cannot work with, such as a held-out set of none, depths past its statistics or no
    /// epochs.
    pub fn check(&self) -> Result<(), SettingsError> {
        if !(1..=MOST_DEPTHS).contains(&self.depths) {
            return Err(invalid("--depths", self.depths, "1 to 16 drafts"));
        }
        if self.rows < 1 {
            return Err(invalid("--rows", self.rows, "at least 1"));
        }
        if self.keys < self.rows || self.keys > MAX_POSITIONS {
            return Err(invalid("--keys", self.keys, "at least --rows and at most 16384"));
        }
        if self.tokens < 1 {
            return Err(invalid("--tokens", self.tokens, "at least 1"));
        }
        if self.epochs < 1 {
            return Err(invalid("--epochs", self.epochs, "at least 1"));
        }
        if self.holdout < 1 {
            return Err(invalid(
                "--holdout",
                self.holdout,
                "at least 1: an evaluation needs held-out sequences",
            ));
        }
        for (what, rate) in [
            ("--projection-rate", self.projection_rate),
            ("--norm-rate", self.norm_rate),
        ] {
            if !rate.is_finite() || rate <= 0.0 {
                return Err(invalid(what, rate, "a positive number"));
            }
        }
        Ok(())
    }

    /// Whether sequence `index` of the corpus is held out.
    pub fn held_out(&self, index: usize) -> bool {
        index.is_multiple_of(self.holdout as usize)
    }
}

/// One window of a sequence: lineages `[a, a + count)`, keys from `first_key`, and whether any of its drafts has a
/// label.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub a: u32,
    pub count: u32,
    pub first_key: u32,
    pub labelled: bool,
}

/// The windows of a sequence of `length` tokens whose first `prompt` are its prompt, in order. A sequence of fewer than
/// two tokens has none.
pub fn windows(length: u32, prompt: u32, settings: &Settings) -> Vec<Window> {
    let lineages = length.saturating_sub(1);
    let rows = settings.rows;
    let mut out = Vec::new();
    let mut a = 0;
    while a < lineages {
        let count = rows.min(lineages - a);
        let end = a + count;
        // The last lineage's last draft targets token `end + depths`; it is labelled when that is an answer token.
        out.push(Window {
            a,
            count,
            first_key: end.saturating_sub(settings.keys),
            labelled: end + settings.depths >= prompt,
        });
        a = end;
    }
    out
}

/// The training sequences in the order of `epoch`: a Fisher-Yates shuffle over a `java.util.Random`-compatible
/// generator, so that an epoch's order follows from its number.
pub fn shuffled(training: &[usize], epoch: u32) -> Vec<usize> {
    let mut order = training.to_vec();
    let mut random = Random::new(SHUFFLE_SEED + i64::from(epoch));
    for i in (1..order.len()).rev() {
        let bound = i32::try_from(i + 1).unwrap_or(i32::MAX);
        let j = random.next_int_bounded(bound).unwrap_or(0) as usize;
        order.swap(i, j);
    }
    order
}

/// The updates one epoch is expected to make: its answer-bearing lineages over `tokens`, at least 1. `lengths` are the
/// `(length, prompt)` of the training sequences.
pub fn expected_steps(lengths: impl Iterator<Item = (u64, u64)>, tokens: u32) -> u64 {
    let lineages: u64 = lengths
        .map(|(length, prompt)| length.saturating_sub(1).saturating_sub(prompt))
        .sum();
    (lineages / u64::from(tokens)).max(1)
}

/// The projection and norm rates of update `step` (from 1): a linear warm-up, then a cosine decay to a tenth.
/// `expected` is [`expected_steps`].
pub fn rates(settings: &Settings, step: u32, expected: u64) -> (f32, f32) {
    let total = (f64::from(settings.epochs) * expected as f64).max(1.0);
    let scale = if step <= settings.warmup {
        f64::from(step) / f64::from(settings.warmup)
    } else {
        let progress = (f64::from(step - settings.warmup) / total).min(1.0);
        RATE_FLOOR + (1.0 - RATE_FLOOR) * 0.5 * (1.0 + (PI * progress).cos())
    };
    (
        (f64::from(settings.projection_rate) * scale) as f32,
        (f64::from(settings.norm_rate) * scale) as f32,
    )
}

#[cfg(test)]
#[path = "../../../tests/unit/mtp/train/settings.rs"]
mod tests;
