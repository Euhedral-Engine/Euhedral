//! How many tokens an MTP step drafts before its verification (`DraftLength`, `docs/speculation/MTP_DRAFT_CONFIDENCE.md`):
//! at least `least`, at most `most`, and past `least` in blocks of `step` drafts, each block only while the running sum
//! of the drafts' log-probabilities under the draft head is at or above `threshold`. The verification checks every
//! draft, so the output is greedy decode's whatever the length; the length only decides how many tokens one
//! verification can commit.

use thiserror::Error;

/// Most tokens a step drafts.
pub const MAX_DRAFTS: usize = 16;

/// A draft length that breaks the rules of [`DraftLength::new`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum DraftLengthError {
    #[error("draft length must satisfy 1 <= least <= most <= {MAX_DRAFTS}, not {least}..{most}")]
    Bounds { least: usize, most: usize },
    #[error("step must be positive")]
    Step,
    #[error("threshold must be a number")]
    Threshold,
}

/// How many tokens an MTP step drafts.
///
/// The engine runs the fixed length of the artifact's depth ([`DraftLength::fixed`]), which its chained step admits
/// whole. A gated length (`least < most`) needs the host between the drafts and the draft head's log-probabilities;
/// it is not wired into the engine yet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftLength {
    least: usize,
    most: usize,
    step: usize,
    threshold: f32,
}

impl DraftLength {
    /// A length of `least` to `most` drafts, past `least` in blocks of `step`, while the summed log-probability is at
    /// least `threshold`.
    pub fn new(least: usize, most: usize, step: usize, threshold: f32) -> Result<DraftLength, DraftLengthError> {
        if least < 1 || most < least || most > MAX_DRAFTS {
            return Err(DraftLengthError::Bounds { least, most });
        }
        if step < 1 {
            return Err(DraftLengthError::Step);
        }
        if threshold.is_nan() {
            return Err(DraftLengthError::Threshold);
        }
        Ok(DraftLength {
            least,
            most,
            step,
            threshold,
        })
    }

    /// Exactly `drafts` drafts per step. `drafts` must be 1 to [`MAX_DRAFTS`].
    pub fn fixed(drafts: usize) -> Result<DraftLength, DraftLengthError> {
        DraftLength::new(drafts, drafts, 1, f32::NEG_INFINITY)
    }

    pub fn least(&self) -> usize {
        self.least
    }

    pub fn most(&self) -> usize {
        self.most
    }

    /// Whether the length depends on the drafts' log-probabilities.
    pub fn gated(&self) -> bool {
        self.least < self.most
    }

    /// Whether a step that has drafted `drafted` tokens whose log-probabilities sum to `log_probability` drafts
    /// another. The sum is checked at `least` and at every block boundary after it; a sum that is not a number (an
    /// unscored draft) stops the step there.
    pub fn continues(&self, drafted: usize, log_probability: f64) -> bool {
        if drafted >= self.most {
            return false;
        }
        if drafted < self.least || !(drafted - self.least).is_multiple_of(self.step) {
            return true;
        }
        log_probability >= f64::from(self.threshold)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/generation/draft_length.rs"]
mod tests;
