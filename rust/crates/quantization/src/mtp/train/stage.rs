//! What a window's device inputs and the host's checks are, from the sequence's tokens and the base model's choices:
//! the input token of every draft, the draft-head row each draft is trained towards, and the row it is checked against.

use super::progress::{NO_TARGET, OUTSIDE_HEAD};
use super::settings::Window;

/// One sequence of the corpus.
#[derive(Clone, Copy, Debug)]
pub struct Sequence<'a> {
    /// Its tokens, the prompt's and the answer's.
    pub tokens: &'a [i32],
    /// The base model's greedy choice at each position.
    pub labels: &'a [i32],
    /// How many of the tokens are the prompt.
    pub prompt: usize,
}

/// A window's inputs, each depth-major `[depths][count]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Staged {
    /// The input token of each draft: the token at the draft's position plus its depth, 0 past the sequence.
    pub ids: Vec<i32>,
    /// The draft-head row of the base model's choice at the draft's target, -1 where the target is not an answer token or
    /// is outside the head: the rows the device trains towards.
    pub labels: Vec<i32>,
    /// The row each draft is checked against: the labels when training, the text's own tokens (what a verification of a
    /// sampled answer accepts) when `evaluation`; [`NO_TARGET`] for a prompt token or a position past the sequence,
    /// [`OUTSIDE_HEAD`] for an answer token outside the head (a draft it rejects).
    pub checked: Vec<i32>,
}

/// The row of `token` in the draft head, or -1 outside it.
fn head_row(row_of_token: &[i32], token: i32) -> i32 {
    usize::try_from(token)
        .ok()
        .and_then(|token| row_of_token.get(token).copied())
        .unwrap_or(-1)
}

/// Stages `window` of `sequence` for `depths` drafts. `row_of_token` maps a token to its row of the draft head, -1 for a
/// token the head does not hold.
pub fn stage(sequence: &Sequence<'_>, window: &Window, depths: u32, row_of_token: &[i32], evaluation: bool) -> Staged {
    let (count, length) = (window.count as usize, sequence.tokens.len());
    let size = depths as usize * count;
    let mut staged = Staged {
        ids: Vec::with_capacity(size),
        labels: Vec::with_capacity(size),
        checked: Vec::with_capacity(size),
    };
    for k in 1..=depths as usize {
        for r in 0..count {
            let position = window.a as usize + r;
            let (input, target) = (position + k, position + k + 1);
            staged.ids.push(if input < length { sequence.tokens[input] } else { 0 });
            let answer = target < length && target >= sequence.prompt;
            let label_row = if answer {
                head_row(row_of_token, sequence.labels[target])
            } else {
                -1
            };
            staged.labels.push(label_row);
            let row = match (answer, evaluation) {
                (false, _) => NO_TARGET,
                (true, true) => head_row(row_of_token, sequence.tokens[target]),
                (true, false) => label_row,
            };
            staged.checked.push(if answer && row < 0 { OUTSIDE_HEAD } else { row });
        }
    }
    staged
}

#[cfg(test)]
#[path = "../../../tests/unit/mtp/train/stage.rs"]
mod tests;
