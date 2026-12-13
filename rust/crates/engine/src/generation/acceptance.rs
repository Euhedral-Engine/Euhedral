//! Exact-match acceptance of one speculative verification (`SpeculativeAcceptance`, `docs/speculation/MTP_CONTRACT.md`
//! section 4).
//!
//! The verified rows are `[t0, d1 .. dn]`: the last committed token, then the drafts. Row `j`'s selected token `g_j` is
//! the model's next token after rows `0..=j`, and a draft is accepted while `d_{j+1} == g_j`. The outputs are the
//! accepted drafts followed by the first `g` that no draft matched, which is exactly the tokens ordinary decode
//! produces. They are cut after the first end-of-generation token and at the budget.
//!
//! One function, [`accept_tokens`], resolves a greedy verification (whose keys [`accept`] maps to tokens) and a sampled
//! one (whose rows the host selected).
//!
//! The rows the step commits equal the output count: row 0 carries `t0` and rows `1..count` the first `count - 1`
//! outputs, which one-row decode would have fed. The last output (the next `t0`, or the end token) is not fed yet.

use crate::stages::sampling::token_of;

/// How a verification resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepted {
    /// Tokens the step commits to the output, and so rows it commits to the cache: the accepted drafts and the
    /// verifier's token, cut after the first end token and at the budget.
    pub count: usize,
    /// The index of the end token among the outputs when the cut fell on one (always `count - 1`).
    pub eos_at: Option<usize>,
    /// Drafts the verifier confirmed (0 to the number of drafts), before any end-token or budget cut.
    pub accepted_drafts: usize,
    /// The tokens committed, in order (`count` of them).
    pub outputs: Vec<u32>,
    /// Whether the verifier selected no token where the step needed one (every logit of the row was NaN or negative
    /// infinity): the outputs end before it.
    pub unselected: bool,
}

/// Resolves a verification of `drafts` from the argmax key of each verified row (`verified_keys[j]` is row `j`'s, so
/// there is one more key than drafts): `eos` are the ids that end a generation and `budget` caps the outputs. A key that
/// holds no token ends the tokens the rows give, as [`accept_tokens`] reads them.
///
/// # Panics
///
/// If `verified_keys` is not one longer than `drafts`, or `budget` is 0 (a step is admitted only while tokens are
/// wanted).
pub fn accept(drafts: &[u32], verified_keys: &[u64], eos: &[u32], budget: u32) -> Accepted {
    assert_eq!(
        verified_keys.len(),
        drafts.len() + 1,
        "one verified key per row: the current token and each draft"
    );
    assert!(budget > 0, "a step is admitted while tokens are wanted");
    // Row `j` gives its token or none; the rules read no row past the first that gives none.
    resolve(
        drafts,
        |row| verified_keys.get(row).and_then(|key| token_of(*key)),
        eos,
        budget,
    )
}

/// Resolves a verification of `drafts` from the token each verified row selected (`selected[j]` is row `j`'s, the token
/// at the position after the row, however it was selected): `eos` are the ids that end a generation and `budget` caps
/// the outputs. The order of the checks is the one ordinary decode has: the drafts that match, the verifier's own token,
/// the budget, then the first end token.
///
/// `selected` holds a token for each row up to the first that selected none (every logit NaN or negative infinity), so
/// it is at most one longer than `drafts`.
///
/// # Panics
///
/// If `selected` is more than one longer than `drafts`, or `budget` is 0 (a step is admitted only while tokens are
/// wanted).
pub fn accept_tokens(drafts: &[u32], selected: &[u32], eos: &[u32], budget: u32) -> Accepted {
    assert!(
        selected.len() <= drafts.len() + 1,
        "at most one selected token per row: the current token and each draft"
    );
    assert!(budget > 0, "a step is admitted while tokens are wanted");
    resolve(drafts, |row| selected.get(row).copied(), eos, budget)
}

/// The rules of [`accept_tokens`], reading the token of row `j` as `selected(j)`, which is none from the first row that
/// selected no token on.
fn resolve(drafts: &[u32], selected: impl Fn(usize) -> Option<u32>, eos: &[u32], budget: u32) -> Accepted {
    let mut accepted = 0;
    while accepted < drafts.len() && selected(accepted) == Some(drafts[accepted]) {
        accepted += 1;
    }
    let mut outputs: Vec<u32> = drafts[..accepted].to_vec();
    let unselected = match selected(accepted) {
        Some(token) => {
            outputs.push(token);
            false
        }
        None => true,
    };
    outputs.truncate(budget as usize);
    let mut eos_at = None;
    if let Some(at) = outputs.iter().position(|token| eos.contains(token)) {
        outputs.truncate(at + 1);
        eos_at = Some(at);
    }
    // A verifier row with no token ends the outputs only when nothing cut them before it.
    let unselected = unselected && outputs.len() == accepted && eos_at.is_none() && accepted < budget as usize;
    Accepted {
        count: outputs.len(),
        eos_at,
        accepted_drafts: accepted,
        outputs,
        unselected,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/generation/acceptance.rs"]
mod tests;
