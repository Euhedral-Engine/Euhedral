//! Which quantum of a prompt chunk carries a checkpoint, and what a restore sets the speculative state to. Pure
//! functions of the request's draft kind and step.

use super::mtp::Speculating;
use super::source::Step;
use crate::prefix::Speculation as CheckpointKind;

/// How a request drafts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DraftKind {
    /// Does not speculate.
    Plain,
    /// Speculates on the MTP route without drafting.
    Idle,
    /// Drafts with the MTP layer.
    Mtp,
    /// Speculates on the DFlash2 route; `drafting` tells whether it drafts.
    Dflash2 { drafting: bool },
}

impl DraftKind {
    /// The kind of draft state the request's checkpoints hold beside the base state; `None` when it does not draft.
    pub(super) fn caching(self) -> Option<CheckpointKind> {
        match self {
            DraftKind::Mtp => Some(CheckpointKind::Mtp),
            DraftKind::Dflash2 { drafting: true } => Some(CheckpointKind::Dflash2),
            DraftKind::Plain | DraftKind::Idle | DraftKind::Dflash2 { drafting: false } => None,
        }
    }

    /// Whether the checkpoints hold the draft's state.
    fn drafting(self) -> bool {
        self.caching().is_some()
    }
}

/// The kind of the request whose speculative state is `state`, `None` for a request that does not speculate.
pub(super) fn kind_of(state: Option<&Speculating>) -> DraftKind {
    state.map_or(DraftKind::Plain, Speculating::draft_kind)
}

/// The quantum of a prompt chunk that carries the checkpoint at its end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Carrier {
    /// The base prefill.
    Prefill,
    /// The draft update (the MTP catch-up or the DFlash2 context update).
    DraftUpdate,
    /// No quantum.
    Nothing,
}

/// The carrier of a prompt chunk; `last` is whether it ends the prompt.
pub(super) fn carrier(kind: DraftKind, last: bool) -> Carrier {
    match (kind, last) {
        (DraftKind::Plain, _) => Carrier::Prefill,
        (_, true) => Carrier::Nothing,
        (kind, false) if kind.drafting() => Carrier::DraftUpdate,
        (_, false) => Carrier::Prefill,
    }
}

/// Whether `step` of a request of `kind` carries the checkpoint at its end: a prompt chunk whose carrier is the
/// prefill.
pub(super) fn prefill_carries(kind: DraftKind, step: Step) -> bool {
    match step {
        Step::Prefill { last, .. } => carrier(kind, last) == Carrier::Prefill,
        _ => false,
    }
}

/// Whether an MTP catch-up captures: the checkpoint is `wanted` and the catch-up is not the re-pairing of a restore
/// (`resuming`).
pub(super) fn catch_up_captures(wanted: bool, resuming: bool) -> bool {
    wanted && !resuming
}

/// What a restore sets the speculative state to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Resume {
    /// Nothing.
    Nothing,
    /// The MTP cache is restored; `whole` when its last row is paired with the prompt's token.
    Mtp { whole: bool },
    /// The DFlash2 drafter's context resumes at the position.
    Drafter,
}

/// The state a restore leaves: `paired` is the token the checkpoint's last row was paired with, `token` the prompt's
/// token at the checkpoint's position.
pub(super) fn resume(kind: DraftKind, paired: Option<u32>, token: Option<u32>) -> Resume {
    match kind {
        DraftKind::Plain | DraftKind::Idle => Resume::Nothing,
        DraftKind::Mtp => Resume::Mtp {
            whole: paired.is_some() && token == paired,
        },
        DraftKind::Dflash2 { .. } => Resume::Drafter,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/generation/prefix_plan.rs"]
mod tests;
