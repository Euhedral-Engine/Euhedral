//! The host's part of a sampled request: the frames that select tokens from logits rows, and the bookkeeping that
//! tells the owner which selections it is waiting for.
//!
//! A sampled quantum copies its logits rows to pinned memory inside its graph. When the quantum has retired the owner
//! publishes one [`Kind::Sample`] frame for each row, which owns a share of the rows' lease, that row's sampler and the
//! step and position it selects for. The frames of a quantum are independent and run side by side: each runs
//! [`TokenSampler::select_bf16`], lets go of its share of the lease, and posts its answer to the owner. The owner joins
//! the answers ([`SampledRows`]) and admits nothing until all have arrived: the tokens decide what comes next. A frame
//! that is dropped without running, or whose selection panics, still posts, with an error, so the request ends and never
//! waits for a selection that will not come.

use std::mem;
use std::ops::{Deref, DerefMut};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;

use super::constraint::{ConstraintError, TokenConstraint};
use crate::frames::{Kind, Task, step};
use crate::stages::sampling::RowReadbackLease;
use euhedral_inference_model::sampling::{TokenFilter, TokenSampler};

/// The logits row a [`Sample`] frame selects from.
pub(crate) trait Row: Send {
    /// The row's BF16 bytes, exactly the vocabulary wide; `None` when there is no such row.
    fn bytes(&self) -> Option<&[u8]>;
}

/// One row of a readback that the frames of a quantum share: the readback goes back to its pool when the last frame
/// has let go of its row.
pub(crate) struct LeasedRow {
    lease: Arc<RowReadbackLease>,
    index: usize,
}

impl LeasedRow {
    pub(crate) fn new(lease: Arc<RowReadbackLease>, index: usize) -> LeasedRow {
        LeasedRow { lease, index }
    }
}

impl Row for LeasedRow {
    fn bytes(&self) -> Option<&[u8]> {
        self.lease.readback().row(self.index)
    }
}

/// What the frame tells the owner.
pub(crate) struct Sampled {
    /// The selection the answer is for.
    pub(crate) step: u64,
    /// The token and the sampler, which the request keeps for its next selection, or why there is no token.
    pub(crate) result: Result<(u32, Box<TokenSampler>), String>,
    /// The request's constraint, which has accepted the token, when the request has one and the selection succeeded.
    pub(crate) constraint: Option<Guarded>,
}

/// What the preparation of a constraint's next mask tells the owner.
pub(crate) struct Prepared {
    /// The preparation the answer is for.
    pub(crate) step: u64,
    /// The constraint, ready to select from, or why it is not.
    pub(crate) result: Result<Guarded, String>,
}

/// A constraint on its way through the request's frames and the owner. Its `Drop` may panic (it is a caller's code), and
/// a drop on the owner's turn would unwind past the request's end and lose the outcome: it is let go of inside
/// `catch_unwind`, wherever the constraint ends up.
pub(crate) struct Guarded(Box<dyn TokenConstraint>);

/// What takes the place of a constraint that was let go of.
struct Gone;

impl TokenFilter for Gone {
    fn allows(&self, _id: u32) -> bool {
        false
    }
}

impl TokenConstraint for Gone {
    fn accept(&mut self, _id: u32) -> Result<(), ConstraintError> {
        Ok(())
    }
}

impl Guarded {
    pub(crate) fn new(constraint: Box<dyn TokenConstraint>) -> Guarded {
        Guarded(constraint)
    }
}

impl Deref for Guarded {
    type Target = dyn TokenConstraint;

    fn deref(&self) -> &(dyn TokenConstraint + 'static) {
        &*self.0
    }
}

impl DerefMut for Guarded {
    fn deref_mut(&mut self) -> &mut (dyn TokenConstraint + 'static) {
        &mut *self.0
    }
}

impl Drop for Guarded {
    fn drop(&mut self) {
        let inner = mem::replace(&mut self.0, Box::new(Gone));
        let _ = panic::catch_unwind(AssertUnwindSafe(move || drop(inner)));
    }
}

/// The selections of one quantum that are waiting for their frames: `count` of them, numbered from `first`.
#[derive(Debug, Default)]
pub(crate) struct Pending {
    first: u64,
    answered: Vec<bool>,
    outstanding: usize,
}

impl Pending {
    /// Starts the selections numbered `first` to `first + count`, which the owner draws from a counter that never
    /// restarts. One quantum's at a time: a request keeps one quantum in flight.
    pub(crate) fn begin(&mut self, first: u64, count: usize) {
        self.first = first;
        self.answered.clear();
        self.answered.resize(count, false);
        self.outstanding = count;
    }

    /// The row of selection `step` if it is one awaited, which it then no longer is. Any other step, and an answer that
    /// comes twice, is stale.
    pub(crate) fn take(&mut self, step: u64) -> Option<usize> {
        let row = usize::try_from(step.checked_sub(self.first)?).ok()?;
        let answered = self.answered.get_mut(row)?;
        if *answered {
            return None;
        }
        *answered = true;
        self.outstanding -= 1;
        Some(row)
    }

    /// Whether a selection is awaited.
    pub(crate) fn waiting(&self) -> bool {
        self.outstanding > 0
    }

    /// Gives up the selections from `row` on, which were never published, so only the published ones are awaited.
    pub(crate) fn abandon_from(&mut self, row: usize) {
        for answered in self.answered.iter_mut().skip(row).filter(|answered| !**answered) {
            *answered = true;
            self.outstanding -= 1;
        }
    }
}

/// What an answer did to the join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answered {
    /// The answer is not for a selection awaited.
    Stale,
    /// Others are awaited.
    Waiting,
    /// This was the last: the rows' tokens are known, or [`SampledRows::failure`] says why not.
    Joined,
}

/// The samplers of a sampled request, one for each row its quanta select from at once, and the join of a quantum's
/// answers. Made once with the request: a selection takes its row's sampler and the answer gives it back.
#[derive(Debug)]
pub(crate) struct SampledRows {
    samplers: Vec<Option<Box<TokenSampler>>>,
    pending: Pending,
    tokens: Vec<u32>,
    failure: Option<String>,
}

impl SampledRows {
    pub(crate) fn new(samplers: Vec<TokenSampler>) -> SampledRows {
        let rows = samplers.len();
        SampledRows {
            samplers: samplers.into_iter().map(|sampler| Some(Box::new(sampler))).collect(),
            pending: Pending::default(),
            tokens: vec![0; rows],
            failure: None,
        }
    }

    /// Starts the selections of `count` rows numbered from `first`; [`SampledRows::sampler`] then gives each row's
    /// sampler. Nothing starts when the request has not got that many samplers at hand.
    pub(crate) fn begin(&mut self, first: u64, count: usize) -> Result<(), String> {
        if count == 0 || count > self.samplers.len() || self.samplers[..count].iter().any(Option::is_none) {
            return Err(format!(
                "the request has no sampler for each of {count} rows ({} in all)",
                self.samplers.len()
            ));
        }
        self.pending.begin(first, count);
        self.failure = None;
        Ok(())
    }

    /// The sampler of `row`, for the frame that selects from it.
    pub(crate) fn sampler(&mut self, row: usize) -> Option<Box<TokenSampler>> {
        self.samplers.get_mut(row)?.take()
    }

    /// Takes in an answer: the token or why there is none, and the row's sampler.
    pub(crate) fn answer(&mut self, sampled: Sampled) -> Answered {
        let Some(row) = self.pending.take(sampled.step) else {
            return Answered::Stale;
        };
        match sampled.result {
            Ok((token, sampler)) => {
                self.tokens[row] = token;
                self.samplers[row] = Some(sampler);
            }
            Err(why) => {
                self.failure.get_or_insert(why);
            }
        }
        if self.pending.waiting() {
            Answered::Waiting
        } else {
            Answered::Joined
        }
    }

    /// Whether answers are awaited.
    pub(crate) fn waiting(&self) -> bool {
        self.pending.waiting()
    }

    /// Ends a quantum whose frames from `row` on could not be published, saying `why`: the frames published answer, and
    /// the join then reports the failure. Whether any answer is still awaited.
    pub(crate) fn abandon_from(&mut self, row: usize, why: String) -> bool {
        self.pending.abandon_from(row);
        self.failure.get_or_insert(why);
        self.pending.waiting()
    }

    /// Why a selection of the quantum failed, when one did.
    pub(crate) fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    /// The tokens of the rows, in order, once joined; the first of them for a quantum that selects one.
    pub(crate) fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The tokens, to read while the owner changes the request; [`SampledRows::restore`] gives them back.
    pub(crate) fn take_tokens(&mut self) -> Vec<u32> {
        mem::take(&mut self.tokens)
    }

    pub(crate) fn restore(&mut self, tokens: Vec<u32>) {
        self.tokens = tokens;
    }
}

/// What the frame owns, and posts the answer however it ends.
struct Sample<R: Row> {
    step: u64,
    position: u64,
    row: Option<R>,
    sampler: Option<Box<TokenSampler>>,
    constraint: Option<Guarded>,
    post: Option<Box<dyn FnOnce(Sampled) + Send>>,
}

impl<R: Row> Sample<R> {
    fn run(mut self) {
        let (Some(row), Some(mut sampler)) = (self.row.take(), self.sampler.take()) else {
            return;
        };
        let position = self.position;
        let mut constraint = self.constraint.take();
        let selected = panic::catch_unwind(AssertUnwindSafe(|| {
            let bytes = row
                .bytes()
                .ok_or_else(|| "the logits row is not in the readback".to_string())?;
            let filter = constraint.as_deref().map(|constraint| constraint as &dyn TokenFilter);
            let token = sampler
                .select_bf16(bytes, position, filter)
                .map_err(|error| error.to_string())?;
            // The token is committed as soon as it is chosen: the next mask depends on it.
            if let Some(constraint) = constraint.as_deref_mut() {
                constraint
                    .accept(token)
                    .map_err(|error| format!("the constraint refused token {token}: {error}"))?;
            }
            Ok(token)
        }))
        .unwrap_or_else(|_| {
            Err(if constraint.is_some() {
                "the constraint or the sampler panicked"
            } else {
                "the sampler panicked"
            }
            .to_string())
        });
        // The row goes back to its pool before the owner hears: its next quantum may take it at once.
        drop(row);
        match selected {
            Ok(token) => self.answer(Ok((token, sampler)), constraint),
            Err(why) => {
                drop(constraint);
                self.answer(Err(why), None);
            }
        }
    }

    fn answer(&mut self, result: Result<(u32, Box<TokenSampler>), String>, constraint: Option<Guarded>) {
        if let Some(post) = self.post.take() {
            post(Sampled {
                step: self.step,
                result,
                constraint,
            });
        }
    }
}

impl<R: Row> Drop for Sample<R> {
    fn drop(&mut self) {
        if self.post.is_some() {
            // Dropped before it ran (the lattice ended, or the frame was discarded): the request must still end.
            self.row = None;
            self.sampler = None;
            self.constraint = None;
            self.answer(Err("the selection was dropped before it ran".to_string()), None);
        }
    }
}

/// The frame that selects the token at `position` from `row` with `sampler` and calls `post` with the answer.
pub(crate) fn sample_frame<R: Row + 'static>(
    chain: usize,
    step_number: u64,
    position: u64,
    sampler: Box<TokenSampler>,
    constraint: Option<Guarded>,
    row: R,
    post: impl FnOnce(Sampled) + Send + 'static,
) -> Task {
    let sample = Sample {
        step: step_number,
        position,
        row: Some(row),
        sampler: Some(sampler),
        constraint,
        post: Some(Box::new(post)),
    };
    step(Kind::Sample, chain, move || sample.run())
}

/// What the frame that prepares a constraint owns, and posts the answer however it ends.
struct Prepare {
    step: u64,
    constraint: Option<Guarded>,
    post: Option<Box<dyn FnOnce(Prepared) + Send>>,
}

impl Prepare {
    fn run(mut self) {
        let Some(mut constraint) = self.constraint.take() else {
            return;
        };
        let prepared = panic::catch_unwind(AssertUnwindSafe(|| constraint.prepare()));
        match prepared {
            Ok(Ok(())) => self.answer(Ok(constraint)),
            Ok(Err(error)) => {
                drop(constraint);
                self.answer(Err(format!("preparing the constraint: {error}")));
            }
            Err(_) => {
                drop(constraint);
                self.answer(Err("the constraint panicked while preparing".to_string()));
            }
        }
    }

    fn answer(&mut self, result: Result<Guarded, String>) {
        if let Some(post) = self.post.take() {
            post(Prepared {
                step: self.step,
                result,
            });
        }
    }
}

impl Drop for Prepare {
    fn drop(&mut self) {
        if self.post.is_some() {
            // Dropped before it ran: the request must still end.
            self.constraint = None;
            self.answer(Err("the preparation was dropped before it ran".to_string()));
        }
    }
}

/// The frame that prepares `constraint` for the next selection and calls `post` with it, or with why it is not ready.
pub(crate) fn prepare_frame(
    chain: usize,
    step_number: u64,
    constraint: Guarded,
    post: impl FnOnce(Prepared) + Send + 'static,
) -> Task {
    let prepare = Prepare {
        step: step_number,
        constraint: Some(constraint),
        post: Some(Box::new(post)),
    };
    step(Kind::Prepare, chain, move || prepare.run())
}

#[cfg(test)]
#[path = "../../tests/unit/generation/sampled.rs"]
mod tests;
