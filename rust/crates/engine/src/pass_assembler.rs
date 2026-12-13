//! Forms passes from the ready steps of concurrent sequences.
//!
//! The assembler is plain state confined to the frame that owns the workspace: every event is applied by that frame
//! and nothing waits. Rule: no pass forms while one is in flight, nor while a member of the last retired pass has not
//! reported (offered its next step or left). A pass then takes the pending offers in arrival order, up to `max_rows`
//! rows and `max_parts` offers; a step over `max_rows` forms a pass of its own.
//!
//! The owner drives it: after every event, including a refused [`offer`](PassAssembler::offer) (a step of no rows
//! releases its sequence's wait), and after [`leave`](PassAssembler::leave) and [`retired`](PassAssembler::retired),
//! it calls [`next_pass`](PassAssembler::next_pass), runs what it returns, and tells the assembler how many
//! retirements that pass will report with [`admitted`](PassAssembler::admitted). [`withdraw`](PassAssembler::withdraw)
//! only shrinks the pending offers and never releases a pass.
//!
//! Obligations of the owner:
//! - Between `next_pass` and `admitted` it must always call `admitted`; a run that failed or was abandoned is
//!   `admitted(0)`, after which it asks for the next pass at once. Otherwise `next_pass` returns `None` forever.
//! - The count must be the number of retirements the pass really owes. A run that fails after `admitted` must still
//!   call `retired` for every retirement it owes.
//! - The caps given to `new` must be non-zero: validate the settings first, since `new` panics otherwise.

use std::collections::{HashSet, VecDeque};
use std::error::Error;
use std::fmt;

pub use euhedral_inference_model::state::SequenceId;

/// What the passes did, as numbers: each pass counts once, however many sequences it holds. A pass is one quantum, so
/// `passes` is the count of quanta, `segments` the sequences' parts they held and `batched` the quanta that held more
/// than one part. Only the steps offered to the
/// assembler (the verifications) are counted here, as one total: the other kinds are admitted directly and are not
/// counted, and the disk and staging byte counts are not kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassStatistics {
    /// Passes started (quanta).
    pub passes: u64,
    /// Rows the passes held.
    pub rows: u64,
    /// Sequences' parts the passes held (a pass of one has one).
    pub segments: u64,
    /// Passes that held more than one part.
    pub batched: u64,
}

/// A ready step offered for a pass.
pub trait PassOffer {
    /// The sequence the step belongs to.
    fn sequence(&self) -> SequenceId;
    /// The rows the step occupies in a pass.
    fn rows(&self) -> usize;
    /// The class of passes the step can join: only steps of one class share a pass.
    fn class(&self) -> u64 {
        0
    }
}

/// An offer refused before it was queued: nothing of it remains in the assembler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The step has no rows. It still counts as its sequence's report.
    NoRows,
    /// The sequence already has a pending step.
    Duplicate,
}

impl fmt::Display for Refusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::NoRows => "a step of no rows",
            Self::Duplicate => "a sequence already has a pending step",
        })
    }
}

impl Error for Refusal {}

/// A call made in a state where it has no meaning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Misuse {
    /// [`PassAssembler::retired`] with no retirement owed.
    NothingInFlight,
    /// [`PassAssembler::admitted`] with no pass handed out and unreported.
    NoPassForming,
}

impl fmt::Display for Misuse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::NothingInFlight => "no pass is in flight",
            Self::NoPassForming => "no pass was handed out awaiting its retirement count",
        })
    }
}

impl Error for Misuse {}

/// Forms passes from offers.
#[derive(Debug)]
pub struct PassAssembler<O> {
    max_rows: usize,
    max_parts: usize,
    pending: VecDeque<O>,
    pending_sequences: HashSet<SequenceId>,
    /// Members of the last retired pass that have not offered or left.
    awaiting: HashSet<SequenceId>,
    /// Members of the pass in flight.
    flight: HashSet<SequenceId>,
    /// Members of the pass in flight that left before it retired.
    departed: HashSet<SequenceId>,
    /// The members of a pass handed out by `next_pass` whose retirement count is not yet known.
    forming: Option<Vec<SequenceId>>,
    in_flight: usize,
}

impl<O: PassOffer> PassAssembler<O> {
    /// An assembler whose passes hold at most `max_rows` rows and `max_parts` offers.
    ///
    /// # Panics
    /// When either cap is zero: a pass needs at least one row and one part.
    pub fn new(max_rows: usize, max_parts: usize) -> Self {
        assert!(
            max_rows >= 1 && max_parts >= 1,
            "a pass needs at least one row and one part"
        );
        Self {
            max_rows,
            max_parts,
            pending: VecDeque::new(),
            pending_sequences: HashSet::new(),
            awaiting: HashSet::new(),
            flight: HashSet::new(),
            departed: HashSet::new(),
            forming: None,
            in_flight: 0,
        }
    }

    /// Queues a ready step, which also counts as its sequence's report. A refused step with no rows is still the
    /// sequence's report, so it never holds the others back.
    ///
    /// # Errors
    /// [`Refusal::NoRows`] for a step of no rows and [`Refusal::Duplicate`] for a sequence that already has a pending
    /// step.
    pub fn offer(&mut self, offer: O) -> Result<(), Refusal> {
        let sequence = offer.sequence();
        if offer.rows() < 1 {
            self.awaiting.remove(&sequence);
            return Err(Refusal::NoRows);
        }
        if !self.pending_sequences.insert(sequence) {
            return Err(Refusal::Duplicate);
        }
        self.awaiting.remove(&sequence);
        self.pending.push_back(offer);
        Ok(())
    }

    /// Releases the wait for a sequence that will not offer again, and returns its pending step, if it has one, so the
    /// owner gets the step back. A member of the pass in flight is recorded as departed so that its retirement does
    /// not await it.
    pub fn leave(&mut self, sequence: SequenceId) -> Option<O> {
        self.awaiting.remove(&sequence);
        let in_pass = self.flight.contains(&sequence) || self.forming.as_ref().is_some_and(|f| f.contains(&sequence));
        if in_pass {
            self.departed.insert(sequence);
        }
        if !self.pending_sequences.remove(&sequence) {
            return None;
        }
        let at = self.pending.iter().position(|offer| offer.sequence() == sequence)?;
        self.pending.remove(at)
    }

    /// Retires one quantum of the pass in flight. Its members must report before the next pass forms, unless they
    /// already offered or left.
    ///
    /// # Errors
    /// [`Misuse::NothingInFlight`] when no retirement is owed.
    pub fn retired(&mut self, members: &[SequenceId]) -> Result<(), Misuse> {
        if self.in_flight == 0 {
            return Err(Misuse::NothingInFlight);
        }
        self.in_flight -= 1;
        for member in members {
            self.flight.remove(member);
            if !self.departed.remove(member) && !self.pending_sequences.contains(member) {
                self.awaiting.insert(*member);
            }
        }
        if self.in_flight == 0 {
            self.flight.clear();
            self.departed.clear();
        }
        Ok(())
    }

    /// Removes the pending offers `selected` accepts, in arrival order. Each is removed as it is chosen, so the state
    /// stays consistent if `selected` panics.
    pub fn withdraw(&mut self, mut selected: impl FnMut(&O) -> bool) -> Vec<O> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < self.pending.len() {
            if selected(&self.pending[at]) {
                if let Some(offer) = self.pending.remove(at) {
                    self.pending_sequences.remove(&offer.sequence());
                    out.push(offer);
                }
            } else {
                at += 1;
            }
        }
        out
    }

    /// Forms the next pass, if the rule allows one: none while a pass is in flight or its count is outstanding, none
    /// while a member of the last retired pass has yet to report. The caller runs the pass and then calls
    /// [`admitted`](Self::admitted).
    pub fn next_pass(&mut self) -> Option<Vec<O>> {
        if self.forming.is_some() || self.in_flight > 0 || self.pending.is_empty() || !self.awaiting.is_empty() {
            return None;
        }
        let class = self.pending.front().map(PassOffer::class)?;
        let mut pass = Vec::new();
        let mut rows = 0usize;
        let mut at = 0;
        while at < self.pending.len() {
            let next = &self.pending[at];
            if next.class() != class {
                at += 1;
                continue;
            }
            if pass.len() >= self.max_parts || (!pass.is_empty() && rows + next.rows() > self.max_rows) {
                break;
            }
            let Some(next) = self.pending.remove(at) else { break };
            rows += next.rows();
            self.pending_sequences.remove(&next.sequence());
            pass.push(next);
        }
        self.forming = Some(pass.iter().map(PassOffer::sequence).collect());
        Some(pass)
    }

    /// Records that the pass last handed out admitted work that will report `retirements` retirements (one per
    /// quantum). With none, nothing retires to wake the offers behind it: ask for the next pass at once.
    ///
    /// # Errors
    /// [`Misuse::NoPassForming`] when no pass awaits its count.
    pub fn admitted(&mut self, retirements: usize) -> Result<(), Misuse> {
        let members = self.forming.take().ok_or(Misuse::NoPassForming)?;
        if retirements > 0 {
            self.in_flight += retirements;
            self.flight.extend(members);
        } else {
            for member in members {
                self.departed.remove(&member);
            }
        }
        Ok(())
    }

    /// Whether `sequence` has an offer waiting for a pass.
    pub fn has_pending(&self, sequence: SequenceId) -> bool {
        self.pending_sequences.contains(&sequence)
    }

    /// The number of offers waiting for a pass.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// The number of members of the last retired pass yet to report.
    pub fn awaiting(&self) -> usize {
        self.awaiting.len()
    }

    /// The number of retirements the passes in flight still owe.
    pub fn in_flight(&self) -> usize {
        self.in_flight
    }
}

#[cfg(test)]
#[path = "../tests/unit/pass_assembler.rs"]
mod tests;
