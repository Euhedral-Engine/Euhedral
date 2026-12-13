//! What a request may ask of the tokens it selects: a constraint that says which tokens may be chosen at each step.
//!
//! The constraint moves with the request's frames, never shared: the frame that prepares the next step's mask owns it,
//! then the frame that selects from the logits row owns it and commits the token it chose, and the owner holds it in
//! between.

use std::fmt::{self, Formatter};

use thiserror::Error;

use euhedral_inference_model::sampling::TokenFilter;

/// Why a constraint could not prepare a step or commit a token.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("{message}")]
pub struct ConstraintError {
    message: String,
}

impl ConstraintError {
    pub fn new(message: impl Into<String>) -> ConstraintError {
        ConstraintError {
            message: message.into(),
        }
    }
}

/// A request-local restriction on which tokens the next selection may choose.
///
/// [`TokenFilter::allows`] (and [`TokenFilter::mask_disallowed`]) answer for the step after the last accepted token and
/// do not change state. A constraint that must compute something to answer does it in [`TokenConstraint::prepare`],
/// which runs while the device computes the logits the filter is then applied to. Both run on a worker, one step after
/// another, and never at once.
pub trait TokenConstraint: TokenFilter + Send {
    /// Computes what `allows` answers from, for the next selection: called once per step, before it.
    fn prepare(&mut self) -> Result<(), ConstraintError> {
        Ok(())
    }

    /// Commits the token the selection chose; an error when the constraint does not allow it.
    fn accept(&mut self, id: u32) -> Result<(), ConstraintError>;
}

/// Output that opens inside the model's think block: free reasoning until the end-of-think token, then an answer that
/// may follow a constraint of its own.
///
/// The reasoning may end at any point, and must once `budget` reasoning tokens were generated. With an answer
/// constraint a terminator cannot end the reasoning, since no answer would exist; the answer constraint decides
/// everything after the end-of-think token. Without one the answer is free.
pub struct ReasoningConstraint {
    end_think: u32,
    eos: Vec<u32>,
    budget: Option<u32>,
    answer: Option<Box<dyn TokenConstraint>>,
    answering: bool,
    reasoning_tokens: u32,
}

impl ReasoningConstraint {
    /// `end_think` is the id that closes the think block, `eos` the generation terminators, `budget` the most reasoning
    /// tokens (`None` leaves them uncapped), `answer` the constraint of what follows (`None` is free).
    pub fn new(
        end_think: u32,
        eos: Vec<u32>,
        budget: Option<u32>,
        answer: Option<Box<dyn TokenConstraint>>,
    ) -> ReasoningConstraint {
        ReasoningConstraint {
            end_think,
            eos,
            budget,
            answer,
            answering: false,
            reasoning_tokens: 0,
        }
    }

    /// Reasoning tokens committed so far, the end-of-think token excluded.
    pub fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }

    fn spent(&self) -> bool {
        self.budget.is_some_and(|budget| self.reasoning_tokens >= budget)
    }
}

impl TokenFilter for ReasoningConstraint {
    fn allows(&self, id: u32) -> bool {
        if self.answering {
            return self.answer.as_ref().is_none_or(|answer| answer.allows(id));
        }
        if id == self.end_think {
            return true;
        }
        if self.spent() {
            return false;
        }
        self.answer.is_none() || !self.eos.contains(&id)
    }

    fn mask_disallowed(&self, row: &mut [f32]) {
        if self.answering {
            if let Some(answer) = &self.answer {
                answer.mask_disallowed(row);
            }
            return;
        }
        if self.spent() {
            for (id, logit) in (0..).zip(row.iter_mut()) {
                if id != self.end_think {
                    *logit = f32::NEG_INFINITY;
                }
            }
            return;
        }
        if self.answer.is_none() {
            return;
        }
        for &id in &self.eos {
            if let Some(logit) = row.get_mut(id as usize) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
}

impl TokenConstraint for ReasoningConstraint {
    fn prepare(&mut self) -> Result<(), ConstraintError> {
        match &mut self.answer {
            Some(answer) if self.answering => answer.prepare(),
            _ => Ok(()),
        }
    }

    fn accept(&mut self, id: u32) -> Result<(), ConstraintError> {
        if !self.allows(id) {
            return Err(ConstraintError::new("token violates the reasoning constraint"));
        }
        if self.answering {
            if let Some(answer) = &mut self.answer {
                answer.accept(id)?;
            }
        } else if id == self.end_think {
            self.answering = true;
        } else {
            self.reasoning_tokens += 1;
        }
        Ok(())
    }
}

impl fmt::Debug for ReasoningConstraint {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReasoningConstraint")
            .field("answering", &self.answering)
            .field("reasoning_tokens", &self.reasoning_tokens)
            .field("budget", &self.budget)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/generation/constraint.rs"]
mod tests;
