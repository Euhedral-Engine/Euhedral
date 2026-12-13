//! The evaluation library: the teacher-forced runs of an artifact on the engine, and what is computed from their
//! logits rows.
//!
//! - [`generate`]: the run that answers chat prompts with the artifact and appends each answer, with the hidden of every
//!   row it ran, to the MTP drafter's training corpus.
//! - [`owned`]: the host runtime a command owns, and its graceful-then-forced close.
//! - [`reference`]: the writer of a reference logits file from a model's teacher-forced logits.
//! - [`rows`]: the work on the logits rows of one teacher-forced run, as frames of the `host` runtime.
//! - [`score`]: a candidate artifact scored against a reference: its logits reduced on the device to a KL divergence and a
//!   negative log likelihood per position.

#![cfg_attr(not(test), warn(unreachable_pub))]

mod frames;
pub mod generate;
pub mod owned;
pub mod reference;
pub mod rows;
pub mod score;
