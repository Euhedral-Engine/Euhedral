//! The generating engine of Flash-Next: one sequence, reached through a mailbox (as the dense engine's owner is).
//!
//! Role: [`FlashEngine`] owns the mailbox of the [`FlashOwner`] over the device's [`DeviceStepper`] and starts
//! requests on it the way the dense engine starts them: inline when the claim is free, else posted to the owner; a
//! request the owner refuses has its listener told. It is the unit the server will hold; nothing dispatches to it yet.

use std::fmt::{self, Debug, Formatter};
use std::mem;
use std::sync::Arc;
use std::time::Duration;

use euhedral_data_structures::queues::MpscQueue;
#[cfg(feature = "test-oracles")]
use euhedral_inference_runtime::Handoff;

use super::FlashError;
use super::device::{DeviceStepper, OwnerAddress};
#[cfg(test)]
use super::generate::Limits;
use super::generate::{FlashOwner, Message, Rejected, Stepper, TaggedRetirement};
use super::prefix_geometry::Slot;
use super::startup::FlashModel;
#[cfg(test)]
use crate::generation::Spawn;
use crate::generation::{
    Address, AdmissionError, CancelHandle, Generation, GenerationRequest, Mailbox, OwnerCloseError,
};

/// Messages a retiring quantum may have queued for the owner at once: one chunk is in flight, so a few suffice.
const INBOX: usize = 16;

fn closed_error() -> AdmissionError {
    AdmissionError::Engine("the engine is closed".to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CloseRefusal {
    Active,
    Deadline,
    OwnerUnavailable,
    ExternalRetirement,
}

impl CloseRefusal {
    pub(super) fn reason(self) -> &'static str {
        match self {
            Self::Active => "a generation is running at shutdown, and its graph reads the model",
            Self::Deadline => "the sequence owner did not release its claim during shutdown",
            Self::OwnerUnavailable => "the sequence owner was unavailable at shutdown",
            Self::ExternalRetirement => "Flash device or disk work has no confirmed retirement",
        }
    }
}

/// The engine's one sequence and the way to start requests on it.
pub struct FlashEngine<S: Stepper = DeviceStepper> {
    mailbox: Arc<Mailbox<FlashOwner<S>>>,
    /// Kept so the retiring quanta's address stays valid as long as the engine.
    _address: Arc<Address<FlashOwner<S>>>,
}

impl<S: Stepper> Debug for FlashEngine<S> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("FlashEngine").finish_non_exhaustive()
    }
}

impl FlashEngine {
    /// Allocates the sequence's device memory and the owner over it. Refuses with the allocation that failed.
    pub fn new(model: &FlashModel) -> Result<FlashEngine, FlashError> {
        Self::with_checkpoint(model, None)
    }

    pub(super) fn with_checkpoint(model: &FlashModel, checkpoint: Option<Slot>) -> Result<FlashEngine, FlashError> {
        let queue = MpscQueue::<Message>::new(INBOX);
        let address = OwnerAddress::new();
        let retirements = MpscQueue::<TaggedRetirement>::new(INBOX);
        let (stepper, limits) = DeviceStepper::new(model, &address, retirements.producer(), None, checkpoint)?;
        let owner = FlashOwner::new(stepper, queue.consumer(), limits).with_retirements(retirements.consumer());
        let mailbox = Arc::new(Mailbox::new(owner, queue.producer(), Generation::spawner(model.core())));
        address.set(&mailbox);
        Ok(FlashEngine {
            mailbox,
            _address: address,
        })
    }
    #[cfg(feature = "test-oracles")]
    pub(super) fn refuse_next_preparation(&self) -> Option<Arc<Handoff<bool>>> {
        self.mailbox
            .try_with(FlashOwner::refuse_next_preparation)
            .ok()
            .flatten()
            .flatten()
    }
}

impl<S: Stepper> FlashEngine<S> {
    /// The engine over `owner`, whose inbox is `queue`'s consumer; `spawn` hands a frame to a worker.
    #[cfg(test)]
    fn over(stepper: S, limits: Limits, queue: &MpscQueue<Message>, spawn: Spawn) -> Self {
        let owner = FlashOwner::new(stepper, queue.consumer(), limits);
        let mailbox = Arc::new(Mailbox::new(owner, queue.producer(), spawn));
        let address = Address::new();
        address.set(&mailbox);
        FlashEngine {
            mailbox,
            _address: address,
        }
    }

    /// Starts `request`. `Ok` means the listener hears the outcome; an `Err` is the refusal, and the listener hears
    /// nothing. With the claim held (a listener calls this from its own callback) the request is posted and this
    /// returns `Ok`; a refusal then reaches the listener as a failed outcome. If no worker takes the owner's turn,
    /// the caller drives it and the listener may be told before `generate` returns.
    pub fn generate(&self, request: GenerationRequest, cancel: CancelHandle) -> Result<(), AdmissionError> {
        self.generate_scoped(request, cancel, None)
    }

    pub(super) fn generate_scoped(
        &self,
        request: GenerationRequest,
        cancel: CancelHandle,
        scope: Option<Arc<()>>,
    ) -> Result<(), AdmissionError> {
        let mut begin = Some((request, cancel, scope));
        let inline = self.mailbox.try_with(|owner| match begin.take() {
            Some((request, cancel, scope)) => owner.begin_scoped(request, cancel, scope),
            None => Ok(()),
        });
        match inline {
            // The first quantum is started: its retirement is posted to the owner and drives the mailbox.
            Ok(Some(started)) => {
                let started = started.map_err(|rejected| rejected.error);
                // A first quantum that could not start leaves its failed outcome with the owner and no retirement is
                // coming: a turn must tell the listener. With no worker to take it, this thread runs it.
                if started.is_ok() && !self.mailbox.nudge() {
                    self.mailbox.drive();
                }
                started
            }
            Ok(None) => Err(closed_error()),
            Err(_) => {
                let Some((request, cancel, scope)) = begin else {
                    return Err(closed_error());
                };
                self.mailbox.defer(move |owner| match owner {
                    Some(owner) => {
                        if let Err(rejected) = owner.begin_scoped(request, cancel, scope) {
                            owner.reject(rejected);
                        }
                        Vec::new()
                    }
                    None => vec![Rejected::new(closed_error(), request.listener).into_finished()],
                });
                Ok(())
            }
        }
    }

    /// Cancels the running request and waits at most `bound` until it ended and its listener was told. `false` when the bound passed.
    pub fn stop(&self, bound: Duration) -> bool {
        self.mailbox.stopping().is_some_and(|idle| idle.wait(bound).is_ok())
    }

    /// Ends the engine's sequence and frees its device memory; `true` when it did. With a request in flight the
    /// sequence stays allocated and running (the engine's mailbox is kept for as long as the process, so the running
    /// graph's memory is not freed under it) and this says so and returns `false`. At most `bound` is waited for the
    /// claim. Drop the engine's stages (the model's) after this, before shutting the model down.
    pub fn close(self, bound: Duration) -> bool {
        match self.close_for_model(bound) {
            Ok(()) => true,
            Err(refusal) => {
                log::error!("{}; the sequence stays allocated", refusal.reason());
                false
            }
        }
    }

    pub(super) fn close_for_model(self, bound: Duration) -> Result<(), CloseRefusal> {
        let refusal = match self.mailbox.close_with_withdrawal(bound) {
            Ok(mut owner) => {
                if owner.drain_external_at_shutdown() {
                    return Ok(());
                }
                mem::forget(owner);
                CloseRefusal::ExternalRetirement
            }
            Err(OwnerCloseError::Active) => CloseRefusal::Active,
            Err(OwnerCloseError::Deadline) => CloseRefusal::Deadline,
            Err(_) => CloseRefusal::OwnerUnavailable,
        };
        mem::forget(self);
        Err(refusal)
    }
}

#[cfg(test)]
mod contract;
#[cfg(test)]
mod tests;
