//! A started Flash-Next engine as the server holds it: the model on the device, the one sequence over it, and the
//! owner that stops them in the right order.
//!
//! Role: [`FlashRuntime`] is what the dense [`EngineRuntime`](crate::runtime::EngineRuntime) is to the server, for the
//! Flash-Next family: it starts requests, answers what the server reports about the engine, and shuts down. Call
//! sequence: [`start`] (the model's start), [`FlashRuntime::over`] once the model is ready, [`FlashRuntime::generate`]
//! for each request, [`FlashRuntime::shutdown`] last, on the thread that started the engine.

use std::fmt::{self, Debug, Formatter};
use std::mem;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_inference_cuda::{CudaLibrary, PinnedPool};
use euhedral_inference_edrl::ModelFamily;
use euhedral_inference_model::residency::flash::FlashPlan;
#[cfg(feature = "test-oracles")]
use euhedral_inference_runtime::Handoff;

use super::engine::FlashEngine;
use super::prefix_geometry::Counters;
use super::start::family_name;
use super::startup::FlashModel;
use crate::error::EngineError;
use crate::generation::{AdmissionError, CancelHandle, GenerationRequest, Speculation};
use crate::prefix::PrefixCacheStats;
use crate::runtime::{Closing, RuntimeOwner};

const MIB: u64 = 1 << 20;

/// The model and its sequence. The owner of the lattice is not here: it stays with whoever shuts the engine down, so
/// that no last handle ever closes the lattice from a worker.
pub struct FlashRuntime {
    model: FlashModel,
    engine: FlashEngine,
    prefix_lifetime: Option<Arc<Counters>>,
}

/// Authority issued to one trusted Flash server for its current model.
#[derive(Clone, Debug)]
pub struct TrustedFlashPrefix {
    epoch: Weak<Counters>,
    pub(super) server: Arc<()>,
}

impl Debug for FlashRuntime {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("FlashRuntime").finish_non_exhaustive()
    }
}

impl FlashRuntime {
    /// The runtime over a ready `model`, and the `owner` back for its shutdown: allocates the sequence and logs the
    /// startup summary. When the sequence cannot be allocated the model is shut down here (its memory freed) and the
    /// refusal returned.
    pub fn over(mut model: FlashModel, owner: RuntimeOwner) -> Result<(FlashRuntime, RuntimeOwner), EngineError> {
        let checkpoint = model
            .prompt_checkpoint
            .take()
            .map(|plan| plan.allocate(&model.core().library))
            .transpose();
        let mut prefix_lifetime = None;
        let engine = checkpoint.and_then(|checkpoint| {
            prefix_lifetime = checkpoint.as_ref().map(|slot| Arc::clone(&slot.counters));
            FlashEngine::with_checkpoint(&model, checkpoint)
        });
        match engine {
            Ok(engine) => {
                for line in summary(&model) {
                    log::info!("{line}");
                }
                Ok((
                    FlashRuntime {
                        model,
                        engine,
                        prefix_lifetime,
                    },
                    owner,
                ))
            }
            Err(error) => {
                model.shutdown(owner, true);
                Err(EngineError::Runtime(format!("the sequence's device memory: {error}")))
            }
        }
    }

    /// Starts `request` on the one sequence; see [`FlashEngine::generate`].
    pub fn generate(&self, request: GenerationRequest, cancel: CancelHandle) -> Result<(), AdmissionError> {
        if self.model.has_int8_head() && request.speculation != Speculation::Off {
            return Err(AdmissionError::SpeculationUnavailable);
        }
        self.engine.generate(request, cancel)
    }

    /// Issues a distinct authority for each server created over this runtime when its operator enabled sharing.
    pub fn trusted_prefix_scope(&self) -> Option<TrustedFlashPrefix> {
        self.prefix_lifetime.as_ref().map(|epoch| TrustedFlashPrefix {
            epoch: Arc::downgrade(epoch),
            server: Arc::new(()),
        })
    }

    /// Starts a request on behalf of a server that holds live prefix authority for this runtime.
    pub fn generate_with_prefix(
        &self,
        request: GenerationRequest,
        cancel: CancelHandle,
        scope: &TrustedFlashPrefix,
    ) -> Result<(), AdmissionError> {
        if self.model.has_int8_head() && request.speculation != Speculation::Off {
            return Err(AdmissionError::SpeculationUnavailable);
        }
        let allowed = self
            .prefix_lifetime
            .as_ref()
            .is_some_and(|epoch| scope.epoch.ptr_eq(&Arc::downgrade(epoch)));
        self.engine
            .generate_scoped(request, cancel, allowed.then(|| Arc::clone(&scope.server)))
    }

    /// Bounded checkpoint state and counters, present when trusted Flash sharing is enabled.
    pub fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        self.prefix_lifetime.as_ref().map(|counters| counters.snapshot())
    }

    /// Refuses the next ordinary preparation after it has reserved its cache rows, for a device proof.
    #[cfg(feature = "test-oracles")]
    #[doc(hidden)]
    pub fn test_refuse_next_preparation(&self) -> Option<Arc<Handoff<bool>>> {
        self.engine.refuse_next_preparation()
    }

    /// The captured source and restored destination tail slots, after confirmed retirement.
    #[cfg(feature = "test-oracles")]
    #[doc(hidden)]
    pub fn test_checkpoint_tail_slots(&self) -> Option<(u32, u32)> {
        let observed = self.prefix_lifetime.as_ref()?;
        Some((
            observed.captured_tail.load(Ordering::Acquire).checked_sub(1)?,
            observed.restored_tail.load(Ordering::Acquire).checked_sub(1)?,
        ))
    }

    /// The served artifact family.
    pub fn family(&self) -> ModelFamily {
        flash_family(&self.model)
    }

    /// The longest prompt plus completion one request may use.
    pub fn context_tokens(&self) -> usize {
        let positions = usize::try_from(self.model.dimensions.max_position_embeddings).unwrap_or(usize::MAX);
        self.model.plan.max_context_tokens.min(positions)
    }

    /// The model's vocabulary size.
    pub fn vocabulary_size(&self) -> usize {
        usize::try_from(self.model.dimensions.vocab_size).unwrap_or(usize::MAX)
    }

    /// Device bytes the engine allocated and has not freed.
    pub fn allocated_device_bytes(&self) -> u64 {
        self.model.core().teardown.device_bytes.load(Ordering::Acquire)
    }

    /// Weight bytes held in pinned host memory.
    pub fn host_backed_weight_bytes(&self) -> u64 {
        self.model.plan.host.pinned()
    }

    /// The engine's lattice: the server's frames run here.
    pub fn lattice(&self) -> &Arc<ControlPlaneLattice> {
        &self.model.core().lattice
    }

    /// The CUDA library the engine runs on.
    pub fn library(&self) -> &Arc<CudaLibrary> {
        &self.model.core().library
    }

    /// The pinned staging pool.
    pub fn pinned_pool(&self) -> &Arc<PinnedPool> {
        &self.model.core().pool
    }

    /// Stops the engine within `window`, as the dense engine's `shutdown_within` does: cancels the running request,
    /// closes the sequence, closes the lattice through `owner` and frees the model's memory. Every wait ends at the
    /// window; what has not ended by then is forced. Nothing is freed (the device memory stays allocated until the
    /// process exits and the returned error gives the reason and bytes when another handle remains) when a request did not end,
    /// the expert cache's loads did not end, or another handle to the runtime is alive. Call it on the thread that
    /// started the engine.
    pub fn shutdown(runtime: Arc<FlashRuntime>, owner: RuntimeOwner, window: Duration) -> Result<(), EngineError> {
        FlashRuntime::shutdown_closing(runtime, owner, Closing::within(window), Some(window))
    }

    /// Shuts down by the server's existing deadline, returning a shared-runtime refusal for the server to report.
    pub fn shutdown_by(
        runtime: Arc<FlashRuntime>,
        owner: RuntimeOwner,
        deadline: Instant,
        window: Duration,
    ) -> Result<(), EngineError> {
        FlashRuntime::shutdown_closing(runtime, owner, Closing::Within(deadline), Some(window))
    }

    /// Stops the engine at once, as the dense engine's `shutdown_forced` does: the request is cancelled and not waited
    /// for, the lattice closes, then the layers drop what they hold. Nothing is freed in the cases of
    /// [`shutdown`](FlashRuntime::shutdown).
    pub fn shutdown_forced(runtime: Arc<FlashRuntime>, owner: RuntimeOwner) -> Result<(), EngineError> {
        FlashRuntime::shutdown_closing(runtime, owner, Closing::Forced, None)
    }

    fn shutdown_closing(
        runtime: Arc<FlashRuntime>,
        owner: RuntimeOwner,
        closing: Closing,
        original_window: Option<Duration>,
    ) -> Result<(), EngineError> {
        runtime.engine.stop(closing.left());
        let bytes = runtime.allocated_device_bytes();
        let (runtime, owner) = sole(runtime, owner, closing, bytes)?;
        let FlashRuntime { model, engine, .. } = runtime;
        model.shutdown_model(owner, |bound| engine.close_for_model(bound), closing, original_window)
    }
}

/// Takes the last runtime handle or closes its lattice and retains the shared runtime.
fn sole<R>(
    runtime: Arc<R>,
    owner: RuntimeOwner,
    closing: Closing,
    bytes: u64,
) -> Result<(R, RuntimeOwner), EngineError> {
    match Arc::try_unwrap(runtime) {
        Ok(runtime) => Ok((runtime, owner)),
        Err(shared) => {
            owner.close_retaining(closing);
            mem::forget(shared);
            Err(EngineError::Runtime(format!(
                "another handle to the runtime is alive: {bytes} bytes of device memory stay allocated until the process exits"
            )))
        }
    }
}

fn flash_family(model: &FlashModel) -> ModelFamily {
    if model.dimensions.calibrated_experts {
        ModelFamily::Qwen4MoeV3
    } else {
        ModelFamily::FlashNextV3
    }
}

/// The startup summary: the family, the context, and where the plan puts the model.
fn summary(model: &FlashModel) -> Vec<String> {
    let [device, host] = placement_summary(
        &model.plan,
        model.compact_bank().is_some(),
        model.admitted_pinned,
        model.admitted_pageable(),
    );
    vec![
        format!("Model family: {}", family_name(flash_family(model))),
        device,
        host,
    ]
}

pub(super) fn placement_summary(plan: &FlashPlan, compact: bool, pinned: u64, pageable: u64) -> [String; 2] {
    let (bank, slots) = if compact {
        ("compact", plan.expert_cache.total_experts)
    } else {
        ("native", plan.expert_cache.slot_count as u64)
    };
    [
        format!(
            "Context {} tokens x 1 sequence: {} MiB free on the GPU at the plan, {} MiB of {bank} experts on the device in {slots} slots",
            plan.max_context_tokens,
            plan.device.free / MIB,
            plan.device.expert_cache / MIB,
        ),
        format!(
            "Host admission: {pinned} pinned bytes, {pageable} pageable bytes, including {} bytes in {} demand cache slots",
            plan.host.expert_ram, plan.host.expert_ram_slots,
        ),
    ]
}

#[cfg(test)]
#[path = "../../tests/unit/flash/serve.rs"]
mod tests;
