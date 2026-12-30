//! A started Flash-Next engine as the server holds it: the model on the device, the one sequence over it, and the
//! owner that stops them in the right order.
//!
//! Role: [`FlashRuntime`] is what the dense [`EngineRuntime`](crate::runtime::EngineRuntime) is to the server, for the
//! Flash-Next family: it starts requests, answers what the server reports about the engine, and shuts down. Call
//! sequence: [`start`] (the model's start), [`FlashRuntime::over`] once the model is ready, [`FlashRuntime::generate`]
//! for each request, [`FlashRuntime::shutdown`] last, on the thread that started the engine.

use std::fmt::{self, Debug, Formatter};
use std::mem;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_inference_cuda::{CudaLibrary, PinnedPool};
use euhedral_inference_edrl::ModelFamily;

use super::engine::FlashEngine;
use super::start::family_name;
use super::startup::FlashModel;
use crate::error::EngineError;
use crate::generation::{AdmissionError, CancelHandle, GenerationRequest, Speculation};
use crate::runtime::{Closing, RuntimeOwner};

const MIB: u64 = 1 << 20;

/// The model and its sequence. The owner of the lattice is not here: it stays with whoever shuts the engine down, so
/// that no last handle ever closes the lattice from a worker.
pub struct FlashRuntime {
    model: FlashModel,
    engine: FlashEngine,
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
    pub fn over(model: FlashModel, owner: RuntimeOwner) -> Result<(FlashRuntime, RuntimeOwner), EngineError> {
        match FlashEngine::new(&model) {
            Ok(engine) => {
                for line in summary(&model) {
                    log::info!("{line}");
                }
                Ok((FlashRuntime { model, engine }, owner))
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
    /// process exits, and the reason and the bytes are logged, and the refusal is returned) when a request did not end,
    /// the expert cache's loads did not end, or another handle to the runtime is alive. Call it on the thread that
    /// started the engine.
    pub fn shutdown(runtime: Arc<FlashRuntime>, owner: RuntimeOwner, window: Duration) -> Result<(), EngineError> {
        FlashRuntime::shutdown_closing(runtime, owner, Closing::within(window), Some(window))
    }

    /// Shuts down by the server's existing deadline and reports the window the server originally allowed.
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
        let Ok((runtime, owner)) = sole(runtime, owner, |owner| owner.close_retaining(closing)) else {
            log::error!("{bytes} bytes of device memory stay allocated until the process exits: a handle is alive");
            return Err(EngineError::Runtime(
                "another handle to the runtime is alive: its device memory stays allocated until the process exits"
                    .to_string(),
            ));
        };
        let FlashRuntime { model, engine } = runtime;
        model.shutdown_model(owner, |bound| engine.close_for_model(bound), closing, original_window)
    }
}

/// The runtime and the owner back when no other handle to the runtime is alive. Otherwise the owner is closed through
/// `close` (on this thread: it closes the lattice) and the handle is forgotten, not dropped: the last holder that
/// is a frame on the lattice must never free the weights or close the lattice, so the runtime is left allocated.
fn sole<R, O>(runtime: Arc<R>, owner: O, close: impl FnOnce(O)) -> Result<(R, O), ()> {
    match Arc::try_unwrap(runtime) {
        Ok(runtime) => Ok((runtime, owner)),
        Err(shared) => {
            close(owner);
            mem::forget(shared);
            Err(())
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
    let device = &model.plan.device;
    let host = &model.plan.host;
    vec![
        format!("Model family: {}", family_name(flash_family(model))),
        format!(
            "Context {} tokens x 1 sequence: {} MiB free on the GPU at the plan, {} MiB of experts cached on the \
             device in {} slots, {} MiB of pinned host memory",
            model.plan.max_context_tokens,
            device.free / MIB,
            device.expert_cache / MIB,
            model.plan.expert_cache.slot_count,
            host.pinned() / MIB,
        ),
    ]
}

#[cfg(test)]
#[path = "../../tests/unit/flash/serve.rs"]
mod tests;
