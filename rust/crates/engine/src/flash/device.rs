//! The device side of one Flash-Next sequence: the state, the
//! regions and the logits the stages bake into their addresses, the per-bucket graphs, and the quantum each step of
//! [`FlashOwner`] runs.
//!
//! Role: [`DeviceStepper`] is the [`Stepper`] of the real engine. It owns the sequence's device memory for as long as
//! the engine lives and builds one quantum per step: the owner lane reserves the chunk's cache rows, zeroes the state
//! of a request's first chunk, uploads the input record and frees what the caches let go of, all in one marked
//! submission whose marker orders the graph behind it. The graph's retirement is posted to the owner.
//!
//! The quantum is a [`FlashQuantum`]: the workspace's input record, the chunk placement, the n-gram rows and the MoE
//! block are all the Flash stages take from it. The workspace is sized over a [`ModelConfig`] with no layers, of which
//! only the vocabulary matters.
//!
//! The sequence's state is allocated once and zeroed per request (the stages bake its addresses), and the cache's pages stay allocated between requests and are truncated
//! at the next request's first chunk. The device allocations are plain allocations, not claims on the memory account.

use std::convert::Infallible;
use std::fmt::{self, Debug, Display, Formatter};
use std::mem::{forget, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use euhedral_data_structures::queues::{Multi, Producer};
use euhedral_gpu::Gpu;
use euhedral_graph::{LaneId, Marker, QuantumOutcome};
use euhedral_inference_cuda::{DeviceBuffer, PooledPinned, SubmitMode};
use euhedral_inference_edrl::FlashConfig;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::KvFormat;

use super::FlashError;
use super::assembly::{Blueprint, Ingredients, StaticStages, ngram_ids, sequence_spec};
use super::generate::{
    CheckpointRetired, FlashOwner, Limits, Retired, Score, StartError, Step, Stepper, Submission, TaggedRetirement,
};
use super::moe::block::{MoeBlock, MoeStaging};
use super::moe::routing::DescriptorLayout;
use super::moe::source::ExpertSource;
use super::ple::{
    PleRows,
    prepared::{Allowance, GatherLifetime, PreparedOffer, Source as PreparedSource, SuccessorSpan, supports_rows},
    publication::Publication,
};
use super::prefix::{Checkpoint, Choices, Progress, Repaired, Settled, Verified};
use super::prefix_geometry::Slot;
use super::quantum::{FlashQuantum, Scoring};
use super::release_handoff::{AcceptedStart, after_release};
use super::replay::{Layers, Recordings};
use super::startup::FlashModel;
use super::step::{Buckets, FlashStep};
use crate::frames::{Kind, transition};
use crate::generation::{Address, CancelHandle};
use crate::runtime::Core;
use crate::stages::sampling::{RowReadback, Selection};
use crate::stages::{Outcome, conclude, next_quantum_id};
use euhedral_inference_model::config::ModelConfig;
use euhedral_inference_model::flash::buffers::FlashRegions;
use euhedral_inference_model::flash::seq_state::LayerSizes;
use euhedral_inference_model::flash::seq_state::{SequenceLayout, SequenceSpec, SequenceState};
use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;
use euhedral_inference_model::residency::flash::DeviceBytes;
use euhedral_inference_model::residency::layout::flash_kv_device_bytes;
use euhedral_inference_model::state::kv::{KvCache, KvRetained};
use euhedral_inference_model::workspace::Workspace;
use euhedral_inference_model::workspace_layout::WorkspaceRows;

const OP: &str = "flash device";

/// Where the owner of the engine's one sequence is reached from a retiring quantum.
pub(crate) type OwnerAddress = Address<FlashOwner<DeviceStepper>>;

fn refuse<E: Display>(what: &'static str) -> impl FnOnce(E) -> FlashError {
    move |error| FlashError::refused(OP, format!("{what}: {error}"))
}

/// The configuration the workspace is sized over: the vocabulary is the model's, every other size is the smallest
/// positive one, and there are no layers (the Flash stages run on their own regions).
fn carrier_config(vocabulary: usize) -> ModelConfig {
    ModelConfig {
        vocab_size: vocabulary,
        hidden_size: 128,
        num_hidden_layers: 0,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        attention_head_dim: 256,
        intermediate_size: 128,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 128,
        linear_value_head_dim: 128,
        linear_conv_kernel_dim: 4,
        rms_norm_epsilon: 1e-6,
        rope_theta: 1e4,
        partial_rotary_factor: 0.25,
        max_position_embeddings: 1,
        layer_kinds: Vec::new(),
        num_experts: 0,
        tie_word_embeddings: false,
        attention_output_gate: false,
        mtp_layer_count: 0,
        draft_depth: None,
        dflash2: None,
    }
}

/// The quantum in flight, and what it holds until it retires.
struct InFlight {
    /// The owner's uploads can outlive graph retirement when Embed was abandoned.
    preparation: Option<Unsettled<PreparedHold>>,
}

/// Owner-lane work whose logical request failed before external retirement was established.
struct Unsettled<T> {
    marker: Option<Marker>,
    held: Option<T>,
}

impl<T> Unsettled<T> {
    fn new(marker: Option<Marker>, held: T) -> Self {
        Self {
            marker,
            held: Some(held),
        }
    }

    fn after_submit_error(entered: bool, replacement: impl FnOnce() -> Option<Marker>, held: T) -> Option<Self> {
        entered.then(|| Self::new(replacement(), held))
    }

    fn release(mut self) {
        drop(self.held.take());
    }

    fn reap(slot: &mut Option<Self>, confirm: impl FnOnce(Marker) -> bool) -> bool {
        if slot.as_ref().and_then(|held| held.marker).is_some_and(confirm)
            && let Some(held) = slot.take()
        {
            held.release();
            return true;
        }
        false
    }
}

impl<T> Drop for Unsettled<T> {
    fn drop(&mut self) {
        if let Some(held) = self.held.take() {
            // The owner disappeared without a device completion proof. Never recycle these sources.
            forget(held);
        }
    }
}

/// Separates graph retirement from the external owner marker when Embed did not run.
fn finish_preparation<T>(
    pending: &mut Option<Unsettled<T>>,
    failed: &mut Option<Unsettled<T>>,
    embedded: bool,
    confirmed: impl FnOnce(Marker) -> bool,
) {
    if embedded {
        if let Some(held) = pending.take() {
            held.release();
        }
    } else if !Unsettled::reap(pending, confirmed)
        && let Some(held) = pending.take()
    {
        *failed = Some(held);
    }
}

struct PreparedHold {
    _retained: KvRetained,
    _quantum: Option<Box<FlashQuantum>>,
    _input: Option<PooledPinned>,
}

struct Verifier {
    selection: Arc<Selection>,
    checkpoint: Arc<Checkpoint>,
    progress: Option<(Progress, CancelHandle)>,
    repair_marker: Option<Marker>,
}

/// The separate allocation admitted for verifier state and the graph retirement destination.
pub struct VerificationSeat {
    pub bytes: u64,
    pub retired: Arc<dyn Fn(Verified) + Send + Sync>,
}

impl Debug for VerificationSeat {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VerificationSeat")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// The extra host seat and the offer for the next prefill position.
struct Lookahead {
    allowance: Arc<Allowance>,
    gather: Arc<PreparedSource>,
    chain: Option<PrefillChain>,
}

#[derive(Default)]
struct PrefillChain {
    epoch: Arc<()>,
    next: Option<Arc<LookaheadSlot>>,
}

struct LookaheadSlot {
    position: u32,
    cancel: CancelHandle,
    offer: Handoff<PreparedOffer>,
}

impl LookaheadSlot {
    fn new(position: u32) -> Self {
        Self {
            position,
            cancel: CancelHandle::default(),
            offer: Handoff::empty(),
        }
    }

    fn publish(&self, offer: PreparedOffer) {
        self.offer.deliver(offer, |late| late.cancel());
    }

    fn consume(&self, position: u32) -> Option<PreparedOffer> {
        if self.position != position {
            self.close();
            return None;
        }
        // Abandon is terminal even when no publisher reached the slot.
        let offer = self.offer.abandon();
        if offer.is_none() {
            self.cancel.cancel();
        }
        offer
    }

    fn close(&self) {
        self.cancel.cancel();
        if let Some(offer) = self.offer.abandon() {
            offer.cancel();
        }
    }
}

impl PrefillChain {
    fn clear(&mut self) {
        if let Some(slot) = self.next.take() {
            slot.close();
        }
        self.epoch = Arc::new(());
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the current span, successor and synchronous launch boundary"
    )]
    fn begin(
        &mut self,
        step: &Step,
        position: u32,
        cancel: &CancelHandle,
        next: Option<(u32, &[u32])>,
        buckets: Buckets,
        start: impl FnOnce(PrefillInput<'_>) -> Result<Option<AcceptedStart>, String>,
        prepare: impl FnOnce([i32; 2], &Arc<LookaheadSlot>, Arc<()>, u32, &[u32]) + Send + 'static,
    ) -> Result<(), StartError> {
        let supported = |rows: usize| {
            supports_rows(rows)
                && buckets
                    .uses_bank(rows as u32, step.prefill, false)
                    .is_ok_and(|uses| uses)
        };
        let current_supported = supported(step.tokens.len());
        let next = next.filter(|(_, tokens)| current_supported && supported(tokens.len()));
        if step.fresh {
            self.clear();
        }
        let mut offer = self.next.take().and_then(|slot| slot.consume(position));
        if !current_supported {
            if let Some(offer) = offer.take() {
                offer.cancel();
            }
            return start(PrefillInput::Ordinary).map(|_| ()).map_err(StartError::Refused);
        }
        let publication = offer
            .as_ref()
            .and_then(PreparedOffer::publication)
            .or_else(|| next.map(|_| Arc::new(Publication::default())));
        let accepted = if let Some(offer) = &mut offer {
            offer.predecessor_committed();
            match catch_unwind(AssertUnwindSafe(|| start(PrefillInput::Prepared(offer, &self.epoch)))) {
                Ok(Ok(accepted)) => accepted,
                Ok(Err(error)) => {
                    offer.cancel();
                    return Err(if cancel.is_cancelled() {
                        StartError::Cancelled
                    } else {
                        error.into()
                    });
                }
                Err(panic) => {
                    offer.cancel();
                    resume_unwind(panic);
                }
            }
        } else if let Some(publication) = &publication {
            start(PrefillInput::Publishing(Arc::clone(publication)))?
        } else {
            return start(PrefillInput::Ordinary).map(|_| ()).map_err(StartError::Refused);
        };
        drop(offer);
        if let (Some((start, tokens)), Some(publication), Some(accepted)) = (next, publication, accepted) {
            let slot = Arc::new(LookaheadSlot::new(start));
            self.next = Some(Arc::clone(&slot));
            let epoch = Arc::clone(&self.epoch);
            let tokens: Box<[u32]> = tokens.into();
            publication.arm(
                accepted,
                cancel.clone(),
                Box::new(move |context| {
                    if !slot.offer.is_abandoned() {
                        prepare(context, &slot, epoch, start, &tokens);
                    }
                }),
            );
        }
        Ok(())
    }
}

fn use_prefill_chain<T, R>(
    owner: &mut T,
    slot: impl Fn(&mut T) -> Option<&mut Option<PrefillChain>>,
    start: impl FnOnce(&mut T, &mut PrefillChain) -> Result<R, StartError>,
) -> Result<R, StartError> {
    let Some(mut chain) = slot(owner).and_then(Option::take) else {
        return Err(StartError::Refused("a prefill chain is already starting".into()));
    };
    let result = catch_unwind(AssertUnwindSafe(|| start(owner, &mut chain)));
    if result.is_err() {
        chain.clear();
    }
    if let Some(slot) = slot(owner) {
        *slot = Some(chain);
    }
    match result {
        Ok(result) => result,
        Err(panic) => resume_unwind(panic),
    }
}

enum PrefillInput<'a> {
    Ordinary,
    Prepared(&'a mut PreparedOffer, &'a Arc<()>),
    Publishing(Arc<Publication>),
}

impl Drop for PrefillChain {
    fn drop(&mut self) {
        if let Some(slot) = self.next.take() {
            slot.close();
        }
    }
}

struct PromptCopies {
    slot: Slot,
    address: Arc<OwnerAddress>,
    inbox: Producer<TaggedRetirement, Multi>,
    pending: Option<PromptCopy>,
    failed: Option<Unsettled<KvRetained>>,
}

struct PromptCopy {
    id: u64,
    restore: bool,
    began: Instant,
    scope: Arc<()>,
    retained: Unsettled<KvRetained>,
    #[cfg(feature = "test-oracles")]
    tail_slot: u32,
}

/// One sequence's device memory, graphs and quantum builder.
pub struct DeviceStepper {
    core: Arc<Core>,
    step: FlashStep,
    recordings: Option<Arc<Recordings>>,
    static_route: Option<super::static_bank::BankView>,
    compact: Option<Arc<super::compact_route::Bank>>,
    qwen4: bool,
    fused_weight_combine: bool,
    state: SequenceState,
    workspace: Arc<Workspace>,
    config: Arc<ModelConfig>,
    selection: Arc<Selection>,
    readback: Arc<RowReadback>,
    buckets: Buckets,
    layouts: Vec<(u32, DescriptorLayout)>,
    fresh_context: Box<[i32]>,
    attention_layers: usize,
    flight: Option<InFlight>,
    lookahead: Option<Lookahead>,
    verifier: Option<Verifier>,
    prompt_copies: Option<PromptCopies>,
    needs_reset: bool,
    #[cfg(feature = "test-oracles")]
    refuse_preparation: Option<Arc<Handoff<bool>>>,
    failed_preparation: Option<Unsettled<PreparedHold>>,
    failed_repair: Option<Unsettled<InFlight>>,
    // Freed after the graphs and the state that address them.
    _logits: DeviceBuffer,
    _regions: DeviceBuffer,
}

impl Debug for DeviceStepper {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("DeviceStepper").finish_non_exhaustive()
    }
}

fn check_allocation(what: &str, extents: &[u64], available: u64) -> Result<(), FlashError> {
    let required = extents
        .iter()
        .try_fold(0u64, |total, &bytes| total.checked_add(bytes))
        .ok_or_else(|| FlashError::refused(OP, format!("{what} exceed addressable memory")))?;
    if required > available {
        return Err(FlashError::refused(
            OP,
            format!("{what} need {required} bytes; the plan admits {available}"),
        ));
    }
    Ok(())
}

struct SequencePlacement {
    region_bytes: u64,
    attention_layers: usize,
    kv_width: u64,
}

fn admit_sequence(
    config: &FlashConfig,
    spec: &SequenceSpec,
    blueprint: &Blueprint,
    workspace: u64,
    plan: &DeviceBytes,
    kv_format: KvFormat,
    verifier_bytes: Option<u64>,
) -> Result<SequencePlacement, FlashError> {
    let region_bytes = blueprint.region_bytes();
    let logits = u64::from(config.text.vocab_size) * 2;
    let selection = size_of::<u64>() as u64;
    let attention_layers = spec
        .layers
        .iter()
        .filter(|layer| matches!(layer, LayerSizes::Attention))
        .count();
    let kv_width = u64::from(config.attention.num_kv_heads) * u64::from(config.attention.head_dim);
    let kv = flash_kv_device_bytes(attention_layers as u64, kv_width, u64::from(spec.max_tokens), kv_format)
        .ok_or_else(|| FlashError::refused(OP, "the complete KV cache extent overflows"))?;
    check_allocation("KV pages and tables", &[kv], plan.kv)?;
    check_allocation(
        "state and workspaces",
        &[spec.bytes(), region_bytes, workspace, logits, selection],
        plan.workspace + plan.gdn_state + plan.indexer,
    )?;
    if let Some(bytes) = verifier_bytes {
        check_allocation(
            "verification state and prefix restore",
            &[Checkpoint::bytes(spec, config.gdn.num_value_heads), 2 * selection],
            bytes,
        )?;
    }
    Ok(SequencePlacement {
        region_bytes,
        attention_layers,
        kv_width,
    })
}

impl DeviceStepper {
    /// Allocates the sequence's device memory over `model` and builds the graphs of every bucket. The retirement of each
    /// quantum is posted to `address`. Returns the stepper and the limits its owner admits requests by.
    pub(super) fn new(
        model: &FlashModel,
        address: &Arc<OwnerAddress>,
        retirements: Producer<TaggedRetirement, Multi>,
        verification: Option<VerificationSeat>,
        checkpoint: Option<Slot>,
    ) -> Result<(Self, Limits), FlashError> {
        let allow_prepared_ple = verification.is_none();
        let core = Arc::clone(model.core());
        let library = &core.library;
        let config = model.artifact.config();
        let max_tokens = u32::try_from(model.plan.max_context_tokens)
            .map_err(|_| FlashError::refused(OP, format!("a context of {} tokens", model.plan.max_context_tokens)))?;
        let max_rows = u32::try_from(model.plan.prefill_chunk_tokens)
            .map_err(|_| FlashError::refused(OP, format!("a chunk of {} tokens", model.plan.prefill_chunk_tokens)))?;
        let compact = model.compact_bank();
        if compact.is_some() && (verification.is_some() || max_rows > super::compact_route::MAX_PREFILL_ROWS) {
            return Err(FlashError::refused(
                OP,
                "compact serving requires an ordinary supported prefill width",
            ));
        }
        let static_route = compact
            .as_ref()
            .map(|bank| bank.bank_view())
            .or_else(|| model.static_bank_view());
        let fused_weight_combine = compact.is_none()
            && static_route.is_some()
            && model.plan.kv_format == euhedral_inference_settings::KvFormat::Fp8
            && max_rows == super::moe::layer::FUSED_WEIGHT_COMBINE_ROWS
            && core.qwen4_kernel_resolved(super::kernels::Qwen4Kernel::FusedWeightCombine);
        let buckets = Buckets::for_graph(
            max_rows,
            config,
            static_route.is_some(),
            Nvfp4Device::new(library).supports_native(),
            library.exact_numerics(),
            |kernel| core.qwen4_kernel_resolved(kernel),
        )?;
        let buckets = if compact.is_some() {
            buckets.compact_prompts()?
        } else {
            buckets
        };
        let source: Arc<dyn ExpertSource> = if compact.is_some() {
            Arc::new(super::compact_route::RefuseFetch)
        } else {
            model
                .shared_cache()
                .ok_or_else(|| FlashError::refused(OP, "the model has no expert cache"))?
        };

        let spec = sequence_spec(config, max_tokens)?;
        let blueprint = Blueprint::new(&Ingredients {
            config,
            weights: &model.weights,
            padded_down: &model.padded_down,
            tables: &model.tables,
            banks: model.artifact.tables().banks(),
            buckets,
            device: Nvfp4Device::new(library),
            max_tokens,
        })?;
        let vocabulary = config.text.vocab_size as usize;
        let carrier = Arc::new(carrier_config(vocabulary));
        let workspace_rows = WorkspaceRows {
            rows: u64::from(max_rows),
            logits_rows: 1,
        };
        let workspace = Workspace::allocation_bytes(&carrier, workspace_rows, &[], 1);
        let SequencePlacement {
            region_bytes,
            attention_layers,
            kv_width,
        } = admit_sequence(
            config,
            &spec,
            &blueprint,
            workspace,
            &model.plan.device,
            model.plan.kv_format,
            verification.as_ref().map(|seat| seat.bytes),
        )?;
        let state_buffer = DeviceBuffer::alloc(library, spec.bytes() as usize).map_err(refuse("the state"))?;
        let layout = SequenceLayout::over(&spec, state_buffer.ptr())?;
        let regions_buffer = DeviceBuffer::alloc(library, region_bytes as usize).map_err(refuse("the regions"))?;
        let regions = FlashRegions::over(
            regions_buffer.ptr(),
            blueprint.capacity_rows(),
            blueprint.streams(),
            blueprint.scratch(),
        )?;
        let logits = DeviceBuffer::alloc(library, vocabulary * 2).map_err(refuse("the logits"))?;
        let layouts = buckets
            .sizes()
            .into_iter()
            .map(|bucket| blueprint.moe_layout(bucket).map(|layout| (bucket, layout)))
            .collect::<Result<Vec<_>, _>>()?;
        let stages = blueprint.stages(&layout, regions, logits.ptr(), &core.pool, &source)?;

        let kv = KvCache::new(
            library,
            &core.released,
            attention_layers,
            kv_width,
            model.plan.kv_format,
            u64::from(max_tokens),
            0,
        )
        .map_err(refuse("the cache"))?;
        if kv.format() != model.plan.kv_format {
            return Err(FlashError::refused(
                "Flash-Next sequence",
                format!(
                    "the allocated KV cache format is {:?}; the residency plan requires {:?}",
                    kv.format(),
                    model.plan.kv_format
                ),
            ));
        }
        let fresh_context = ngram_ids(config)?.fresh_context();
        let state = SequenceState::new(state_buffer, layout, kv, fresh_context.clone())?;

        let workspace =
            Arc::new(Workspace::allocate(library, &carrier, workspace_rows, &[]).map_err(refuse("the workspace"))?);
        let selection = Arc::new(Selection::new(library, 1).map_err(refuse("the selection"))?);
        let readback = Arc::new(RowReadback::new(library, 1, vocabulary).map_err(refuse("the row readback"))?);

        let prompt_copies = checkpoint.map(|slot| PromptCopies {
            slot,
            address: Arc::clone(address),
            inbox: retirements.clone(),
            pending: None,
            failed: None,
        });
        let seat = core.graph_seat();
        let retiring = Arc::clone(address);
        let events = retirements.clone();
        let mut step = FlashStep::new(config, buckets, &seat, LaneId(0), &stages, move |quantum, outcome| {
            post_retirement(&retiring, &events, quantum, |quantum| retired(quantum, &outcome));
        })
        .map_err(refuse("the step"))?;
        let mut recordings = None;
        if let Some(bank) = static_route {
            let replay = model
                .static_bank_plan()
                .filter(|_| verification.is_none())
                .map_or_else(Layers::default, |plan| plan.replay);
            if compact.is_none() {
                recordings = Recordings::new(replay, &core.gpu, bank, &workspace);
            }
            let source = StaticStages {
                stages: &stages,
                replay,
            };
            let retiring = Arc::clone(address);
            step.install_static_route(config, &seat, LaneId(0), &source, move |quantum, outcome| {
                post_retirement(&retiring, &retirements, quantum, |quantum| retired(quantum, &outcome));
            })
            .map_err(refuse("the device routing graph"))?;
        }
        let verifier = if let Some(verification) = verification {
            let heads = config.gdn.num_value_heads;
            let checkpoint = Arc::new(Checkpoint::allocate(library, &spec, heads, state.layout())?);
            let selection = Arc::new(Selection::new(library, 2).map_err(refuse("the verification selection"))?);
            step.install_verifier(config, &seat, LaneId(0), &stages, move |quantum, outcome| {
                (verification.retired)(verified(&quantum, &outcome));
            })
            .map_err(refuse("the verification graph"))?;
            Some(Verifier {
                selection,
                checkpoint,
                progress: None,
                repair_marker: None,
            })
        } else {
            None
        };
        core.teardown.hold_layers(step.layers());
        let limits = Limits {
            vocabulary,
            capacity: max_tokens,
            chunk: max_rows,
        };
        if let Some(copies) = &prompt_copies {
            core.teardown
                .device_bytes
                .fetch_add(copies.slot.bytes(), Ordering::Release);
        }
        let stepper = Self {
            core,
            step,
            recordings,
            static_route,
            compact,
            qwen4: config.qwen4_moe.is_some(),
            fused_weight_combine,
            state,
            workspace,
            config: carrier,
            selection,
            readback,
            buckets,
            layouts,
            fresh_context,
            attention_layers,
            flight: None,
            lookahead: model
                .ple_lookahead
                .as_ref()
                .filter(|_| allow_prepared_ple)
                .and_then(|allowance| {
                    stages.prepared_ple().map(|gather| Lookahead {
                        allowance: Arc::clone(allowance),
                        gather: Arc::new(gather),
                        chain: Some(PrefillChain::default()),
                    })
                }),
            verifier,
            prompt_copies,
            needs_reset: false,
            #[cfg(feature = "test-oracles")]
            refuse_preparation: None,
            failed_preparation: None,
            failed_repair: None,
            _logits: logits,
            _regions: regions_buffer,
        };
        Ok((stepper, limits))
    }

    /// The cache layers of the sequence: the sparse-attention layers.
    pub fn attention_layers(&self) -> usize {
        self.attention_layers
    }

    /// Takes a host-prepared gather only at the ordinary begin boundary after commit.
    pub(super) fn begin_with_prepared(
        &mut self,
        step: &Step,
        cancel: &CancelHandle,
        offer: &mut PreparedOffer,
        epoch: &Arc<()>,
        submission: &mut Submission,
    ) -> Result<AcceptedStart, String> {
        if step.fresh || !step.prefill || cancel.is_cancelled() {
            return Err("prepared PLE needs a live successor prefill".into());
        }
        self.check_begin(step)?;
        let tracker = self.state.tracker();
        let rows = offer.admit(epoch, tracker.position(), tracker.context(), &step.tokens)?;
        let (_, accepted) = self.launch(step, cancel, None, Some(rows), None, submission)?;
        offer.accepted_as_current(&accepted);
        self.needs_reset = false;
        Ok(accepted)
    }

    #[cfg(feature = "test-oracles")]
    pub(super) fn refuse_next_preparation(&mut self) -> Option<Arc<Handoff<bool>>> {
        if self.refuse_preparation.is_some() {
            return None;
        }
        let retired = Handoff::new();
        self.refuse_preparation = Some(Arc::clone(&retired));
        Some(retired)
    }

    /// Builds the quantum of `step` for the request `cancel` ends, and starts it. The owner lane's one submission
    /// reserves the cache rows (after zeroing the state of a request's first chunk), uploads the input record and
    /// frees the buffers the caches let go of.
    fn launch(
        &mut self,
        step: &Step,
        cancel: &CancelHandle,
        verification: Option<(Arc<Selection>, Arc<Checkpoint>)>,
        prepared_ple: Option<Arc<PleRows>>,
        publication: Option<Arc<Publication>>,
        submission: &mut Submission,
    ) -> Result<(u64, AcceptedStart), String> {
        let rows = u32::try_from(step.tokens.len()).map_err(|_| "a chunk of too many rows".to_owned())?;
        if self.compact.is_some()
            && (verification.is_some() || (!step.prefill && (rows != 1 || !device_route_eligible(step, false))))
        {
            return Err(format!(
                "unsupported compact quantum: {rows} rows, prefill={}",
                step.prefill
            ));
        }
        let static_route = if device_route_eligible(step, verification.is_some()) {
            self.static_route
        } else {
            None
        };
        let bucket = self.buckets.bucket_for(rows).map_err(|error| error.to_string())?;
        let layout = self
            .layouts
            .iter()
            .find(|(of, _)| *of == bucket)
            .map(|(_, layout)| *layout)
            .ok_or_else(|| format!("no MoE layout for the bucket of {rows} rows"))?;
        let bank_prefill = if self
            .buckets
            .uses_bank(rows, step.prefill, verification.is_some())
            .map_err(|error| error.to_string())?
        {
            Some(
                self.static_route
                    .ok_or("a resident prefill requires a published bank")?,
            )
        } else {
            None
        };
        if (prepared_ple.is_some() || publication.is_some()) && bank_prefill.is_none() {
            return Err("prepared PLE needs resident wide prefill".into());
        }
        let staging = MoeStaging::new(&self.core.pool, layout).map_err(|error| error.to_string())?;
        let block = Arc::new(MoeBlock::new(staging, &layout).map_err(|error| error.to_string())?);
        let mut retained = KvRetained::default();
        let core = &self.core;
        let qwen4 = self.qwen4;
        let (state, fresh_context) = (&mut self.state, &self.fresh_context);
        let (workspace, config) = (&self.workspace, &self.config);
        let verifies = verification.is_some();
        let (selection, readback) = (&self.selection, &self.readback);
        #[cfg(feature = "test-oracles")]
        let refused = self.refuse_preparation.take();
        let mut prepared = None;
        let mut entered = false;
        let submit = core.lane_table().submit_ops(core.owner_lane(), false, |lane| {
            entered = true;
            let work = (|| {
                if step.fresh {
                    state.reset(lane, fresh_context).map_err(|error| error.to_string())?;
                }
                let ple = prepared_ple.unwrap_or_else(|| {
                    let mut ple = PleRows::new(state.tracker().context().into());
                    ple.first_scored_qwen4_prefill =
                        qwen4 && step.fresh && step.prefill && !verifies && step.score != Score::None;
                    Arc::new(ple)
                });
                if let Some(publication) = publication {
                    ple.publication
                        .set(publication)
                        .map_err(|_| "PLE publication already installed".to_owned())?;
                }
                let placement = state
                    .begin_chunk(rows, lane, &core.pool, &mut retained)
                    .map_err(|error| error.to_string())?;
                #[cfg(feature = "test-oracles")]
                if refused.is_some() {
                    return Err("the preparation proof refused after reserving the cache rows".into());
                }
                let mode = SubmitMode {
                    pdl: false,
                    row_exact: false,
                    prompt: false,
                };
                let scoring = match (verification, step.score) {
                    (Some((selection, checkpoint)), _) => Scoring::Verification { selection, checkpoint },
                    (None, Score::None) => Scoring::None,
                    (None, Score::Device) => Scoring::Device(Arc::clone(selection)),
                    (None, Score::Host) => Scoring::Host(Arc::clone(readback)),
                };
                let quantum = FlashQuantum::new(
                    step.tokens.clone(),
                    scoring,
                    Arc::new(placement),
                    ple,
                    block,
                    Arc::clone(workspace),
                    mode,
                    config,
                    core.lane_table().clone(),
                    cancel.clone(),
                )
                .map_err(|error| error.to_string())?;
                prepared = Some(quantum);
                let quantum = prepared.as_mut().ok_or("missing prepared Flash quantum")?;
                quantum.compact = self.compact.clone();
                quantum.static_route = static_route;
                if static_route.is_some() {
                    quantum.replay = self.recordings.as_ref().map(Recordings::begin);
                }
                quantum.bank_prefill = bank_prefill;
                quantum.fused_weight_combine = self.fused_weight_combine;
                quantum.prompt_arithmetic =
                    super::quantum::PromptArithmetic::for_step(qwen4, step.prefill, rows, verifies);
                if static_route.is_some() || bank_prefill.is_some() {
                    for word in 0..super::static_bank::LAYERS {
                        quantum
                            .moe_block()
                            .staging()
                            .descriptor()
                            .word(word)
                            .store(u32::MAX, Ordering::Relaxed);
                    }
                }
                quantum.prepare(&core.pool, lane).map_err(|error| error.to_string())?;
                let mut freed = Ok(());
                core.released.drain(|buffer| {
                    if let Err(error) = lane.free_async(buffer) {
                        freed = Err(error.to_string());
                    }
                });
                freed
            })();
            Ok::<_, Infallible>(work)
        });
        let (result, marker) = match submit {
            Ok(submitted) => submitted,
            Err(error) => {
                #[cfg(feature = "test-oracles")]
                if let Some(refused) = refused {
                    refused.send(false);
                }
                self.failed_preparation = Unsettled::after_submit_error(
                    entered,
                    || self.fence_after_owner_error(),
                    PreparedHold {
                        _retained: retained,
                        _quantum: prepared.map(Box::new),
                        _input: None,
                    },
                );
                self.needs_reset |= self.failed_preparation.is_some();
                return Err(format!("preparing the quantum: {error}"));
            }
        };
        #[cfg(feature = "test-oracles")]
        if let Some(refused) = refused {
            let tasks = Arc::clone(&core.tasks);
            let check = Arc::clone(&tasks);
            tasks.after(
                marker,
                transition(
                    Kind::FlashPrefixRepair,
                    0,
                    (),
                    move |()| check.confirmed(marker),
                    move |(), confirmed| refused.send(confirmed == Some(true)),
                ),
            );
        }
        let mut quantum = match (result, prepared) {
            (Ok(()), Some(quantum)) => quantum,
            (result, prepared) => {
                self.fail_preparation(Some(marker), retained, prepared.map(Box::new));
                return Err(result.err().unwrap_or_else(|| "missing prepared Flash quantum".into()));
            }
        };
        quantum.prepared_after(marker);
        let id = quantum.id();
        self.flight = Some(InFlight {
            preparation: Some(Unsettled::new(
                Some(marker),
                PreparedHold {
                    _retained: retained,
                    _input: quantum.take_input_staging(),
                    _quantum: None,
                },
            )),
        });
        let started = self
            .step
            .start_at_dispatch(quantum, &[], || submission.expect_retirement(id));
        let accepted = match AcceptedStart::after(started) {
            Ok(accepted) => accepted,
            Err((error, quantum)) => {
                submission.refused();
                let mut preparation = self.flight.take().and_then(|flight| flight.preparation);
                if let Some(held) = preparation.as_mut().and_then(|preparation| preparation.held.as_mut()) {
                    held._quantum = Some(quantum);
                }
                self.failed_preparation = preparation;
                self.needs_reset = true;
                return Err(error.to_string());
            }
        };
        Ok((id, accepted))
    }

    fn fence_after_owner_error(&self) -> Option<Marker> {
        if self.core.gpu.poisoned().is_some() {
            return None;
        }
        self.core
            .lane_table()
            .submit_ops(self.core.owner_lane(), false, |_| Ok::<_, Infallible>(()))
            .ok()
            .map(|(_, marker)| marker)
    }

    fn fail_preparation(&mut self, marker: Option<Marker>, retained: KvRetained, quantum: Option<Box<FlashQuantum>>) {
        self.failed_preparation = Some(Unsettled::new(
            marker,
            PreparedHold {
                _retained: retained,
                _quantum: quantum,
                _input: None,
            },
        ));
        self.needs_reset = true;
    }

    fn finish_preparation(&mut self, embedded: bool) {
        let Some(flight) = self.flight.as_mut() else { return };
        finish_preparation(
            &mut flight.preparation,
            &mut self.failed_preparation,
            embedded,
            |marker| self.core.tasks.confirmed(marker),
        );
    }

    fn reap_external_failure(&mut self) -> Result<(), String> {
        let confirmed = |marker| self.core.tasks.confirmed(marker);
        if Unsettled::reap(&mut self.failed_preparation, confirmed) {
            self.state.discard();
        }
        if let Some(copies) = &mut self.prompt_copies {
            if Unsettled::reap(&mut copies.failed, confirmed) {
                self.state.discard();
            }
            if copies.failed.is_some() || copies.pending.is_some() {
                return Err("Flash prompt checkpoint work has not retired".into());
            }
        }
        if Unsettled::reap(&mut self.failed_repair, confirmed) {
            self.abort_verification();
        }
        if self.failed_preparation.is_some() || self.failed_repair.is_some() {
            return Err(if self.core.gpu.poisoned().is_some() {
                "the Flash device is poisoned with owner work still retained"
            } else {
                "failed Flash owner work has not retired"
            }
            .into());
        }
        Ok(())
    }

    fn drain_owner_lane_at_shutdown(&mut self) -> bool {
        if self.reap_external_failure().is_err() {
            return false;
        }
        if self.flight.as_ref().is_some_and(|flight| flight.preparation.is_some()) {
            self.finish_preparation(false);
            if self.failed_preparation.is_some() {
                return false;
            }
        }
        let Some(verifier) = &self.verifier else { return true };
        verifier.progress.is_none()
            || verifier
                .repair_marker
                .is_some_and(|marker| self.core.tasks.confirmed(marker))
    }

    /// Begins an explicitly admitted attempt on a live sequence.
    pub fn begin_verification(&mut self, anchor: u32, proposed: u32, cancel: &CancelHandle) -> Result<(), String> {
        self.reap_external_failure()?;
        let verifier = self
            .verifier
            .as_ref()
            .ok_or("the verification graph is not installed")?;
        if self.flight.is_some()
            || verifier.progress.is_some()
            || cancel.is_cancelled()
            || self.needs_reset
            || self.state.tracker().position() == 0
        {
            return Err("verification needs an idle live sequence".into());
        }
        let staging = (Arc::clone(&verifier.selection), Arc::clone(&verifier.checkpoint));
        let step = Step {
            tokens: vec![anchor, proposed],
            score: Score::Device,
            prefill: false,
            fresh: false,
        };
        let (id, _) = self.launch(&step, cancel, Some(staging), None, None, &mut Submission::default())?;
        if let Some(verifier) = self.verifier.as_mut() {
            verifier.progress = Some((Progress::Verifying { id, proposed }, cancel.clone()));
        }
        Ok(())
    }

    /// Settles a retired verification, or starts the repair whose retirement returns through `notify`.
    pub fn settle_verification(
        &mut self,
        verified: Verified,
        notify: impl FnOnce(Repaired) + Send + 'static,
    ) -> Result<Option<Settled>, String> {
        let verifier = self
            .verifier
            .as_mut()
            .ok_or("the verification graph is not installed")?;
        let (proposed, cancel) = verifier
            .progress
            .as_ref()
            .and_then(|(phase, cancel)| phase.proposed(verified.id).map(|proposed| (proposed, cancel)))
            .ok_or("verification retirement has no matching attempt")?;
        if cancel.is_cancelled() {
            self.abort_verification();
            return Err("verification was cancelled".into());
        }
        let choices = match verified.result {
            Ok(choices) => choices,
            Err(error) => {
                self.abort_verification();
                return Err(error);
            }
        };
        // A completed verifier executed Embed, so its waits consumed the preparation marker.
        if let Some(held) = self.flight.as_mut().and_then(|flight| flight.preparation.take()) {
            held.release();
        }
        let [first, second] = choices.tokens;
        if proposed == first {
            let result = self.state.commit(&choices.full_context).map_err(|e| e.to_string());
            if result.is_err() {
                self.abort_verification();
            } else {
                self.end_verification();
            }
            return result.map(|_| Some(Settled::Accepted([first, second])));
        }

        let checkpoint = Arc::clone(&verifier.checkpoint);
        let core = &self.core;
        // A failed copy still needs a marker for any earlier copies in this submission.
        let mut entered = false;
        let submitted = core.lane_table().submit_ops(core.owner_lane(), false, |lane| {
            entered = true;
            Ok::<_, Infallible>(checkpoint.repair(lane).map_err(|error| error.to_string()))
        });
        let (queued, marker) = match submitted {
            Ok(submitted) => submitted,
            Err(error) => {
                self.failed_repair = self.flight.take().and_then(|flight| {
                    Unsettled::after_submit_error(entered, || self.fence_after_owner_error(), flight)
                });
                if self.failed_repair.is_none() {
                    self.abort_verification();
                }
                return Err(error.to_string());
            }
        };
        verifier.progress = Some((Progress::Repairing(verified.id), cancel.clone()));
        verifier.repair_marker = Some(marker);
        let tasks = Arc::clone(&core.tasks);
        let check = Arc::clone(&tasks);
        let copy_error = queued.as_ref().err().cloned();
        let task = transition(
            Kind::FlashPrefixRepair,
            0,
            (choices.first_context, checkpoint, queued),
            move |_| check.confirmed(marker),
            move |(context, _, queued), confirmed| {
                let result = if confirmed == Some(true) {
                    queued.map(|()| (first, context))
                } else {
                    queued.and(Err("verification prefix repair did not retire".into()))
                };
                notify(Repaired {
                    id: verified.id,
                    marker,
                    confirmed: confirmed == Some(true),
                    result,
                });
            },
        );
        if !tasks.after(marker, task) {
            if let Some(flight) = self.flight.take() {
                self.failed_repair = Some(Unsettled::new(Some(marker), flight));
            }
            return Err(copy_error.unwrap_or_else(|| "the verification repair retirement task was refused".into()));
        }
        Ok(None)
    }

    /// Commits the repaired prefix only after its marker has retired.
    pub fn settle_repair(&mut self, repaired: Repaired) -> Result<Settled, String> {
        let verifier = self
            .verifier
            .as_ref()
            .ok_or("the verification graph is not installed")?;
        let cancel = verifier
            .progress
            .as_ref()
            .filter(|(phase, _)| phase.repairing(repaired.id))
            .map(|(_, cancel)| cancel)
            .ok_or("repair retirement has no matching attempt")?;
        if self.failed_repair.is_some() {
            return Err("verification repair is already awaiting terminal retirement".into());
        }
        if !repaired.confirmed || self.core.gpu.poisoned().is_some() {
            if let Some(flight) = self.flight.take() {
                self.failed_repair = Some(Unsettled::new(Some(repaired.marker), flight));
            }
            return Err(repaired
                .result
                .err()
                .unwrap_or_else(|| "verification prefix repair did not receive marker confirmation".into()));
        }
        let result = if cancel.is_cancelled() {
            Err("verification repair was cancelled".into())
        } else {
            repaired.result.and_then(|(first, context)| {
                self.state
                    .commit_repaired_first_row(&context)
                    .map_err(|error| error.to_string())?;
                Ok(Settled::Rejected(first))
            })
        };
        if result.is_err() {
            self.abort_verification();
        } else {
            self.end_verification();
        }
        result
    }

    fn abort_verification(&mut self) {
        self.needs_reset = true;
        self.finish_preparation(false);
        self.end_verification();
        if self.failed_preparation.is_none() {
            self.state.discard();
        }
    }

    fn end_verification(&mut self) {
        self.flight = None;
        if let Some(verifier) = self.verifier.as_mut() {
            verifier.progress = None;
            verifier.repair_marker = None;
        }
    }
}

fn device_route_eligible(step: &Step, verification: bool) -> bool {
    !verification && !step.prefill && !step.fresh && step.tokens.len() == 1 && step.score != Score::None
}

fn route_failure(read: impl Fn(usize) -> u32) -> Result<(), String> {
    for layer in 0..super::static_bank::LAYERS {
        let status = read(layer);
        if status != 0 {
            return Err(format!(
                "device expert routing refused layer {layer} with status {status}"
            ));
        }
    }
    Ok(())
}

/// Releases the graph's quantum before posting retirement, which may run the owner inline.
pub(super) fn post_retirement<S: Stepper, Q>(
    address: &Address<FlashOwner<S>>,
    inbox: &Producer<TaggedRetirement, Multi>,
    quantum: Q,
    event: impl FnOnce(&Q) -> TaggedRetirement,
) {
    let event = event(&quantum);
    after_release(quantum, event, |event| {
        if let Some(mailbox) = address.mailbox() {
            if inbox.offer(event).is_ok() {
                mailbox.notify_posted_from_frame();
            } else {
                log::error!("the Flash retirement inbox refused an event");
            }
        }
    });
}

/// What a quantum's retirement tells the owner: the context after its rows, or why it did not complete.
fn retired(quantum: &FlashQuantum, outcome: &QuantumOutcome) -> TaggedRetirement {
    let result = match conclude(outcome, false) {
        Outcome::Completed => (|| {
            if quantum.static_route.is_some() || quantum.bank_prefill.is_some() {
                let status = quantum.moe_block().staging().descriptor();
                route_failure(|layer| status.word(layer).load(Ordering::Acquire))?;
            }
            quantum
                .ple_rows()
                .next_context()
                .map(Box::from)
                .ok_or_else(|| "the quantum retired without the context after its rows".to_owned())
        })(),
        Outcome::Cancelled => Err("the quantum was cancelled".to_owned()),
        Outcome::Failed(why) => Err(why),
    };
    TaggedRetirement::Quantum(
        quantum.id(),
        Retired {
            result,
            at: Instant::now(),
        },
    )
}

fn verified(quantum: &FlashQuantum, outcome: &QuantumOutcome) -> Verified {
    let result = match conclude(outcome, false) {
        Outcome::Completed => (|| {
            let [Some(first), Some(second)] = quantum.verification_tokens().ok_or("missing verification selections")?
            else {
                return Err("the verification head could not select both rows".into());
            };
            let first_context = quantum
                .ple_rows()
                .first_context()
                .ok_or("missing first-row context")?
                .into();
            let full_context = quantum
                .ple_rows()
                .next_context()
                .ok_or("missing full verification context")?
                .into();
            Ok(Choices {
                tokens: [first, second],
                first_context,
                full_context,
            })
        })(),
        Outcome::Cancelled => Err("verification was cancelled".to_owned()),
        Outcome::Failed(why) => Err(why),
    };
    Verified {
        id: quantum.id(),
        result,
    }
}

impl DeviceStepper {
    fn check_begin(&mut self, step: &Step) -> Result<(), String> {
        self.reap_external_failure()?;
        if self
            .lookahead
            .as_ref()
            .is_some_and(|lookahead| lookahead.allowance.quarantined())
        {
            return Err("a prepared PLE loan is quarantined after an unreturned disk slot".into());
        }
        if self
            .verifier
            .as_ref()
            .is_some_and(|verifier| verifier.progress.is_some())
        {
            return Err("a verification attempt still owns the sequence".into());
        }
        if self.needs_reset && !step.fresh {
            return Err("the sequence needs a reset after failed owner-lane work".into());
        }
        if self.flight.is_some() {
            return Err("the preceding Flash graph has not retired".into());
        }
        Ok(())
    }
}

impl Stepper for DeviceStepper {
    fn begin(&mut self, step: &Step, cancel: &CancelHandle) -> Result<(), String> {
        self.check_begin(step)?;
        let _ = self.launch(step, cancel, None, None, None, &mut Submission::default())?;
        self.needs_reset = false;
        Ok(())
    }

    fn begin_prefill_chain(
        &mut self,
        step: &Step,
        cancel: &CancelHandle,
        next: Option<(u32, &[u32])>,
    ) -> Result<(), StartError> {
        self.submit(step, cancel, next, &mut Submission::default())
    }

    fn submit(
        &mut self,
        step: &Step,
        cancel: &CancelHandle,
        next: Option<(u32, &[u32])>,
        submission: &mut Submission,
    ) -> Result<(), StartError> {
        let Some(lookahead) = &mut self.lookahead else {
            self.check_begin(step)?;
            let _ = self.launch(step, cancel, None, None, None, submission)?;
            self.needs_reset = false;
            return Ok(());
        };
        let position = if step.fresh { 0 } else { self.state.tracker().position() };
        let buckets = self.buckets;
        let gather = Arc::clone(&lookahead.gather);
        let allowance = Arc::clone(&lookahead.allowance);
        let request = cancel.clone();
        use_prefill_chain(
            self,
            |owner| owner.lookahead.as_mut().map(|lookahead| &mut lookahead.chain),
            |owner, chain| {
                chain.begin(
                    step,
                    position,
                    cancel,
                    next,
                    buckets,
                    |input| match input {
                        PrefillInput::Ordinary => {
                            owner.check_begin(step)?;
                            let _ = owner.launch(step, cancel, None, None, None, submission)?;
                            owner.needs_reset = false;
                            Ok(None)
                        }
                        PrefillInput::Prepared(offer, epoch) => owner
                            .begin_with_prepared(step, cancel, offer, epoch, submission)
                            .map(Some),
                        PrefillInput::Publishing(publication) => {
                            owner.check_begin(step)?;
                            let (_, accepted) =
                                owner.launch(step, cancel, None, None, Some(publication), submission)?;
                            owner.needs_reset = false;
                            Ok(Some(accepted))
                        }
                    },
                    move |context, slot, epoch, start, tokens| {
                        if let Some(offer) = gather.prepare(
                            &allowance,
                            SuccessorSpan { context, start, tokens },
                            GatherLifetime {
                                epoch,
                                request_cancel: &request,
                                cancel: slot.cancel.clone(),
                                publication: Arc::new(Publication::default()),
                            },
                        ) {
                            if request.is_cancelled() {
                                offer.cancel();
                            } else {
                                slot.publish(offer);
                            }
                        }
                    },
                )
            },
        )
    }

    fn selected(&self) -> Option<u32> {
        self.selection.token(0)
    }

    fn row(&self) -> Option<&[u8]> {
        self.readback.row(0)
    }

    fn commit(&mut self, next_context: &[i32]) -> Result<(), String> {
        self.reap_external_failure()?;
        if self
            .verifier
            .as_ref()
            .is_some_and(|verifier| verifier.progress.is_some())
        {
            return Err("verification must settle through its matching retirement".into());
        }
        self.finish_preparation(true);
        self.flight = None;
        self.state
            .commit(next_context)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    fn checkpoint(&mut self, scope: &Arc<()>, prompt: &[u32], restore: bool) -> Result<Option<u64>, String> {
        if self.prompt_copies.is_none() {
            return Ok(None);
        }
        self.reap_external_failure()?;
        let core = &self.core;
        let state = &mut self.state;
        let Some(copies) = &mut self.prompt_copies else {
            return Ok(None);
        };
        let slot = &mut copies.slot;
        let rows = slot.geometry.rows;
        if prompt.len() != rows as usize {
            if restore {
                slot.counters.skipped.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(None);
        }
        let same = slot.key.matches(scope, prompt);
        if restore {
            slot.counters.lookups.fetch_add(1, Ordering::Relaxed);
            if !same {
                return Ok(None);
            }
        } else {
            if same || state.tracker().position() != rows {
                return Ok(None);
            }
            if slot.key.replace(prompt) {
                slot.counters.live.store(false, Ordering::Relaxed);
                slot.counters.evictions.fetch_add(1, Ordering::Relaxed);
            }
            slot.context.copy_from_slice(state.tracker().context());
        }

        let id = next_quantum_id();
        let began = Instant::now();
        let mut retained = KvRetained::default();
        let mut entered = false;
        #[cfg(feature = "test-oracles")]
        let mut tail_slot = 0;
        let submitted = catch_unwind(AssertUnwindSafe(|| {
            core.lane_table().submit_ops(core.owner_lane(), false, |lane| {
                entered = true;
                let result = (|| {
                    let slot_index = if restore {
                        state
                            .reset(lane, &self.fresh_context)
                            .map_err(|error| error.to_string())?;
                        let placement = state
                            .begin_chunk(rows, lane, &core.pool, &mut retained)
                            .map_err(|error| error.to_string())?;
                        placement.at(0)?.tail_slot ^ 1
                    } else {
                        state.committed_tail_slot()
                    };
                    #[cfg(feature = "test-oracles")]
                    {
                        tail_slot = slot_index;
                    }
                    slot.queue(state, slot_index, restore, lane)
                })();
                Ok::<_, Infallible>(result)
            })
        }));
        let (queued, marker) = match submitted {
            Ok(Ok(value)) => value,
            error => {
                copies.failed = Unsettled::after_submit_error(
                    entered,
                    || {
                        if core.gpu.poisoned().is_some() {
                            return None;
                        }
                        core.lane_table()
                            .submit_ops(core.owner_lane(), false, |_| Ok::<_, Infallible>(()))
                            .ok()
                            .map(|(_, marker)| marker)
                    },
                    retained,
                );
                slot.counters.failed.fetch_add(1, Ordering::Relaxed);
                return Err(match error {
                    Ok(Err(error)) => format!("submitting Flash prompt checkpoint: {error}"),
                    _ => "Flash prompt checkpoint submission panicked".into(),
                });
            }
        };
        copies.pending = Some(PromptCopy {
            id,
            restore,
            began,
            scope: Arc::clone(scope),
            retained: Unsettled::new(Some(marker), retained),
            #[cfg(feature = "test-oracles")]
            tail_slot,
        });
        let address = Arc::clone(&copies.address);
        let inbox = copies.inbox.clone();
        let tasks = Arc::clone(&core.tasks);
        let check = Arc::clone(&tasks);
        let task = transition(
            Kind::FlashPrefixRepair,
            0,
            queued,
            move |_| check.confirmed(marker),
            move |result, confirmed| {
                let event = TaggedRetirement::Checkpoint(CheckpointRetired {
                    id,
                    confirmed: confirmed == Some(true),
                    result,
                });
                if let Some(mailbox) = address.mailbox() {
                    if inbox.offer(event).is_ok() {
                        mailbox.notify_posted_from_frame();
                    } else {
                        log::error!("the Flash retirement inbox refused a prompt checkpoint");
                    }
                }
            },
        );
        let _ = tasks.after(marker, task);
        Ok(Some(id))
    }

    fn settle_checkpoint(&mut self, event: CheckpointRetired, publish: bool) -> Result<u32, String> {
        let Some(copies) = &mut self.prompt_copies else {
            return Err("Flash prompt checkpoint is disabled".into());
        };
        let Some(copy) = copies.pending.take_if(|copy| copy.id == event.id) else {
            return Err("Flash prompt checkpoint retirement has no matching copy".into());
        };
        let slot = &mut copies.slot;
        if !event.confirmed || self.core.gpu.poisoned().is_some() {
            copies.failed = Some(copy.retained);
            slot.counters.failed.fetch_add(1, Ordering::Relaxed);
            return Err("Flash prompt checkpoint did not receive device confirmation".into());
        }
        copy.retained.release();
        if !publish || event.result.is_err() {
            if copy.restore {
                self.state.discard();
            }
            if event.result.is_err() {
                slot.counters.failed.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(0);
        }
        let elapsed = copy.began.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        if copy.restore {
            let rows = self.state.commit(&slot.context).map_err(|error| error.to_string())?;
            self.needs_reset = false;
            #[cfg(feature = "test-oracles")]
            slot.counters.restored_tail.store(copy.tail_slot + 1, Ordering::Release);
            slot.counters.hits.fetch_add(1, Ordering::Relaxed);
            slot.counters.restore_nanos.fetch_add(elapsed, Ordering::Relaxed);
            slot.counters
                .restored_tokens
                .fetch_add(u64::from(rows), Ordering::Relaxed);
            Ok(rows)
        } else {
            slot.key.publish(&copy.scope);
            #[cfg(feature = "test-oracles")]
            slot.counters.captured_tail.store(copy.tail_slot + 1, Ordering::Release);
            slot.counters.live.store(true, Ordering::Relaxed);
            slot.counters.captures.fetch_add(1, Ordering::Relaxed);
            slot.counters.capture_nanos.fetch_add(elapsed, Ordering::Relaxed);
            Ok(0)
        }
    }

    fn finish_request(&mut self) {
        if let Some(chain) = self.lookahead.as_mut().and_then(|lookahead| lookahead.chain.as_mut()) {
            chain.clear();
        }
    }

    fn drain_external_at_shutdown(&mut self) -> bool {
        if self
            .lookahead
            .as_ref()
            .is_some_and(|lookahead| lookahead.allowance.quarantined())
        {
            log::error!("an unreturned prepared PLE disk slot prevents confirmed release");
            return false;
        }
        self.drain_owner_lane_at_shutdown()
    }

    fn discard(&mut self) {
        if let Some(chain) = self.lookahead.as_mut().and_then(|lookahead| lookahead.chain.as_mut()) {
            chain.clear();
        }
        if self.failed_preparation.is_some()
            || self.failed_repair.is_some()
            || self
                .prompt_copies
                .as_ref()
                .is_some_and(|copy| copy.failed.is_some() || copy.pending.is_some())
        {
            return;
        }
        if !self
            .verifier
            .as_ref()
            .is_some_and(|verifier| verifier.progress.is_some())
        {
            self.finish_preparation(false);
            self.flight = None;
            if self.failed_preparation.is_some() {
                self.needs_reset = true;
            } else {
                self.state.discard();
            }
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/flash/device_retirement.rs"]
mod retirement_tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/static_graph.rs"]
mod static_graph_tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/ple/lookahead_slot.rs"]
mod lookahead_slot_tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/device_memory.rs"]
mod memory_tests;
