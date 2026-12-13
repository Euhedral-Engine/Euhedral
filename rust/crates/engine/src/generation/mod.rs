//! Generation: prefill, greedy decode and teacher-forced decoding on the engine's sequences.
//!
//! [`EngineRuntime::generate`](crate::EngineRuntime::generate) starts a greedy request and
//! [`EngineRuntime::teacher_forced`](crate::EngineRuntime::teacher_forced) a teacher-forced run, each on an idle
//! sequence from the pool. Both are carried by the sequence's owner (one for each sequence), which sits in a [`Mailbox`](mailbox::Mailbox): the frames that tell it something (a quantum
//! concluded, a logits row arrived, a parked quantum's lane work ran) post the message and run the owner's turn on their
//! own worker if no other turn runs. The caller is told through its listener or sink, on a worker, and waits on a
//! hand-off of its own.

mod acceptance;
mod conclusion;
mod constraint;
mod dflash2;
mod draft_length;
mod hidden;
mod listener;
mod mailbox;
mod mtp;
mod order;
mod pool;
mod prefix_plan;
mod request;
mod sampled;
mod source;
mod teacher_forced;

use std::fmt::{self, Formatter};
use std::sync::Arc;
#[cfg(feature = "test-oracles")]
use std::sync::OnceLock;
#[cfg(feature = "test-oracles")]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use euhedral_data_structures::queues::MpscQueue;
use euhedral_graph::Slot;
use euhedral_inference_cuda::{CudaLibrary, DevicePtr};
use euhedral_inference_edrl::WeightFormat;
use euhedral_memory::Claim;

use crate::error::EngineError;
use crate::pass_assembler::PassStatistics;
use crate::plan::views::BLOCK_ROWS;
use crate::plan::{Formats, Plan, StageKind, StagingRing, View};
use crate::prefix::{CacheSpec, Copier, PrefixCacheHandle, PrefixCacheStats, open_prefix_cache_claimed};
#[cfg(feature = "test-oracles")]
use crate::quantum::body_fault::{BodyFault, Defect, HoldEvent, RunSnapshot, Sighting};
use crate::quantum::{Executor, Preparer};
use crate::residency::weights::Weights;
use crate::runtime::{Core, STAGE_RING_QUANTA};
use crate::stages::{Retired, Retirement};
use crate::state::SequenceState;
pub use acceptance::{Accepted, accept, accept_tokens};
pub use constraint::{ConstraintError, ReasoningConstraint, TokenConstraint};
pub use draft_length::{DraftLength, DraftLengthError, MAX_DRAFTS};
#[cfg(feature = "test-oracles")]
use euhedral_gpu::GraphStats;
use euhedral_inference_model::config::ModelConfig;
use euhedral_inference_model::config::POSITION_GRANULE;
use euhedral_inference_model::config::Speculation as ArtifactSpeculation;
use euhedral_inference_model::formats::{Nvfp4Linear, Q3Linear, TrellisLinear};
use euhedral_inference_model::residency::offload::StagingGeometry;
use euhedral_inference_model::residency::planner::ResidencyPlan;
use euhedral_inference_model::state::SequenceId;
use euhedral_inference_model::weights::{LayerIndex, Role};
use euhedral_inference_model::workspace::Workspace;
use euhedral_inference_model::workspace_layout::{input_records, input_records_for};
pub use hidden::HiddenSink;
pub use listener::GenerationListener;
pub(crate) use mailbox::OPERATION_BOUND;
pub use mailbox::Spawn;
pub(crate) use mailbox::{Address, Mailbox, Turn};
use order::{Order, PassCaps, Reply};
use pool::{Lease, SequencePool};
pub use request::{
    AdmissionError, CancelHandle, FinishReason, GenerationOutcome, GenerationRequest, QuantumEvent, Speculation,
    Verification,
};
pub(crate) use source::GREEDY_DEPTH;
use source::{Audience, Drafts, Message, Owner, Rejected, Shared, StartFailed};
pub use teacher_forced::LogitsSink;

/// Completes `place` with the quantum that retired, which concludes once the quanta admitted before it did. A quantum
/// is refused at its start without a place, so a missing one is a fault, logged.
fn complete(place: Option<Slot<Retirement>>, retired: Retired) {
    match place {
        Some(place) => place.complete(Retirement::Quantum(Box::new(retired))),
        None => log::error!(
            "a {:?} quantum retired with no place in its sequence's order",
            retired.kind
        ),
    }
}

/// Completes each segment's place, in segment order, once, with what `retired` makes of that segment from the item `kept`
/// holds for it: a segment's item stays its own whatever other segments have no place. A segment with no place is
/// skipped (it would have been refused at its start).
fn complete_each<T: Send + 'static, K>(
    places: Vec<Option<Slot<T>>>,
    kept: Vec<K>,
    mut retired: impl FnMut(usize, K) -> T,
) {
    for (segment, (place, kept)) in places.into_iter().zip(kept).enumerate() {
        match place {
            Some(place) => place.complete(retired(segment, kept)),
            None => log::error!("segment {segment} of a pass retired with no place in its sequence's order"),
        }
    }
}

/// Why a request is refused once the owner is closed.
fn closed_error() -> AdmissionError {
    AdmissionError::Engine("the engine is closed".to_string())
}

/// The owner a request may begin on: none once the engine stops, so that the request is refused as one that found the
/// owner closed.
fn unless_closing<'a, T>(closing: &AtomicBool, owner: Option<&'a mut T>) -> Option<&'a mut T> {
    owner.filter(|_| !closing.load(Ordering::SeqCst))
}

/// A request that found the owner closed.
fn closed(audience: Audience) -> Rejected {
    Rejected::new(closed_error(), audience)
}

/// What the engine keeps for generating: the plan's graphs on the runtime's lanes, and the owner of the sequence.
pub(crate) struct Generation {
    shared: Arc<Shared>,
    /// The owner, and the messages posted to it.
    mailbox: Arc<Mailbox<Owner>>,
}

impl fmt::Debug for Generation {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Generation").finish_non_exhaustive()
    }
}

/// The staging ring of a plan whose weights are staged, over the device buffer at `base`: `None` when nothing is
/// staged. A ring with no buffer, or a plan that stages with no pinned host arena to copy from, is an error.
pub fn staging_ring(
    geometry: Option<StagingGeometry>,
    base: Option<DevicePtr>,
    has_host_arena: bool,
) -> Result<Option<StagingRing>, String> {
    let Some(geometry) = geometry else {
        return Ok(None);
    };
    let base = base.ok_or_else(|| "the plan stages weights and the engine allocated no staging ring".to_string())?;
    if !has_host_arena {
        return Err("the plan stages weights and holds no pinned host arena to copy them from".to_string());
    }
    Ok(Some(StagingRing {
        base,
        slots: geometry.slots,
        slot_bytes: geometry.slot_bytes,
    }))
}

/// Whether the rings of `ring` events hold the markers `sequences` sequences of `plan` keep in flight, on the stage lanes
/// and on the staging lane. The error names the lane.
pub fn check_marker_rings(plan: &Plan, sequences: usize, ring: usize) -> Result<(), String> {
    for (needed, what) in [
        (markers_in_flight(plan, sequences, false), "stage"),
        (markers_in_flight(plan, sequences, true), "staging"),
    ] {
        if needed > ring {
            return Err(format!(
                "the quanta in flight of {sequences} sequences record {needed} markers on a {what} lane and the \
                 lanes' rings of {ring} events do not hold them"
            ));
        }
    }
    Ok(())
}

/// The markers a lane's ring must hold for `sequences` sequences of `plan`: those of the stages that run on it. A
/// quantum records a marker per stage, so the stage lanes hold the compute stages (`transfers` false) and the staging
/// lane the weight transfers (`transfers` true), which the unstaged stage bound the rings are sized from does not count.
pub fn markers_in_flight(plan: &Plan, sequences: usize, transfers: bool) -> usize {
    let stages_of = |view: View| {
        plan.stages(view).map_or(0, |entries| {
            entries
                .iter()
                .filter(|entry| (entry.kind == StageKind::WeightTransfer) == transfers)
                .count()
        })
    };
    let biggest = [
        View::Decode,
        View::PrefillChunk,
        View::Verify { rows: 2 },
        View::Draft { rows: 1 },
    ]
    .into_iter()
    .map(stages_of)
    .max()
    .unwrap_or(0);
    // A greedy request keeps a few quanta in flight; a speculative step keeps its catch-up, drafts and verification,
    // and the owner prepares one more behind them.
    let step = if plan.drafts() {
        stages_of(View::Verify {
            rows: plan.verified_rows(),
        }) + stages_of(View::Draft { rows: 1 }) * plan.verified_rows()
            + stages_of(View::Context { rows: 1 })
            + stages_of(View::Block)
            + biggest
    } else {
        0
    };
    // Every sequence keeps that many in flight on the same lanes.
    (biggest * STAGE_RING_QUANTA).max(step) * sequences.max(1)
}

impl Generation {
    /// Builds the plan of the loaded model and the graphs of its views, and makes `sequence`, numbered `id`, their
    /// owner's. `address` is where the owner will be (the workspace's owner tells it of quanta that did not start), and
    /// `order` is the engine's, shared by every sequence; `sequences` is how many sequences the engine runs, which the
    /// lanes' rings must hold the quanta of. A refused plan gives the sequence back. `draft_ids` are the token ids of
    /// the draft head's rows, which an artifact with a draft layer needs to speculate.
    #[allow(
        clippy::too_many_arguments,
        reason = "the startup's state, and where this sequence sits in the engine"
    )]
    fn new(
        core: &Arc<Core>,
        config: &Arc<ModelConfig>,
        residency: &ResidencyPlan,
        weights: &Weights,
        workspace: &Arc<Workspace>,
        sequence: SequenceState,
        id: SequenceId,
        address: Arc<Address<Owner>>,
        order: &Arc<Order<Executor>>,
        sequences: usize,
        draft_ids: Option<Arc<[u32]>>,
        prefix: Option<PrefixCacheHandle>,
    ) -> Result<Generation, Box<(EngineError, SequenceState)>> {
        let capacity = sequence.kv.planned_rows().min(residency.max_context_tokens as u64);
        // An unbounded queue, whose chunk holds the messages the protocol has in flight: the quanta in flight retire into
        // it, a teacher-forced step posts one row, and a parked quantum posts that its lane work ran. Offering to it
        // cannot fail, so no message is ever dropped.
        let queue = MpscQueue::<Message>::new(GREEDY_DEPTH + 4);
        let (producer, inbox) = (queue.producer(), queue.consumer());
        let copies = prefix.as_ref().map(|_| (id, Arc::clone(order)));
        let executor = match Self::executor(core, config, residency, weights, order, sequences, copies) {
            Ok(executor) => executor,
            Err(error) => return Err(Box::new((error, sequence))),
        };
        let drafts = match (draft_ids, weights.get(LayerIndex::GLOBAL, Role::DraftTokenIds)) {
            (Some(token_ids), Some(device)) if residency.draft_depth > 0 && sequence.mtp_kv.is_some() => Some(Drafts {
                token_ids,
                device_token_ids: device.ptr,
                depth: residency.draft_depth,
            }),
            _ => None,
        };
        let dflash2 = if residency.drafts_with() == ArtifactSpeculation::Dflash2 {
            let drafter = config
                .dflash2
                .as_ref()
                .filter(|_| sequence.device.scratch.drafter().is_some())
                .ok_or_else(|| {
                    EngineError::Runtime("the plan drafts with DFlash2 but the sequence has no drafter state".into())
                });
            match drafter {
                Ok(drafter) if drafter.sliding_window < residency.rows.rows as usize => {
                    let why = format!(
                        "a prompt chunk of {} rows is longer than the drafter's window of {} rows, which one context update takes whole",
                        residency.rows.rows, drafter.sliding_window
                    );
                    return Err(Box::new((EngineError::Runtime(why), sequence)));
                }
                Ok(drafter) if drafter.block_size != BLOCK_ROWS => {
                    let why = format!(
                        "the drafter's block of {} rows is not the {BLOCK_ROWS} the plan runs",
                        drafter.block_size
                    );
                    return Err(Box::new((EngineError::Runtime(why), sequence)));
                }
                Ok(_) => Some(residency.draft_depth),
                Err(error) => return Err(Box::new((error, sequence))),
            }
        } else {
            None
        };
        let shared = Arc::new(Shared {
            core: Arc::clone(core),
            config: Arc::clone(config),
            workspace: Arc::clone(workspace),
            executor: Arc::new(executor),
            order: Arc::clone(order),
            address: Arc::clone(&address),
            chunk: residency.rows.rows as usize,
            capacity,
            drafts,
            dflash2,
            prefix,
            closing: AtomicBool::new(false),
            #[cfg(feature = "test-oracles")]
            panic_after_admissions: AtomicU64::new(u64::MAX),
            #[cfg(feature = "test-oracles")]
            settle_after_speculation: AtomicBool::new(false),
            #[cfg(feature = "test-oracles")]
            #[allow(
                clippy::disallowed_types,
                clippy::disallowed_methods,
                clippy::absolute_paths,
                reason = "a test hook set before a request and read by its owner"
            )]
            cut_plan: std::sync::Mutex::new(Vec::new()),
            #[cfg(feature = "test-oracles")]
            copy_admitted: OnceLock::new(),
            #[cfg(feature = "test-oracles")]
            restore_reserved: OnceLock::new(),
            #[cfg(feature = "test-oracles")]
            quantum_admitted: OnceLock::new(),
        });
        let mailbox = Arc::new(Mailbox::new(
            Owner::new(Arc::clone(&shared), id, sequence, inbox),
            producer,
            Self::spawner(core),
        ));
        address.set(&mailbox);
        Ok(Generation { shared, mailbox })
    }

    /// A frame that drives an owner's mailbox from a thread that must not run its turn, or after a frame's turns are
    /// used: unordered (a random routing hash), so that it may run on any worker, and so that no two owners' frames
    /// share a chain.
    pub(crate) fn spawner(core: &Arc<Core>) -> Spawn {
        let tasks = Arc::clone(&core.tasks);
        Box::new(move |work| tasks.unordered(work))
    }

    /// The stage graphs of the model's plan, whose quanta retire into the owner's mailbox.
    #[allow(
        clippy::too_many_arguments,
        reason = "the startup's state, and where this sequence sits in the engine"
    )]
    fn executor(
        core: &Arc<Core>,
        config: &Arc<ModelConfig>,
        residency: &ResidencyPlan,
        weights: &Weights,
        order: &Arc<Order<Executor>>,
        sequences: usize,
        copies: Option<(SequenceId, Arc<Order<Executor>>)>,
    ) -> Result<Executor, EngineError> {
        let library: &Arc<CudaLibrary> = &core.library;
        let mut formats = Formats::new(
            Arc::new(TrellisLinear::from_settings(
                &core.settings.kernels.trellis,
                library.device().sm_count,
                residency.rows.rows as usize,
            )),
            Arc::new(
                Nvfp4Linear::new(library).with_single_term(
                    &core.settings.kernels.nvfp4_single_term,
                    weights
                        .iter()
                        .filter(|(_, weight)| weight.format == WeightFormat::Nvfp4)
                        .map(|(_, weight)| weight.name.as_str()),
                ),
            ),
        );
        // The grouped format asks the device for its FP8 route, which compiles a module: only an artifact that has
        // grouped tensors pays for it.
        if residency.device.iter().any(|placement| {
            matches!(
                placement.format,
                WeightFormat::Q3G64Fp16 | WeightFormat::Q4G64Fp16 | WeightFormat::Q5G64Fp16
            )
        }) {
            formats = formats.with_grouped(Arc::new(Q3Linear::new(library)));
        }
        // The staging ring and the lane its transfers run on, when the plan holds weights that are staged.
        let ring = staging_ring(
            residency.offload.staging,
            weights.staging_base(),
            weights.host_arena().is_some(),
        )
        .map_err(EngineError::Runtime)?;
        let plan = Plan::build_tiered(
            config,
            weights,
            residency,
            &formats,
            ring.as_ref(),
            ring.as_ref().map(|_| core.staging_lane_id()),
            weights.disk_tier(),
        )
        .map_err(|error| EngineError::Runtime(format!("the execution plan: {error}")))?;
        if plan.fan_out_width() > core.compute_lanes() {
            return Err(EngineError::Runtime(format!(
                "the plan's graphs fan out {} wide and the engine made {} lanes for them",
                plan.fan_out_width(),
                core.compute_lanes()
            )));
        }
        check_marker_rings(&plan, sequences, core.stage_ring()).map_err(EngineError::Runtime)?;
        let seat = core.graph_seat();
        let passes = Arc::clone(order);
        let executor = Executor::new(
            Arc::new(plan),
            &seat,
            core.compute_lanes(),
            Arc::clone(&core.gpu),
            core.settings.kernels.graphs.captures_per_view as usize,
            move |mut quantum, outcome| {
                let mut places = quantum.take_places();
                if quantum.segments().len() < 2 {
                    // Concludes in its sequence's order, on this thread if it is the one that finds the quantum's turn.
                    complete(places.pop().flatten(), Retired::whole(quantum, outcome));
                    return;
                }
                // A pass of several sequences: the workspace's owner is told first (what waits behind the pass starts, and
                // the passes' rule hears of it), then each member's part concludes in its own sequence's order.
                passes.pass_retired(quantum.id());
                let leases = quantum.take_leases();
                let guards = quantum.take_flights();
                let batch = Arc::new(quantum);
                let kept: Vec<_> = leases.into_iter().zip(guards).collect();
                complete_each(places, kept, |segment, (lease, guard)| {
                    Retirement::Quantum(Box::new(Retired::part(&batch, segment, lease, guard, &outcome)))
                });
            },
        )
        .map_err(|error| EngineError::Runtime(format!("the stage graphs: {error:?}")))?
        .with_preparer(Preparer::new(
            core.lane_table().clone(),
            Arc::clone(&core.pool),
            Arc::clone(core.owner_lane()),
        ));
        let Some((sequence, order)) = copies else {
            core.teardown.hold_layers(executor.layers());
            return Ok(executor);
        };
        // The sequence's own transfer lane (sequences share them when there are fewer lanes than sequences), so that
        // one sequence's restore does not wait behind another's capture on a lane they would not share.
        let lane = core.transfer_lane_id(sequence.0 % core.copy_lanes(residency.offload.staging.is_some()));
        // The workspace's order is told when a copy job ends, so that what waits behind it may start.
        let ended = Box::new(move |serial| order.retired(sequence, serial));
        let copier = Copier::new(&seat, core.lane_table().clone(), lane, ended)
            .map_err(|error| EngineError::Runtime(format!("the prefix cache's copy graph: {error:?}")))?;
        let executor = executor.with_copier(copier);
        core.teardown.hold_layers(executor.layers());
        Ok(executor)
    }

    /// Starts `request` on this sequence, which `lease` holds until the request ends.
    fn generate(&self, request: GenerationRequest, cancel: CancelHandle, lease: Lease) -> Result<(), AdmissionError> {
        self.start(move |owner| match owner {
            Some(owner) => owner.begin(request, cancel, lease),
            None => Err(closed(Audience::Greedy(request.listener))),
        })
    }

    /// Starts `request` on this sequence, which hands every row's hidden state to `sink`.
    fn generate_hidden(
        &self,
        request: GenerationRequest,
        sink: Box<dyn HiddenSink>,
        cancel: CancelHandle,
        lease: Lease,
    ) -> Result<(), AdmissionError> {
        self.start(move |owner| match owner {
            Some(owner) => owner.begin_with(request, cancel, lease, Some(sink)),
            None => Err(closed(Audience::Greedy(request.listener))),
        })
    }

    /// Starts a teacher-forced run on this sequence.
    fn teacher_forced(
        &self,
        prefix: Vec<u32>,
        forced: Vec<u32>,
        rows: usize,
        sink: Box<dyn LogitsSink>,
        lease: Lease,
    ) -> Result<(), AdmissionError> {
        self.start(move |owner| match owner {
            Some(owner) => owner.begin_forced(prefix, forced, rows, sink, lease),
            None => Err(closed(Audience::Forced(sink))),
        })
    }

    /// Starts the request `begin` makes. Whether it is admitted was decided by the pool that gave the sequence, never by
    /// whether a turn holds the claim. With the claim free the answer is the return value, and
    /// the first turn runs on a worker, never on the caller's thread. With the claim held the request is posted to the
    /// owner and this returns `Ok` at once (no wait: a listener calls this from a worker); a request the owner then
    /// refuses has its listener or sink told, as a failed outcome, after the claim is released.
    fn start(
        &self,
        begin: impl FnOnce(Option<&mut Owner>) -> Result<(), Rejected> + Send + 'static,
    ) -> Result<(), AdmissionError> {
        // A request that begins once the engine stops is refused as a closed one: the stop's cancel is an operation on
        // the owner, so whatever begins after it sees the flag.
        let shared = Arc::clone(&self.shared);
        let begin = move |owner: Option<&mut Owner>| begin(unless_closing(&shared.closing, owner));
        let mut begin = Some(begin);
        let inline = self
            .mailbox
            .try_with(|owner| begin.take().map_or(Ok(()), |begin| begin(Some(owner))));
        match inline {
            Ok(Some(started)) => {
                let started = started.map_err(|rejected| rejected.error);
                if started.is_ok() && !self.mailbox.nudge() {
                    // No worker will take frames: the request would never run. Give it up; applied whoever holds the
                    // claim.
                    self.mailbox.tell(Owner::withdraw);
                    return Err(AdmissionError::Engine("the engine is shutting down".to_string()));
                }
                started
            }
            // The owner is closed: the caller learns from the error.
            Ok(None) => Err(closed_error()),
            Err(_) => {
                let Some(begin) = begin else {
                    return Err(closed_error());
                };
                self.mailbox.defer(move |owner| match owner {
                    Some(owner) => {
                        if let Err(rejected) = begin(Some(owner)) {
                            owner.reject(rejected);
                        }
                        Vec::new()
                    }
                    // Closed while the request waited: its audience is told, once, with the other outcomes.
                    None => begin(None).err().map(Rejected::into_finished).into_iter().collect(),
                });
                Ok(())
            }
        }
    }

    /// The test hook: the owner panics at the end of the turn in which a request has admitted `quanta` quanta.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn panic_after_admissions(&self, quanta: u64) {
        self.shared.panic_after_admissions.store(quanta, Ordering::Release);
    }

    /// The test hook: a speculative request ends with a decode quantum that feeds its last token.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn settle_after_speculation(&self, settle: bool) {
        self.shared.settle_after_speculation.store(settle, Ordering::Release);
    }

    /// The test hook: the prompt's first chunks have these sizes.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn cut_plan(&self, plan: &[usize]) {
        if let Ok(mut held) = self.shared.cut_plan.lock() {
            *held = plan.to_vec();
        }
    }

    /// The test hook: the engine records no graphs from now on. Only while no request runs.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn disable_graphs(&self) -> bool {
        self.mailbox.ask(true, Owner::disable_graphs).is_some()
    }

    /// Looks at the sequence while no request holds it: `None` only while one does (or the engine is closed), never
    /// because a turn holds the claim at the moment. Waits at most the mailbox's bound: not for a lattice worker.
    pub(crate) fn inspect<R: Send + 'static>(
        &self,
        read: impl FnOnce(&SequenceState) -> R + Send + 'static,
    ) -> Option<R> {
        self.mailbox.ask(true, move |owner| read(owner.sequence()))
    }

    /// Ends the sequence. Nothing may be running: with a request in flight the sequence stays allocated, and says so.
    /// `false` then.
    fn close(&self) -> bool {
        match self.mailbox.close() {
            Some(owner) => {
                owner.close();
                true
            }
            None => {
                log::error!("a generation is running at shutdown: the sequence's device memory stays allocated");
                false
            }
        }
    }

    /// Takes the sequence back from an owner that has run nothing.
    fn take_sequence(&self) -> Option<SequenceState> {
        self.mailbox.close().map(Owner::release)
    }
}

/// Whether the requests draft with the MTP layer: the plan drafts with it (`drafts_with`) and the draft head's token
/// ids are there (`token_ids`), without which no sequence drafts.
fn mtp_requests_draft(drafts_with: ArtifactSpeculation, token_ids: bool) -> bool {
    drafts_with == ArtifactSpeculation::Mtp && token_ids
}

/// Opens the prefix cache the plan granted memory for, once for the engine; `None` (and why, once, in the log) when the
/// engine cannot use it ([`cache_off`]). A drafting request stores and restores its drafter's state
/// with the target's (the MTP cache, or the DFlash2 rings), so an engine whose drafter cannot be stored in one checkpoint opens no cache; `mtp` is whether the
/// requests draft with the MTP layer, and an engine whose requests never draft is sized for base state alone. Nothing is
/// opened, and nothing is logged, when the plan granted no memory (`prefix-cache.size: 0`).
fn open_cache(
    core: &Arc<Core>,
    config: &Arc<ModelConfig>,
    residency: &ResidencyPlan,
    mtp: bool,
    claim: Option<Claim>,
) -> Option<PrefixCacheHandle> {
    if residency.prefix_cache_bytes == 0 {
        return None;
    }
    let claim = claim?;
    let settings = core.settings.prefix_cache;
    if let Some(why) = cache_off(residency.rows.rows, residency.prefill_partials_bytes) {
        log::warn!("the prefix cache is off: {why}");
        return None;
    }
    let spec = CacheSpec {
        library: &core.library,
        config,
        drafter: config
            .dflash2
            .as_ref()
            .filter(|_| residency.drafts_with() == ArtifactSpeculation::Dflash2),
        mtp,
        format: residency.kv_format,
        settings,
        granted: residency.prefix_cache_bytes,
        device_tokens: u32::try_from(residency.kv_device_tokens).unwrap_or(u32::MAX),
    };
    open_prefix_cache_claimed(spec, Generation::spawner(core), claim)
}

/// Why an engine cannot keep a prefix cache ([`cache_off`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheOff {
    /// The prefill chunk, in tokens, is not a whole number of checkpoint granules.
    Chunk(u64),
    /// The folded prefill attention does not serve the model or the numerics: prompt attention depends on the cut.
    NoFold,
}

impl fmt::Display for CacheOff {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            CacheOff::Chunk(chunk) => write!(
                formatter,
                "the prefill chunk is {chunk} tokens, and it must be a multiple of {POSITION_GRANULE}, the granule of a checkpoint's position"
            ),
            CacheOff::NoFold => write!(
                formatter,
                "the folded prefill attention does not serve this model or numerics (exact numerics, or more than 6 query heads per KV head), so prompt attention depends on the chunk cut and a restore would not be a cold run's"
            ),
        }
    }
}

/// Why an engine with a prefill chunk of `chunk` tokens and `partials` bytes of folded prefill state per sequence
/// cannot keep a prefix cache, or `None` when it can. A restore is a cold run's only when the chunk is a whole number of
/// checkpoint granules and the prompt's attention folds (`partials` is not 0).
fn cache_off(chunk: u64, partials: u64) -> Option<CacheOff> {
    if chunk == 0 || !chunk.is_multiple_of(u64::from(POSITION_GRANULE)) {
        return Some(CacheOff::Chunk(chunk));
    }
    if partials == 0 {
        return Some(CacheOff::NoFold);
    }
    None
}

/// The engine's sequences, each with an owner of its own, the pool that says which of them is idle, and the one order
/// they share on the workspace.
pub(crate) struct Generations {
    generations: Vec<Generation>,
    pool: SequencePool,
    order: Arc<Order<Executor>>,
    /// The prefix cache the sequences share; `None` when it is off (see `open_cache`).
    prefix: Option<PrefixCacheHandle>,
    /// A test hook: the next request admitted arms the owner's panic after this many admissions.
    #[cfg(feature = "test-oracles")]
    panic_next: AtomicU64,
}

impl fmt::Debug for Generations {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Generations")
            .field("sequences", &self.generations.len())
            .finish_non_exhaustive()
    }
}

impl Generations {
    /// Builds an owner and the graphs of the model's plan for each of `sequences`, and the one order they share. A
    /// refused plan gives every sequence back.
    #[allow(clippy::too_many_arguments, reason = "the startup's state, moved into the owners")]
    pub(crate) fn new(
        core: &Arc<Core>,
        config: &Arc<ModelConfig>,
        residency: &ResidencyPlan,
        weights: &Weights,
        workspace: &Arc<Workspace>,
        sequences: Vec<SequenceState>,
        draft_ids: Option<Arc<[u32]>>,
        prefix_claim: Option<Claim>,
    ) -> Result<Generations, Box<(EngineError, Vec<SequenceState>)>> {
        assert!(
            workspace.records() as u64 >= input_records_for(residency.draft_depth, sequences.len()),
            "the workspace holds input records for every sequence"
        );
        // The owners' addresses exist before the owners do: the workspace's owner tells each of its sequence's quanta
        // that did not start.
        let addresses: Vec<Arc<Address<Owner>>> = sequences.iter().map(|_| Address::new()).collect();
        let replies: Vec<Reply> = addresses
            .iter()
            .map(|address| {
                let told = Arc::clone(address);
                Box::new(move |serial, error| {
                    told.post(Message::StartFailed(Box::new(StartFailed { serial, error })));
                }) as Reply
            })
            .collect();
        let caps = match PassCaps::new(residency.pass_rows, residency.pass_parts) {
            Ok(caps) => caps,
            Err(why) => return Err(Box::new((EngineError::Runtime(why), sequences))),
        };
        // The engine has one workspace, so every sequence uses slot 0.
        let slots = vec![0; replies.len()];
        let order = match Order::new(
            replies,
            slots,
            1,
            input_records(residency.draft_depth) as usize,
            caps,
            Generation::spawner(core),
        ) {
            Ok(order) => Arc::new(order),
            Err(why) => return Err(Box::new((EngineError::Runtime(why), sequences))),
        };
        let count = sequences.len();
        let mtp_drafts = mtp_requests_draft(residency.drafts_with(), draft_ids.is_some());
        let prefix = open_cache(core, config, residency, mtp_drafts, prefix_claim);
        let mut generations: Vec<Generation> = Vec::with_capacity(count);
        let mut waiting = sequences.into_iter().zip(addresses).enumerate();
        while let Some((index, (sequence, address))) = waiting.next() {
            let built = Generation::new(
                core,
                config,
                residency,
                weights,
                workspace,
                sequence,
                SequenceId(index),
                address,
                &order,
                count,
                draft_ids.clone(),
                prefix.clone(),
            );
            match built {
                Ok(generation) => generations.push(generation),
                Err(refused) => {
                    let (error, sequence) = *refused;
                    let mut back: Vec<SequenceState> =
                        generations.iter().filter_map(Generation::take_sequence).collect();
                    back.push(sequence);
                    back.extend(waiting.map(|(_, (sequence, _))| sequence));
                    if let Some(cache) = &prefix {
                        // The lattice runs and nothing was submitted: the wait ends when a worker runs the shut.
                        cache.close(OPERATION_BOUND);
                    }
                    drop(order.close());
                    return Err(Box::new((error, back)));
                }
            }
        }
        Ok(Generations {
            pool: SequencePool::new(count),
            generations,
            order,
            prefix,
            #[cfg(feature = "test-oracles")]
            panic_next: AtomicU64::new(u64::MAX),
        })
    }

    /// The number of sequences.
    pub(crate) fn sequences(&self) -> usize {
        self.generations.len()
    }

    /// Takes an idle sequence, or refuses with `Busy` when every sequence runs a generation.
    fn take(&self) -> Result<(&Generation, Lease), AdmissionError> {
        let (id, lease) = self.pool.take().ok_or(AdmissionError::Busy)?;
        let generation = &self.generations[id.0];
        #[cfg(feature = "test-oracles")]
        {
            let quanta = self.panic_next.swap(u64::MAX, Ordering::AcqRel);
            if quanta != u64::MAX {
                generation.panic_after_admissions(quanta);
            }
        }
        Ok((generation, lease))
    }

    /// Starts `request` on an idle sequence.
    pub(crate) fn generate(&self, request: GenerationRequest, cancel: CancelHandle) -> Result<(), AdmissionError> {
        let (generation, lease) = self.take()?;
        generation.generate(request, cancel, lease)
    }

    /// Starts `request` on an idle sequence, which hands the hidden state of every row it runs to `sink`.
    pub(crate) fn generate_hidden(
        &self,
        request: GenerationRequest,
        sink: Box<dyn HiddenSink>,
        cancel: CancelHandle,
    ) -> Result<(), AdmissionError> {
        let (generation, lease) = self.take()?;
        generation.generate_hidden(request, sink, cancel, lease)
    }

    /// What the engine's shared passes did.
    pub(crate) fn pass_statistics(&self) -> PassStatistics {
        self.order.statistics()
    }

    /// The prefix cache's counters; `None` when the cache is off.
    pub(crate) fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        self.prefix.as_ref().map(PrefixCacheHandle::stats)
    }

    /// Starts a teacher-forced run on an idle sequence.
    pub(crate) fn teacher_forced(
        &self,
        prefix: Vec<u32>,
        forced: Vec<u32>,
        rows: usize,
        sink: Box<dyn LogitsSink>,
    ) -> Result<(), AdmissionError> {
        let (generation, lease) = self.take()?;
        generation.teacher_forced(prefix, forced, rows, sink, lease)
    }

    /// The test hook: the owner of the sequence the next request takes panics at the end of the turn in which that
    /// request has admitted `quanta` quanta.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn panic_after_admissions(&self, quanta: u64) {
        self.panic_next.store(quanta, Ordering::Release);
    }

    /// The test hook: a speculative request ends with a decode quantum that feeds its last token.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn settle_after_speculation(&self, settle: bool) {
        for generation in &self.generations {
            generation.settle_after_speculation(settle);
        }
    }

    /// The test hook: the prompt's first chunks have these sizes.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn cut_plan(&self, plan: &[usize]) {
        for generation in &self.generations {
            generation.cut_plan(plan);
        }
    }

    /// The test hook: `hook` is told of every prefix-cache copy job a sequence's owner admits.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn copy_admitted(&self, hook: Arc<dyn Fn(bool) + Send + Sync>) {
        for generation in &self.generations {
            let hook = Arc::clone(&hook);
            // A hook is set once per engine: the first one stays.
            let _ = generation
                .shared
                .copy_admitted
                .set(Box::new(move |restore| hook(restore)));
        }
    }

    /// The test hook: `hook` is told when a sequence's owner has reserved a restore's rows, before the cache plans it.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn restore_reserved(&self, hook: Arc<dyn Fn() + Send + Sync>) {
        for generation in &self.generations {
            let hook = Arc::clone(&hook);
            let _ = generation.shared.restore_reserved.set(Box::new(move || hook()));
        }
    }

    /// The test hook: `hook` is told of every quantum a sequence's owner admits, with its start position.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn quantum_admitted(&self, hook: Arc<dyn Fn(u64) + Send + Sync>) {
        for generation in &self.generations {
            let hook = Arc::clone(&hook);
            let _ = generation
                .shared
                .quantum_admitted
                .set(Box::new(move |start| hook(start)));
        }
    }

    /// The test hook: the next graph body of the first sequence that runs for a new key ends as `fault`.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn fail_body(&self, fault: BodyFault, sighting: Sighting, token: Option<&Arc<()>>) {
        if let Some(generation) = self.generations.first() {
            generation.shared.executor.body_faults().arm_at(fault, sighting, token);
        }
    }

    /// The test hook: the strong handles of the test's value at each event of the faulted quantum's hold, by sequence.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn body_held_counts(&self) -> Vec<Vec<usize>> {
        self.generations
            .iter()
            .map(|generation| generation.shared.executor.body_faults().held_counts())
            .collect()
    }

    /// The test hook: the graph cache around the faulted quantum's run, by sequence.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn run_snapshots(&self) -> Vec<Option<RunSnapshot>> {
        self.generations
            .iter()
            .map(|generation| generation.shared.executor.body_faults().run_snapshot())
            .collect()
    }

    /// The test hook: faults of the hook itself, by sequence.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn hook_defects(&self) -> Vec<Vec<Defect>> {
        self.generations
            .iter()
            .map(|generation| generation.shared.executor.body_faults().defects())
            .collect()
    }

    /// The test hook: what each sequence's graph cache counted, and how many graphs it holds.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn graph_counts(&self) -> Vec<(GraphStats, usize)> {
        self.generations
            .iter()
            .map(|generation| {
                let executor = &generation.shared.executor;
                (executor.graph_stats(), executor.graphs().0)
            })
            .collect()
    }

    /// The test hook: what became of the hold of the quantum a fault was applied to, by sequence.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn body_events(&self) -> Vec<Vec<HoldEvent>> {
        self.generations
            .iter()
            .map(|generation| generation.shared.executor.body_faults().events())
            .collect()
    }

    /// The test hook: no sequence records graphs from now on. Only while no request runs.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn disable_graphs(&self) -> bool {
        let disabled: Vec<bool> = self.generations.iter().map(Generation::disable_graphs).collect();
        disabled.into_iter().all(|disabled| disabled)
    }

    /// Looks at sequence `index` while no request holds it. `None` while one does, or when there is no such sequence.
    pub(crate) fn inspect<R: Send + 'static>(
        &self,
        index: usize,
        read: impl FnOnce(&SequenceState) -> R + Send + 'static,
    ) -> Option<R> {
        self.generations.get(index)?.inspect(read)
    }

    /// Cancels every request that runs and waits at most `bound` in all until each ended and its listener was told its
    /// last call (a request that ends in a stop is told `Cancelled`). Refuses new requests from now on. Runs while the
    /// lattice still works. `false` when the bound passed with a request still running, and the caller must not free
    /// what it uses; called from inside a turn it returns `false` at once. A request ends only when nothing of its
    /// sequence is in flight (`may_end`): a quantum or job whose guard never drops keeps it from ending, so this returns
    /// `false` at the bound, and the runtime's shutdown forgets the runtime and returns an error. For the engine's owner, outside the lattice.
    pub(crate) fn stop(&self, bound: Duration) -> bool {
        // Every owner is told to stop before any is waited for, so that the requests end side by side.
        let deadline = Instant::now() + bound;
        let idle: Vec<_> = self
            .generations
            .iter()
            .map(|generation| {
                generation.shared.closing.store(true, Ordering::SeqCst);
                generation.mailbox.stopping()
            })
            .collect();
        // A generation whose barrier could not be set (called from inside a turn) cannot be waited for: none is.
        if idle.iter().any(Option::is_none) {
            log::error!("a generation cannot be waited for from inside a turn at shutdown");
            return false;
        }
        let stopped = idle
            .into_iter()
            .flatten()
            .map(|idle| idle.wait(deadline.saturating_duration_since(Instant::now())).is_ok())
            .collect::<Vec<_>>()
            .into_iter()
            .all(|ended| ended);
        if !stopped {
            log::error!("a generation did not end within {bound:?} of the cancel at shutdown");
        }
        stopped
    }

    /// The first half of a forced close: refuses new requests and tells every owner to cancel what runs, without
    /// waiting for any. The cancel is an operation each owner runs when it next holds the claim, on a worker or, once
    /// the lattice is closed, in [`idle_now`](Generations::idle_now). For the engine's owner, before the lattice closes.
    pub(crate) fn refuse_and_cancel(&self) {
        for generation in &self.generations {
            generation.shared.closing.store(true, Ordering::SeqCst);
            drop(generation.mailbox.stopping());
        }
    }

    /// Whether every owner is idle right now (nothing runs, nothing is parked, nothing waits to be told): the second
    /// half of a forced close, after the lattice closed. Nothing is waited for; a request that was running when the
    /// lattice closed can no longer end, so this is `false` for it and the caller must not free what it uses.
    pub(crate) fn idle_now(&self) -> bool {
        let idle: Vec<bool> = self
            .generations
            .iter()
            .map(|generation| generation.mailbox.idle_now())
            .collect();
        let all = idle.iter().all(|idle| *idle);
        if !all {
            log::error!(
                "a generation was running when the lattice closed: its sequence's device memory stays allocated"
            );
        }
        all
    }

    /// Ends the sequences, then the workspace's order, which they use. Call it once the lattice is closed; nothing is
    /// waited for. Nothing may be running: a sequence with a request in flight stays allocated, says so, and keeps the
    /// order's pins.
    pub(crate) fn close(&self) {
        let closed: Vec<bool> = self.generations.iter().map(Generation::close).collect();
        // The cache is shut once, after every owner (so no owner posts to it) and before the order its copy jobs
        // are admitted through.
        if let Some(cache) = &self.prefix {
            // The lattice is closed: nothing can end a copy job any more, so nothing is waited for.
            cache.close(Duration::ZERO);
        }
        if closed.into_iter().all(|closed| closed) {
            // What the workspace's owner still pins goes with it.
            drop(self.order.close());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_draft_with_mtp_only_when_the_plan_drafts_with_it_and_the_token_ids_are_there() {
        assert!(mtp_requests_draft(ArtifactSpeculation::Mtp, true));
        assert!(
            !mtp_requests_draft(ArtifactSpeculation::Mtp, false),
            "the ids are missing"
        );
        assert!(!mtp_requests_draft(ArtifactSpeculation::Dflash2, true));
        assert!(!mtp_requests_draft(ArtifactSpeculation::None, true));
    }

    #[test]
    fn the_prefix_cache_needs_a_chunk_on_the_granule_and_the_fold() {
        let granule = u64::from(POSITION_GRANULE);
        assert_eq!(cache_off(8 * granule, 1), None);
        assert_eq!(cache_off(granule, 1), None);
        assert_eq!(cache_off(0, 1), Some(CacheOff::Chunk(0)));
        assert_eq!(cache_off(granule + 128, 1), Some(CacheOff::Chunk(granule + 128)));
        assert_eq!(cache_off(8 * granule, 0), Some(CacheOff::NoFold));
    }

    #[test]
    fn no_request_begins_on_an_owner_once_the_engine_stops() {
        let closing = AtomicBool::new(false);
        let mut owner = 7;
        assert_eq!(unless_closing(&closing, Some(&mut owner)).copied(), Some(7));
        closing.store(true, Ordering::SeqCst);
        assert!(unless_closing(&closing, Some(&mut owner)).is_none());
        assert!(unless_closing::<i32>(&closing, None).is_none());
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the recording fake is shared between the test and the function each order calls"
)]
mod places {
    use std::sync::Mutex;

    use super::conclusion::Conclusion;
    use super::*;

    /// A sequence's order whose conclusions land in a list, in the order they concluded.
    fn recording() -> (Conclusion<u32>, Arc<Mutex<Vec<u32>>>) {
        let concluded = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&concluded);
        let order = Conclusion::new(move |value| sink.lock().unwrap_or_else(|p| p.into_inner()).push(value));
        (order, concluded)
    }

    fn seen(list: &Arc<Mutex<Vec<u32>>>) -> Vec<u32> {
        list.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    #[test]
    fn each_segment_completes_its_own_sequences_place_once_in_segment_order() {
        let (orders, lists): (Vec<_>, Vec<_>) = (0..3).map(|_| recording()).unzip();
        let places = orders.iter().map(|order| Some(order.admit())).collect();
        let mut asked = Vec::new();
        let kept = vec![(); 3];
        complete_each(places, kept, |segment, ()| {
            asked.push(segment);
            10 + segment as u32
        });
        assert_eq!(asked, [0, 1, 2], "each segment is asked for once, in order");
        for (segment, list) in lists.iter().enumerate() {
            assert_eq!(
                seen(list),
                [10 + segment as u32],
                "sequence {segment} concluded its own segment, once"
            );
        }
    }

    #[test]
    fn a_segment_without_a_place_leaves_the_others_to_conclude() {
        let (first, first_list) = recording();
        let (second, second_list) = recording();
        let places = vec![Some(first.admit()), None, Some(second.admit())];
        complete_each(places, vec![(); 3], |segment, ()| segment as u32);
        assert_eq!(seen(&first_list), [0]);
        assert_eq!(seen(&second_list), [2]);
    }

    #[test]
    fn a_segment_without_a_place_does_not_shift_the_items_of_the_ones_after_it() {
        let (orders, lists): (Vec<_>, Vec<_>) = (0..3).map(|_| recording()).unzip();
        let places = vec![Some(orders[0].admit()), None, Some(orders[2].admit())];
        let mut got = Vec::new();
        complete_each(places, vec!["first", "second", "third"], |_, kept| {
            got.push(kept);
            0
        });
        assert_eq!(got, ["first", "third"], "the third segment got its own item");
        assert!(seen(&lists[1]).is_empty());
    }
}
