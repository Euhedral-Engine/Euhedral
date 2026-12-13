//! The engine runtime: the lattice, the task pool, the lanes and the model on the device.
//!
//! [`EngineRuntime::start`] builds the lattice and what it runs on, on the calling thread, and hands the rest of the
//! startup to frames: the artifact's index is read by `AsyncIo`, the plan is made, the arena and the sequence state
//! are allocated, the weights are uploaded along their chains, and the modules are warmed. The latch is set when the
//! model is ready, or with the error that stopped it. The calling thread waits for the latch and for nothing else.

use std::collections::VecDeque;
use std::fmt;
use std::iter;
use std::mem::{self, ManuallyDrop};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_data_structures::queues::{self, MpmcQueue, Multi};
use euhedral_data_structures::sync::Callback;
use euhedral_gpu::cuda::{CudaGpu, CudaQueue};
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, GraphRuntime, LaneId, LanePool, RetryCounts, StageGraph, StageGraphSpec,
};
use euhedral_inference_cuda::launch::load::{KernelTable, load};
use euhedral_inference_cuda::{CudaLibrary, PinnedPool};
use euhedral_inference_edrl::ModelFamily;
use euhedral_inference_edrl::TensorTable;
use euhedral_inference_settings::{BatchingSettings, Settings};
use euhedral_io::{AsyncIo, AsyncIoOptions};
use euhedral_memory::probe_host_memory;

use crate::composite::Composite;
use crate::error::EngineError;
use crate::flash::start::family_name;
use crate::generation::{AdmissionError, CancelHandle, GenerationRequest, Generations, HiddenSink, LogitsSink};
use crate::generation::{GREEDY_DEPTH, OPERATION_BOUND};
use crate::pass_assembler::PassStatistics;
use crate::plan::Plan;
use crate::prefix::PrefixCacheStats;
#[cfg(feature = "test-oracles")]
use crate::quantum::body_fault::{BodyFault, Defect, HoldEvent, RunSnapshot, Sighting};
use crate::residency::disk::DiskReader;
use crate::residency::weights::Weights;
use crate::startup;
use crate::state::SequenceState;
use crate::summary;
use crate::tasks::Tasks;
use crate::warmup::Warmed;
use euhedral_gpu::Gpu;
#[cfg(feature = "test-oracles")]
use euhedral_gpu::GraphStats;
use euhedral_inference_cuda::lanes::{LaneTable, open_device, open_lane_set};
use euhedral_inference_cuda::released::ReleasedBuffers;
use euhedral_inference_edrl::{ArtifactGuard, GuardError};
use euhedral_inference_model::config::{ArtifactProfile, ModelConfig, Speculation};
use euhedral_inference_model::error::PlanError;
use euhedral_inference_model::kernels::kernel_sources;
use euhedral_inference_model::residency::accounting::{MemoryAccount, PlanReservation};
use euhedral_inference_model::residency::budget::HostBudget;
use euhedral_inference_model::residency::consumers::Consumer;
use euhedral_inference_model::residency::planner::{
    LocationBytes, PlanInputs, ResidencyPlan, TierSummary, forced_rows_of, pass_rows_limit, resolve_prefill_chunk,
    sequences_for, with_prefill_chunk,
};
use euhedral_inference_model::workspace::Workspace;
use euhedral_inference_runtime::{Handoff, HostRuntime, lattice_config};

/// The markers a transfer lane's ring holds: a chain has two copies in flight, and the next waits for the completion of
/// one of them, so the ring has room beyond them.
const TRANSFER_RING: usize = 4;

/// The quanta whose markers a stage lane's ring must hold: those in flight, and the one the owner prepares behind them.
pub(crate) const STAGE_RING_QUANTA: usize = GREEDY_DEPTH + 1;

/// The events a stage lane's ring holds for the sequences the plan resolved: the most markers of the lane that stay in
/// flight, until their last consumer has waited for them. A quantum records one marker per stage it runs, a marker is
/// waited for by the quantum itself and by the ones admitted behind it, so the ring holds the stages of the biggest view
/// of the model the engine runs ([`Plan::stage_bound`]) for `quanta_in_flight` quanta, rounded up to a power of two.
/// The startup refuses a plan that needs more ([`Core::stage_ring`]).
pub(crate) fn stage_ring(quanta_in_flight: usize) -> usize {
    Plan::stage_bound()
        .saturating_mul(quanta_in_flight)
        .max(1)
        .checked_next_power_of_two()
        .map_or(MAX_STAGE_RING, |ring| ring.min(MAX_STAGE_RING))
}

/// The most events a lane's ring holds: its size is a `u32`, a power of two.
const MAX_STAGE_RING: usize = 1 << 31;

/// The quanta in flight when `sequences` sequences each keep [`STAGE_RING_QUANTA`] of them.
fn quanta_for(sequences: usize) -> usize {
    STAGE_RING_QUANTA.saturating_mul(sequences.max(1))
}

/// The events a stage lane's ring holds for `sequences` sequences.
pub fn stage_ring_for(sequences: usize) -> usize {
    stage_ring(quanta_for(sequences))
}

/// Refuses a stated `batching.max-sequences` above the rows a pass holds: a verification takes a row at least, so more
/// sequences could not run at once. Zero (automatic) is bounded by the plan ([`resolve_sequences`]). An `auto` prefill
/// chunk bounds nothing until it is resolved, so the check runs again once it is.
pub(crate) fn check_stated_sequences(batching: &BatchingSettings) -> Result<(), EngineError> {
    let sequences = batching.max_sequences as usize;
    let rows = pass_rows_limit(batching);
    if sequences > rows {
        return Err(EngineError::Runtime(format!(
            "batching.max-sequences is {sequences}, more than the {rows} rows a pass holds \
             (batching.max-tokens-per-pass, at most batching.prefill-chunk-tokens); set it lower"
        )));
    }
    Ok(())
}

/// The sequences to hold: `batching.max-sequences` when it is at least 1, otherwise (0, automatic) the largest count
/// whose plan fits the device and the host ([`sequences_for`]), at most the rows a shared pass holds
/// (`batching.max-tokens-per-pass`, a prefill chunk by default) over a verification's rows, and 1 for a drafter that
/// is not the artifact's own.
pub fn resolve_sequences(
    config: &ModelConfig,
    table: &TensorTable,
    settings: &Settings,
    inputs: PlanInputs,
) -> Result<usize, PlanError> {
    let requested = settings.batching.max_sequences as usize;
    if requested >= 1 {
        return Ok(requested);
    }
    let profile = ArtifactProfile::of(table, config)?.under(settings.speculation.mode, &settings.model.artifact)?;
    if profile.speculation == Speculation::Dflash2 {
        return Ok(1);
    }
    let rows = pass_rows_limit(&settings.batching);
    let drafted = 1 + if profile.speculation == Speculation::Mtp {
        profile.speculative_depth()?
    } else {
        0
    };
    let verified = drafted.max(forced_rows_of(&settings.batching));
    let cap = (rows / verified).max(1);
    let chosen = sequences_for(config, table, settings, inputs, cap)?;
    log::info!(
        "sequences: {chosen} of {} tokens each fit the device (automatic)",
        settings.context.max_tokens
    );
    Ok(chosen)
}

/// The lanes of an engine and what watches them, opened once the plan has decided the sequences ([`Core::open_lanes`]).
pub(crate) struct DeviceLanes {
    /// The lanes as query queues, which the task pool and the graph runtime poll.
    lanes: Arc<LanePool>,
    /// The lanes the stage graphs run on, by lane id: the plan's compute lanes (`0..` [`Plan::lane_width`]), the
    /// owner's lane (reservations and input records), then the transfer lanes, one per upload chain, the first of
    /// which also zeroes the sequence state.
    lane_table: LaneTable,
    /// The compute lanes among them: the plan's width, which the model's drafter decides ([`Plan::lane_width`]).
    compute: usize,
    /// The events in the ring of each stage lane ([`stage_ring`]).
    stage_ring: usize,
    /// The device memory the lanes took when they opened, as the free memory falling across the open (0 if unread). Read by the test oracles only.
    #[cfg_attr(not(feature = "test-oracles"), allow(dead_code))]
    bytes: u64,
}

/// The sequences a startup holds and the ring of the lanes it opens for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneSizing {
    /// The sequences to plan for.
    pub sequences: usize,
    /// The events in the ring of each stage lane: sized for `first`, the count resolved before the lanes opened.
    pub ring: usize,
}

/// The ring the lanes open with and the sequences the plan is made for. The lanes open with a ring for `first`, the
/// count resolved from the free memory before they exist. Their events take device memory, so an automatic count
/// (`max_sequences` 0) is resolved again (`again`) from the free memory read after they opened, and the plan holds the
/// smaller: a ring for `first` serves any count below it. A stated count is held as stated.
pub fn lane_sizing<E>(
    max_sequences: u32,
    first: usize,
    again: impl FnOnce() -> Result<usize, E>,
) -> Result<LaneSizing, E> {
    let sequences = match max_sequences {
        0 => first.min(again()?),
        _ => first,
    };
    Ok(LaneSizing {
        sequences,
        ring: stage_ring_for(first),
    })
}

/// The settings `settings` become for a start of `sequences` sequences: `batching.prefill-chunk-tokens` resolved
/// ([`resolve_prefill_chunk`]) against `inputs`, and a stated sequence count checked against the rows a pass then holds.
pub fn resolved_settings(
    config: &ModelConfig,
    table: &TensorTable,
    settings: &Settings,
    inputs: PlanInputs,
    sequences: usize,
) -> Result<Settings, EngineError> {
    let chunk = resolve_prefill_chunk(config, table, settings, PlanInputs { sequences, ..inputs })?;
    let resolved = with_prefill_chunk(settings, chunk);
    check_stated_sequences(&resolved.batching)?;
    Ok(resolved)
}

/// The sequences and the settings a start plans with, once the lanes are open for `first` sequences. An automatic
/// count is resolved again ([`lane_sizing`]) under the chunk resolved for one sequence, which any count fits at least
/// as well as a larger chunk's; the chunk is then resolved for the count the plan holds. Fails when the chunk has no
/// plan that fits that count.
pub fn sized_settings(
    config: &ModelConfig,
    table: &TensorTable,
    settings: &Settings,
    inputs: PlanInputs,
    first: usize,
) -> Result<(LaneSizing, Settings), EngineError> {
    let sizing = lane_sizing(settings.batching.max_sequences, first, || {
        let stated = (settings.batching.max_sequences as usize).max(1);
        let one = resolved_settings(config, table, settings, inputs, stated)?;
        Ok::<_, EngineError>(resolve_sequences(config, table, &one, inputs)?)
    })?;
    let resolved = resolved_settings(config, table, settings, inputs, sizing.sequences)?;
    Ok((sizing, resolved))
}

/// What the frames of the engine share: the lattice and everything that feeds it, and the device.
pub(crate) struct Core {
    pub(crate) settings: Settings,
    pub(crate) library: Arc<CudaLibrary>,
    /// The lattice and the file I/O the frames run on, closed from the top down by the teardown.
    pub(crate) lattice: Arc<ControlPlaneLattice>,
    /// The engine's own host work: its steps, the checks of its reads, the arrivals of the device's markers.
    pub(crate) tasks: Arc<Tasks>,
    pub(crate) io: Arc<AsyncIo>,
    /// The device RustEE's lanes and kernels are on, kept for as long as they are.
    pub(crate) gpu: Arc<CudaGpu>,
    /// The kernels the lanes launch.
    kernels: Arc<KernelTable>,
    /// What the lanes own, once they are opened: after the plan, which decides how many sequences their rings carry.
    device_lanes: OnceLock<DeviceLanes>,
    pub(crate) pool: Arc<PinnedPool>,
    /// Buffers waiting to be freed in stream order: the pages and page tables of the caches, once their last quantum
    /// is gone. The generation's owner frees them on its lane.
    pub(crate) released: Arc<ReleasedBuffers>,
    /// Pinned host bytes the load may use.
    pub(crate) host_pinned_bytes: Option<u64>,
    /// The host memory a Flash-Next plan is made against ([`crate::flash::start::host_budget`]), read with the machine's.
    pub(crate) host_budget: HostBudget,
    /// The memory planner's account: the plan is admitted against it and every allocation of the startup holds a claim
    /// from it. Closed by the runtime's release, which reports what is still held.
    pub(crate) account: MemoryAccount,
    /// The pinned pool's size (`memory.pinned-buffer-pool`, resolved): what it keeps, and the ring's budget.
    pub(crate) pool_bytes: u64,
    pub(crate) started: Instant,
    /// What stops the engine's layers, shared with the owner.
    pub(crate) teardown: Arc<Teardown>,
    /// The hold on each artifact file served (the base and the composite's sources), until the core is dropped.
    pub(crate) guards: Vec<ArtifactGuard>,
}

/// Where a stage graph runs.
pub struct GraphSeat {
    /// The lanes the graph reads and the clock and retry counts it shares with the engine's other graphs.
    pub(crate) runtime: GraphRuntime,
    /// The lattice the graph's frames run on.
    pub(crate) lattice: Arc<ControlPlaneLattice>,
    /// The partitions of the graph's work pool.
    pub(crate) partitions: NonZeroUsize,
    /// Whether the device poisoned its lanes: what a graph's health check tests.
    pub(crate) poisoned: Arc<dyn Fn() -> bool + Send + Sync>,
}

#[cfg(feature = "test-oracles")]
impl GraphSeat {
    /// A seat for tests that run graphs with no engine runtime: `runtime` on `lattice`, in `partitions` partitions, with
    /// the device poisoned when `poisoned` says so.
    pub fn over(
        runtime: GraphRuntime,
        lattice: Arc<ControlPlaneLattice>,
        partitions: NonZeroUsize,
        poisoned: impl Fn() -> bool + Send + Sync + 'static,
    ) -> GraphSeat {
        GraphSeat {
            runtime,
            lattice,
            partitions,
            poisoned: Arc::new(poisoned),
        }
    }
}

impl GraphSeat {
    /// Fits `spec` to the seat: the lanes outside `compute` are reserved for the engine's other work, so that the
    /// hash a graph is started with picks the home among `compute` alone, and a poisoned device declares the lanes dead,
    /// which ends the quanta that wait on them.
    pub(crate) fn fit(&self, spec: &mut StageGraphSpec, compute: Range<usize>) {
        let reserved: Vec<LaneId> = (0..self.runtime.lanes.len())
            .filter(|lane| !compute.contains(lane))
            .map(|lane| LaneId(lane as u16))
            .collect();
        spec.set_reserved_lanes(&reserved);
        let lanes = Arc::clone(&self.runtime.lanes);
        let poisoned = Arc::clone(&self.poisoned);
        spec.set_health_check(move |_partition| {
            if poisoned() {
                lanes.declare_dead();
            }
        });
    }
}

impl fmt::Debug for GraphSeat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphSeat")
            .field("partitions", &self.partitions)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for Core {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Core").finish_non_exhaustive()
    }
}

impl Core {
    fn device_lanes(&self) -> &DeviceLanes {
        self.device_lanes
            .get()
            .unwrap_or_else(|| unreachable!("the lanes open at the plan, before anything uses them"))
    }

    /// The lanes as query queues, which the task pool and the graph runtime poll.
    pub(crate) fn lanes(&self) -> &Arc<LanePool> {
        &self.device_lanes().lanes
    }

    /// The lanes the stage graphs run on, by lane id.
    pub(crate) fn lane_table(&self) -> &LaneTable {
        &self.device_lanes().lane_table
    }

    /// The events in the ring of each stage lane.
    pub(crate) fn stage_ring(&self) -> usize {
        self.device_lanes().stage_ring
    }

    /// Where a stage graph of this engine runs: its lanes and clock, and the lattice and partitions its frames run on.
    pub(crate) fn graph_seat(&self) -> GraphSeat {
        GraphSeat {
            runtime: GraphRuntime {
                lanes: Arc::clone(self.lanes()),
                clock: Clock::wall(),
                retries: Arc::new(RetryCounts::default()),
                retry_backstop: DEFAULT_RETRY_BACKSTOP,
            },
            lattice: Arc::clone(&self.lattice),
            partitions: NonZeroUsize::new(self.settings.host.task_parallelism as usize).unwrap_or(NonZeroUsize::MIN),
            poisoned: {
                let gpu = Arc::clone(&self.gpu);
                Arc::new(move || gpu.poisoned().is_some())
            },
        }
    }

    /// The device bytes the lanes took when they opened.
    #[cfg(feature = "test-oracles")]
    pub(crate) fn lane_bytes(&self) -> u64 {
        self.device_lanes().bytes
    }

    /// Opens the lanes with rings for `sequences` sequences, and opens the waits of the engine's tasks on them. Run in a frame, after the first resolve of the sequence count and before the plan is made, so that a ring is
    /// never smaller than the quanta the plan's count keeps in flight. The device memory the events take is the free
    /// memory falling across the open: the plan is made from the free memory read after it. `compute` stage lanes are
    /// made for the graphs: [`Plan::lane_width`] of the model's artifact.
    pub(crate) fn open_lanes(&self, sequences: usize, compute: usize) -> Result<(), EngineError> {
        let runtime = |what: &str, error: &dyn fmt::Display| EngineError::Runtime(format!("{what}: {error}"));
        let chains = startup::transfer_lanes(&self.settings, self.library.max_lanes(), compute);
        let ring = stage_ring(quanta_for(sequences));
        let before = self.library.free_bytes().map_err(EngineError::from)?;
        let set = open_lane_set(&self.gpu, compute, ring, chains, TRANSFER_RING)
            .map_err(|error| runtime("the lanes would not open", &error))?;
        let after = self.library.free_bytes().map_err(EngineError::from)?;
        let bytes = before.saturating_sub(after);
        log::info!(
            "lanes opened: rings of {ring} events for {sequences} sequences took {bytes} bytes of device memory"
        );
        let lanes = set.lanes.queues;
        let lane_table = LaneTable::new(set.lanes.pool, Arc::clone(&self.kernels), Arc::clone(&self.library))
            .map_err(|error| runtime("the lane table would not build", &error))?;
        self.tasks
            .watch(Arc::clone(&lanes))
            .map_err(|_| EngineError::Runtime("the lanes were opened twice".into()))?;
        let opened = DeviceLanes {
            lanes,
            lane_table,
            compute,
            stage_ring: ring,
            bytes,
        };
        self.device_lanes
            .set(opened)
            .map_err(|_| EngineError::Runtime("the lanes were opened twice".into()))
    }

    /// The owner's lane: the sequence's reservations and its quanta's input records.
    pub(crate) fn owner_lane(&self) -> &Arc<CudaQueue> {
        self.lane(LaneId(self.compute_lanes() as u16))
    }

    /// The transfer lane of upload chain `chain`.
    pub(crate) fn transfer_lane(&self, chain: usize) -> &Arc<CudaQueue> {
        self.lane(LaneId((self.compute_lanes() + 1 + chain) as u16))
    }

    /// The id of the transfer lane of chain `chain`.
    pub(crate) fn transfer_lane_id(&self, chain: usize) -> LaneId {
        LaneId((self.compute_lanes() + 1 + chain) as u16)
    }

    /// The lane the weight transfers of a staging ring run on: the last transfer lane. The upload is over when
    /// they run, and the sequences' prefix copies keep off it when the plan stages ([`Core::copy_lanes`]).
    pub(crate) fn staging_lane_id(&self) -> LaneId {
        self.transfer_lane_id(self.transfer_lanes().saturating_sub(1))
    }

    /// The transfer lanes the sequences' prefix copies share: all of them, or all but the staging lane when
    /// `staged`. There are at least two transfer lanes.
    pub(crate) fn copy_lanes(&self, staged: bool) -> usize {
        match staged {
            true => self.transfer_lanes().saturating_sub(1).max(1),
            false => self.transfer_lanes().max(1),
        }
    }

    /// The number of transfer lanes.
    pub(crate) fn transfer_lanes(&self) -> usize {
        self.lane_table().len() - self.compute_lanes() - 1
    }

    fn lane(&self, id: LaneId) -> &Arc<CudaQueue> {
        match self.lane_table().get(id) {
            Some(lane) => lane,
            None => unreachable!("the runtime opened lane {} and the table holds it", id.0),
        }
    }

    /// The lanes the plan's graphs run on.
    pub(crate) fn compute_lanes(&self) -> usize {
        self.device_lanes().compute
    }
}

/// The numbers of one startup.
#[derive(Clone, Debug, PartialEq)]
pub struct StartupReport {
    /// From the call of `start` to ready.
    pub ready: Duration,
    /// The weight upload alone.
    pub load: Duration,
    /// Weight bytes read from the artifact and copied to the device.
    pub uploaded_bytes: u64,
    /// Reads and copies the upload was cut into.
    pub pieces: usize,
    /// Upload chains, one transfer lane each.
    pub chains: usize,
    /// The longest piece.
    pub piece_bytes: u64,
    /// Objects on the device (the halves of a split projection counted for two).
    pub objects: usize,
    /// What each tier holds: the objects and bytes on the device, in pinned host memory and in the artifact file.
    pub tiers: TierSummary,
    /// Payload bytes of the objects held in pinned host memory (the host arena's contents).
    pub host_backed_bytes: u64,
    /// Payload bytes of the objects the plan leaves in the artifact file, read through the disk window.
    pub disk_backed_bytes: u64,
    /// Pinned host bytes of the disk window the objects left in the file are read through; 0 without any.
    pub window_bytes: u64,
    /// Device bytes of the staging ring the staged weights are copied into; 0 when nothing is staged.
    pub staging_bytes: u64,
    /// The objects among them that kernels read in place over the bus (the embedding and the output head).
    pub mapped_objects: Vec<String>,
    /// Bytes this runtime allocated on the device: the weight arena, the staging ring, the workspace and the sequence state.
    pub allocated_bytes: u64,
    /// Bytes the memory planner admitted for the plan, per location: the device bytes of the weights, the cache, the
    /// runtime reserve and the scratch, and the pinned host bytes of the cache pages and the prefix cache's arena.
    pub admitted: LocationBytes,
    /// Bytes in use on the device when the model became ready (the whole device's, every process).
    pub device_bytes_in_use: u64,
    /// The device's free bytes when the plan was made, before any allocation of the startup.
    pub free_at_plan: u64,
    /// Pinned bytes the staging pool holds at ready: the upload's ring and the cache's table staging.
    pub pinned_staging_bytes: u64,
    /// Pinned bytes the pool had to allocate while the upload ran; 0, because the ring is acquired before it.
    pub pinned_growth_during_load: u64,
    /// The kernel modules launched once before the model became ready, and those that were not.
    pub warmed: Warmed,
}

/// What `Teardown::leaked_bytes` holds before the leak check has run.
const NOT_CHECKED: u64 = u64::MAX;

/// The chunk of the queue the teardown's layers are registered in.
const LAYER_CHUNK: usize = 16;

/// A layer of the engine that ends gracefully: it takes no new work and ends once what it holds is done.
pub(crate) trait Drains: Send + Sync {
    /// Stops this layer's intake and lets what it holds finish. Idempotent; returns at once.
    fn drain(&self);
    /// Runs `callback` once the layer has ended, on the thread that ends it (at once, on the caller, if it has);
    /// hands it back when one is registered already.
    fn when_drained(&self, callback: Callback) -> Result<(), Callback>;
    /// Ends this layer now, as a forced close does once the lattice below is closed: what it holds unrun is dropped
    /// (a graph strands its quanta, which release what they hold, though none retires). Idempotent; returns at once.
    fn force(&self);
}

impl Drains for Tasks {
    fn drain(&self) {
        self.complete_gracefully();
    }

    fn when_drained(&self, callback: Callback) -> Result<(), Callback> {
        self.on_complete(callback)
    }

    fn force(&self) {
        self.complete();
    }
}

impl<Q: Send + Sync + 'static> Drains for StageGraph<Q> {
    fn drain(&self) {
        self.complete_gracefully();
    }

    fn when_drained(&self, callback: Callback) -> Result<(), Callback> {
        self.on_complete(callback)
    }

    fn force(&self) {
        self.complete();
    }
}

/// Drains `layers` one after another, each once the one before it has ended, then runs `end`. Never waits: each step
/// runs on the thread that ended the one before.
fn drain_in_order(mut layers: VecDeque<Arc<dyn Drains>>, end: Callback) {
    let Some(layer) = layers.pop_front() else {
        end();
        return;
    };
    layer.drain();
    let next: Callback = Box::new(move || drain_in_order(layers, end));
    if let Err(next) = layer.when_drained(next) {
        log::error!("a layer of the engine was asked twice to report its end: the close goes on without its report");
        next();
    }
}

/// What stops an engine, and the count of device bytes that nothing has freed yet. Closing waits for the lattice's
/// workers, so only the engine's owner does it, on `main`.
///
/// A graceful close goes from the top down: the disk reader, then the layers registered with
/// [`hold_layers`](Teardown::hold_layers) in the order they were, then the engine's task pool, then the host runtime
/// (its I/O, its dead letters and the lattice), each once the one above it reported it is empty. The owner waits up to
/// the cancel bound for the lattice's close to start, and forces the close from the bottom up when it does not: the
/// lattice, then each layer drops what it holds (a graph drops its quanta), then the task pool.
pub struct Teardown {
    host: Arc<HostRuntime>,
    tasks: Arc<Tasks>,
    /// The layers between the generations and the task pool, top first.
    registered: queues::Consumer<Arc<dyn Drains>, Multi>,
    registrar: queues::Producer<Arc<dyn Drains>, Multi>,
    /// Device bytes the runtime allocated and `shutdown` has not freed.
    pub(crate) device_bytes: AtomicU64,
    /// The bytes the leak check at shutdown found still claimed; [`NOT_CHECKED`] until it ran.
    pub(crate) leaked_bytes: AtomicU64,
    /// How long `shutdown` waits for a running request to end after its cancel, and for the graceful close to reach the
    /// lattice: the close timeout.
    pub(crate) cancel_bound: Duration,
    /// The disk reader, until the close takes it: reads are stopped first, while the lattice still runs the frames that
    /// end them.
    disk: Handoff<DiskReader>,
    /// The reader did not end its reads in time: nothing it reads into may be freed.
    disk_stuck: AtomicBool,
}

impl Teardown {
    /// The teardown of `host` and the `tasks` pool on it.
    pub fn new(host: Arc<HostRuntime>, tasks: Arc<Tasks>) -> Arc<Teardown> {
        Teardown::with_cancel_bound(host, tasks, OPERATION_BOUND)
    }

    /// [`new`](Teardown::new) with the time `shutdown` waits for a running request to end.
    pub(crate) fn with_cancel_bound(
        host: Arc<HostRuntime>,
        tasks: Arc<Tasks>,
        cancel_bound: Duration,
    ) -> Arc<Teardown> {
        let layers = MpmcQueue::<Arc<dyn Drains>>::new(LAYER_CHUNK);
        Arc::new(Teardown {
            host,
            tasks,
            registered: layers.consumer(),
            registrar: layers.producer(),
            device_bytes: AtomicU64::new(0),
            leaked_bytes: AtomicU64::new(NOT_CHECKED),
            cancel_bound,
            disk: Handoff::empty(),
            disk_stuck: AtomicBool::new(false),
        })
    }

    /// Whether a read of the disk window was still in flight when the close gave up on it.
    pub(crate) fn disk_stuck(&self) -> bool {
        self.disk_stuck.load(Ordering::Acquire)
    }

    /// The engine reads from disk: `close` stops `reader` before the layers below it.
    pub(crate) fn hold_disk(&self, reader: DiskReader) {
        self.disk.send(reader);
    }

    /// `layers` are drained by `close`, in the order they are held, after the layers held before them and before the
    /// task pool.
    pub(crate) fn hold_layers(&self, layers: Vec<Arc<dyn Drains>>) {
        for layer in layers {
            if let Err(refused) = self.registrar.offer(layer) {
                log::error!("a layer of the engine could not be registered with the teardown");
                refused.drain();
            }
        }
    }

    /// The bytes the memory account's leak check found still claimed when the engine was shut down and its memory
    /// freed: 0 is clean. `None` while the check has not run (the engine is running, or was not freed).
    pub fn leaked_bytes(&self) -> Option<u64> {
        match self.leaked_bytes.load(Ordering::Acquire) {
            NOT_CHECKED => None,
            bytes => Some(bytes),
        }
    }

    /// [`close_by`](Teardown::close_by) with the cancel bound counted from now. Idempotent. Waits for the workers: never
    /// from a worker.
    pub fn close(&self) {
        self.close_by(Closing::within(self.cancel_bound));
    }

    /// Closes the engine as `closing` says, and reports whether the close was graceful. Idempotent. Waits for the
    /// workers: never from a worker.
    ///
    /// - [`Closing::Within`]: the layers close from the top down; every wait ends at the deadline, and a close that has
    ///   not reached the lattice by then is forced from the bottom up.
    /// - [`Closing::Forced`]: the lattice closes first, then each layer drops what it holds; nothing is waited for
    ///   but the lattice's workers.
    pub fn close_by(&self, closing: Closing) -> Ended {
        match closing {
            Closing::Within(deadline) => self.close_gracefully(deadline),
            Closing::Forced => {
                self.close_forcibly();
                Ended::Forced
            }
        }
    }

    fn close_gracefully(&self, deadline: Instant) -> Ended {
        let left = || deadline.saturating_duration_since(Instant::now());
        // The quanta of the engine have ended by now (the owner stopped the request first), and the reads still in
        // flight end on the lattice's frames: the reader is closed before the layers are, and its window is freed
        // only with the weights, after both.
        let reader = self.disk.take();
        if let Some(reader) = &reader
            && reader.close().wait(left()).is_err()
        {
            log::error!("the disk reader did not end its reads before the close's deadline");
        }
        let reached = Handoff::new();
        let signal = Arc::clone(&reached);
        if self.host.on_complete(Box::new(move || signal.send(()))).is_err() {
            log::error!("the lattice's close was asked twice to report its start");
        }
        let held = self.held_layers();
        let layers: VecDeque<_> = held.iter().cloned().collect();
        let host = Arc::clone(&self.host);
        drain_in_order(layers, Box::new(move || host.close_gracefully(deadline)));
        let ended = match reached.wait(left()) {
            Ok(()) => Ended::Graceful,
            Err(_) => {
                log::error!("the engine's layers did not end before the close's deadline: the close is forced");
                self.force_bottom_up(&held);
                Ended::Forced
            }
        };
        self.host.lattice().close_gracefully(Duration::ZERO).wait();
        self.mark_stuck_if_reading(reader.as_ref());
        ended
    }

    fn close_forcibly(&self) {
        // The reader's reads end on the I/O the lattice's close ends: the close is posted and not waited for, and what
        // is still in flight once the lattice is closed keeps the window from being freed.
        let reader = self.disk.take();
        if let Some(reader) = &reader {
            drop(reader.close());
        }
        let held = self.held_layers();
        self.force_bottom_up(&held);
        self.host.lattice().close_gracefully(Duration::ZERO).wait();
        self.mark_stuck_if_reading(reader.as_ref());
    }

    /// The window may still be written to when `reader` has a read in flight once the lattice, which ends the reads on
    /// the I/O, is closed.
    fn mark_stuck_if_reading(&self, reader: Option<&DiskReader>) {
        if reader.is_some_and(|reader| reader.reads_in_flight() > 0) {
            self.disk_stuck.store(true, Ordering::Release);
            log::error!("the disk reader still has reads in flight after the close");
        }
    }

    /// The registered layers, top first, and the task pool last: the layers between the generations and the host runtime.
    fn held_layers(&self) -> Vec<Arc<dyn Drains>> {
        let mut held = Vec::new();
        self.registered.drain_all(|layer| held.push(layer));
        held.push(Arc::clone(&self.tasks) as Arc<dyn Drains>);
        held
    }

    /// The lattice first, then each layer drops what it holds, the graphs in the reverse of the order they were
    /// registered, the task pool last.
    fn force_bottom_up(&self, held: &[Arc<dyn Drains>]) {
        self.host.close();
        let above = held.len() - 1;
        for layer in held[..above].iter().rev() {
            layer.force();
        }
        self.tasks.complete();
    }
}

/// How the owner ends an engine.
#[derive(Clone, Copy, Debug)]
pub enum Closing {
    /// From the top down, each layer once the one above it ended; whatever has not ended by the deadline is forced.
    Within(Instant),
    /// From the bottom up, at once: the lattice closes first, then each layer drops what it holds.
    Forced,
}

impl Closing {
    /// A graceful close that ends `window` from now.
    pub fn within(window: Duration) -> Closing {
        let now = Instant::now();
        Closing::Within(now.checked_add(window).unwrap_or(now + NEVER))
    }

    /// The time left to the deadline: zero when it has passed, and for a forced close.
    pub fn left(self) -> Duration {
        match self {
            Closing::Within(deadline) => deadline.saturating_duration_since(Instant::now()),
            Closing::Forced => Duration::ZERO,
        }
    }
}

/// How a close ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    /// Every layer drained and reported it was empty before the lattice closed.
    Graceful,
    /// The close was forced: by the owner, or because a layer had not ended by the deadline.
    Forced,
}

/// A deadline far enough off to never be reached, for a window too large to add to the clock.
const NEVER: Duration = Duration::from_secs(100 * 365 * 24 * 3600);

impl fmt::Debug for Teardown {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Teardown").finish_non_exhaustive()
    }
}

/// The owner of a started engine's lattice and device memory, held by `main` (or the test): the one place the engine
/// closes the lattice and frees device memory with calls that wait.
///
/// The contract:
/// - [`EngineRuntime::start`] returns it; keep it on the thread that started the engine until the engine is done.
///   That thread must not be a worker of the engine's lattice.
/// - To stop the engine, call [`RuntimeOwner::shutdown`] with the runtime from the latch. It closes the task pool and the
///   lattice, then frees the weights, the workspace and the sequence state.
/// - Dropping the owner always closes the task pool and the lattice, whatever happened to the startup and whatever
///   handles to the runtime are still alive, so that no worker ever runs the last drop of the lattice. Without
///   `shutdown` the device memory is not freed (freeing waits; no `Drop` of the runtime does it): it stays allocated
///   until the process exits, and the drop logs the number of bytes.
#[must_use = "the owner closes the lattice and frees the device memory: hold it until the engine is done"]
pub struct RuntimeOwner {
    teardown: Option<Arc<Teardown>>,
}

impl RuntimeOwner {
    /// The owner of `teardown`. [`EngineRuntime::start`] makes one; this is for tests of the contract.
    pub fn over(teardown: Arc<Teardown>) -> RuntimeOwner {
        RuntimeOwner {
            teardown: Some(teardown),
        }
    }

    /// The owner of a start that failed before it had a lattice: it closes nothing.
    pub(crate) fn idle() -> RuntimeOwner {
        RuntimeOwner { teardown: None }
    }

    /// [`idle`](RuntimeOwner::idle), for tests of crates above the engine.
    #[cfg(any(test, feature = "test-oracles"))]
    pub fn idle_for_tests() -> RuntimeOwner {
        RuntimeOwner::idle()
    }

    /// Stops an engine that is not an [`EngineRuntime`]: closes the task pool and the lattice as `closing` says,
    /// waiting for the workers, then runs `free`, which frees the device memory the engine holds (it may wait for the
    /// device). Call it from the thread that started the engine, once no frame is running.
    pub(crate) fn shutdown_with<R>(mut self, closing: Closing, free: impl FnOnce() -> R) -> R {
        let teardown = self.teardown.take();
        if let Some(teardown) = &teardown {
            teardown.close_by(closing);
        }
        let freed = free();
        if let Some(teardown) = &teardown {
            teardown.device_bytes.store(0, Ordering::Release);
        }
        freed
    }

    /// Stops the engine: closes the task pool and the lattice, waiting for the workers, then frees the device memory of
    /// `runtime`. Call it from the thread that started the engine, once no frame is running. It fails, leaving the
    /// device memory allocated until the process exits (and logging how much), if another handle to `runtime` is
    /// alive.
    pub fn shutdown(self, runtime: Arc<EngineRuntime>) -> Result<(), EngineError> {
        let bound = self
            .teardown
            .as_ref()
            .map_or(OPERATION_BOUND, |teardown| teardown.cancel_bound);
        self.shutdown_closing(runtime, Closing::within(bound))
    }

    /// [`shutdown`](RuntimeOwner::shutdown) with every wait ended `window` from now: the running request is given the
    /// window to end, the layers close from the top down within what is left of it, and a close that has not reached
    /// the lattice by then is forced from the bottom up. The memory is freed when the close finishes, unless the device
    /// may still be using it (a request did not end, a read of the disk window did not end, another handle to the
    /// runtime is alive): then it stays allocated until the process exits, the reason is logged and the error returned.
    pub fn shutdown_within(self, runtime: Arc<EngineRuntime>, window: Duration) -> Result<(), EngineError> {
        self.shutdown_closing(runtime, Closing::within(window))
    }

    /// Stops the engine at once, from the bottom up: the running request is cancelled and not waited for, the lattice
    /// closes, then each layer drops what it holds. The memory is freed when the close finishes, unless the device may
    /// still be using it (as for [`shutdown_within`](RuntimeOwner::shutdown_within)); a request that ran is one of
    /// those reasons, since it cannot end once the lattice is closed.
    pub fn shutdown_forced(self, runtime: Arc<EngineRuntime>) -> Result<(), EngineError> {
        self.shutdown_closing(runtime, Closing::Forced)
    }

    fn shutdown_closing(mut self, runtime: Arc<EngineRuntime>, closing: Closing) -> Result<(), EngineError> {
        let teardown = self.teardown.take();
        let stopped = match closing {
            Closing::Within(_) => {
                // The running request ends on the lattice's workers, so before the lattice closes.
                let ended = runtime.generations.stop(closing.left());
                // A read that did not end would write into the window after it is freed.
                let clear = teardown.as_ref().is_none_or(|teardown| {
                    teardown.close_by(closing);
                    !teardown.disk_stuck()
                });
                ended && clear
            }
            Closing::Forced => close_forced(&runtime.generations, teardown.as_deref()),
        };
        if !stopped {
            // A quantum may still be in flight: nothing it uses is freed. The runtime is forgotten, not dropped, because
            // dropping it frees the sequence's buffers, which waits for the device.
            if let Some(teardown) = &teardown {
                teardown.log_leak();
            }
            mem::forget(runtime);
            return Err(EngineError::Runtime(
                "a generation or a read of the disk did not end: the device memory stays allocated until the process exits"
                    .to_string(),
            ));
        }
        match Arc::try_unwrap(runtime) {
            Ok(runtime) => {
                runtime.release();
                if let Some(teardown) = &teardown {
                    teardown.device_bytes.store(0, Ordering::Release);
                }
                Ok(())
            }
            Err(_) => {
                if let Some(teardown) = &teardown {
                    teardown.log_leak();
                }
                Err(EngineError::Runtime(
                    "another handle to the runtime is alive: its device memory stays allocated until the process exits"
                        .to_string(),
                ))
            }
        }
    }
}

/// The requests of a runtime, as its owner's forced close sees them.
pub(crate) trait Requests {
    /// Refuses new requests and tells the running ones to cancel, without waiting for any.
    fn refuse_and_cancel(&self);

    /// Whether nothing runs right now; nothing is waited for.
    fn idle_now(&self) -> bool;
}

impl Requests for Generations {
    fn refuse_and_cancel(&self) {
        Generations::refuse_and_cancel(self);
    }

    fn idle_now(&self) -> bool {
        Generations::idle_now(self)
    }
}

/// The owner's forced close, bottom up: `requests` are told to cancel while the lattice still runs the frames that end
/// them, then `teardown` closes the lattice and its layers drop what they hold, and only then are the requests looked
/// at: nothing runs on the lattice any more, so requests that are idle are idle for good. Returns whether what the
/// requests and the disk reader use may be freed: the requests are idle and no read of the disk is in flight. Waits for
/// the lattice's workers: never from a worker.
fn close_forced(requests: &impl Requests, teardown: Option<&Teardown>) -> bool {
    requests.refuse_and_cancel();
    let stuck = teardown.is_some_and(|teardown| {
        teardown.close_by(Closing::Forced);
        teardown.disk_stuck()
    });
    requests.idle_now() && !stuck
}

/// Frees a runtime that arrived after its start was abandoned: the arrival carries the release. It runs in the task
/// that delivers the runtime, not in the pool, and the free waits for the device
/// there. No hop to the pool is possible: the abandoning side's owner has closed it. The lattice is
/// closed by that owner too, so this only frees the device memory.
pub(crate) fn free_arrival(arrival: Result<Arc<EngineRuntime>, EngineError>) {
    let Ok(runtime) = arrival else { return };
    let core = Arc::clone(&runtime.core);
    match Arc::try_unwrap(runtime) {
        Ok(runtime) => {
            runtime.release();
            core.teardown.device_bytes.store(0, Ordering::Release);
        }
        Err(_) => core.teardown.log_leak(),
    }
}

impl Teardown {
    fn log_leak(&self) {
        let bytes = self.device_bytes.load(Ordering::Acquire);
        if bytes > 0 {
            log::error!(
                "{bytes} bytes of device memory stay allocated until the process exits: the engine was not shut down"
            );
        }
    }
}

impl Drop for RuntimeOwner {
    fn drop(&mut self) {
        if let Some(teardown) = self.teardown.take() {
            teardown.close();
            teardown.log_leak();
        }
    }
}

impl fmt::Debug for RuntimeOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("RuntimeOwner").finish_non_exhaustive()
    }
}

/// What the engine keeps on the device. Freed only by [`RuntimeOwner::shutdown`], because freeing waits. The sequences
/// are the generations'.
struct DeviceState {
    weights: Weights,
    workspace: Arc<Workspace>,
}

/// What [`EngineRuntime::start`] hands over: the running engine, or why it did not start.
pub type ReadyHandoff = Arc<Handoff<Result<Arc<EngineRuntime>, EngineError>>>;

/// A started engine: the model on the device and the machinery that runs it.
pub struct EngineRuntime {
    core: Arc<Core>,
    plan: ResidencyPlan,
    config: Arc<ModelConfig>,
    // Never dropped by `Drop`: freeing waits for the device, so only `release` (the owner's shutdown) frees it.
    device: ManuallyDrop<DeviceState>,
    // The sequences and the graphs that run them, each with an owner. Closed by `release`.
    generations: Generations,
    /// What the plan's reservation holds beyond the claims of the allocations (the runtime reserve nothing allocates).
    /// Given back by `release`, before the account's leak check.
    reservation: Option<PlanReservation>,
    report: StartupReport,
}

impl fmt::Debug for EngineRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EngineRuntime")
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}

impl EngineRuntime {
    /// Starts the engine of `settings` on the CUDA library at `library`, and returns at once: the rest of the startup
    /// runs as frames on the lattice built here. The returned hand-off gets the runtime when the model is on the
    /// device and the modules are warm, or the error that stopped the startup, before anything was allocated on the
    /// device when the artifact or the plan is what failed.
    ///
    /// Call it from the main thread, then [`wait`](Handoff::wait) on the hand-off. Keep the returned [`RuntimeOwner`]
    /// until the engine is done (see its contract): it closes the lattice and frees the device memory, on the calling
    /// thread.
    pub fn start(settings: &Settings, library: &Path) -> (RuntimeOwner, ReadyHandoff) {
        Self::start_with(settings, library, None)
    }

    /// [`start`](EngineRuntime::start) with the longest the lattice's close waits for the workers: `None` keeps
    /// RustEE's default. The server sets it from `server.shutdown-timeout`; nothing else does.
    pub fn start_with(
        settings: &Settings,
        library: &Path,
        close_timeout: Option<Duration>,
    ) -> (RuntimeOwner, ReadyHandoff) {
        Self::start_composite(settings, library, close_timeout, Composite::default())
    }

    /// [`start_with`](EngineRuntime::start_with) over weights some of whose objects come from other artifacts:
    /// `composite` names them, and the model loads from the composite table, each payload read from its own file. An
    /// empty `composite` starts the model of `model.artifact` alone, as `start_with` does.
    pub fn start_composite(
        settings: &Settings,
        library: &Path,
        close_timeout: Option<Duration>,
        composite: Composite,
    ) -> (RuntimeOwner, ReadyHandoff) {
        let composite = if composite.is_empty() {
            Composite::default()
        } else {
            Composite {
                replacements: composite
                    .replacements
                    .into_iter()
                    .filter(|replacement| !replacement.objects.is_empty())
                    .collect(),
                ..composite
            }
        };
        let ready = Handoff::new();
        match build_composite(settings, library, close_timeout, &composite) {
            Ok(core) => {
                let owner = RuntimeOwner::over(Arc::clone(&core.teardown));
                startup::run(core, Arc::clone(&ready), composite);
                (owner, ready)
            }
            Err(error) => {
                ready.send(Err(error));
                (RuntimeOwner { teardown: None }, ready)
            }
        }
    }

    #[allow(clippy::too_many_arguments, reason = "the startup's state, moved into the runtime")]
    pub(crate) fn assemble(
        core: Arc<Core>,
        plan: ResidencyPlan,
        config: Arc<ModelConfig>,
        weights: Weights,
        workspace: Arc<Workspace>,
        generations: Generations,
        reservation: PlanReservation,
        report: StartupReport,
    ) -> EngineRuntime {
        let cache = generations.prefix_cache_stats().map(|stats| stats.capacity_bytes);
        log::info!("Model family: {}", family_name(ModelFamily::DenseV2));
        for line in summary::lines(&summary::Facts::of(&plan, &core.settings, cache)) {
            log::info!("{line}");
        }
        EngineRuntime {
            core,
            plan,
            config,
            device: ManuallyDrop::new(DeviceState { weights, workspace }),
            generations,
            reservation: Some(reservation),
            report,
        }
    }

    /// The host runtime the engine runs on: work that shares its lattice and file I/O runs on it, and ends before the
    /// owner's shutdown, which closes it.
    pub fn host(&self) -> &Arc<HostRuntime> {
        &self.core.teardown.host
    }

    /// The residency plan the model was loaded by.
    pub fn plan(&self) -> &ResidencyPlan {
        &self.plan
    }

    /// The device bytes of the plan's runtime reserve that no allocation of the startup claimed: what the kernel
    /// modules and the driver's own use after admission are paid from.
    pub fn reserve_left_bytes(&self) -> u64 {
        self.reservation
            .as_ref()
            .map_or(0, |reservation| reservation.left(Consumer::RuntimeReserve))
    }

    /// The sequences the engine holds, each of which runs one request at a time: the requests that run at once.
    pub fn sequences(&self) -> usize {
        self.generations.sequences()
    }

    /// What the engine's shared passes did since it started: the passes, their rows and parts, and the parts that shared a
    /// pass with another sequence's.
    pub fn pass_statistics(&self) -> PassStatistics {
        self.generations.pass_statistics()
    }

    /// The prefix cache's counters; `None` when the cache is off (`prefix-cache.size: 0`).
    pub fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        self.generations.prefix_cache_stats()
    }

    /// The model's dimensions.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// The model's tensors on the device.
    pub fn weights(&self) -> &Weights {
        &self.device.weights
    }

    /// The workspace, sized for a prefill chunk.
    pub fn workspace(&self) -> &Workspace {
        &self.device.workspace
    }

    /// Reads the device state of the engine's first sequence, when no generation is running on it: `None` while one
    /// is. Not for a lattice worker: when a turn of the owner holds the sequence at the moment, the read waits for it
    /// (a bounded wait). Requests take the lowest idle sequence, so one that runs alone runs on this one.
    pub fn inspect_sequence<R: Send + 'static>(
        &self,
        read: impl FnOnce(&SequenceState) -> R + Send + 'static,
    ) -> Option<R> {
        self.inspect_sequence_at(0, read)
    }

    /// As [`inspect_sequence`](EngineRuntime::inspect_sequence), for sequence `index`; `None` too when there is none.
    pub fn inspect_sequence_at<R: Send + 'static>(
        &self,
        index: usize,
        read: impl FnOnce(&SequenceState) -> R + Send + 'static,
    ) -> Option<R> {
        self.generations.inspect(index, read)
    }

    /// Starts generating from `request`'s prompt on an idle sequence of the engine, and returns at once: the request
    /// runs as frames on the engine's lattice, and its listener is told of it there. A sequence takes one request at a
    /// time and starts each from nothing, whatever the one before left in it; the sequences run their requests
    /// interleaved, each producing the tokens it would alone. [`AdmissionError::Busy`] when every sequence is running
    /// one.
    pub fn generate(&self, request: GenerationRequest) -> Result<(), AdmissionError> {
        self.generations.generate(request, CancelHandle::default())
    }

    /// As [`EngineRuntime::generate`], with `cancel` made by the caller, who keeps a clone: `cancel` ends the generation
    /// from any thread, from the listener too, without waiting, at the next quantum boundary. The generation then ends
    /// through its listener, once, as [`FinishReason::Cancelled`](crate::generation::FinishReason), with the tokens
    /// reported until then, and the sequence takes the next request. A handle already cancelled ends the generation
    /// before its first quantum.
    pub fn generate_cancellable(&self, request: GenerationRequest, cancel: CancelHandle) -> Result<(), AdmissionError> {
        self.generations.generate(request, cancel)
    }

    /// As [`EngineRuntime::generate_cancellable`], and `sink` is handed the hidden state (the output of the final norm,
    /// which the draft layer reads) of every row the request runs, with the logits row of the rows that select a
    /// token, as frames on the engine's lattice. The artifact needs a draft layer. The host selects the tokens, as for
    /// a sampled request, and the request does not speculate, use the prefix cache or run ahead of the rows being
    /// copied. The sink has heard every row when the listener hears the end.
    pub fn generate_hidden(
        &self,
        request: GenerationRequest,
        sink: impl HiddenSink + 'static,
        cancel: CancelHandle,
    ) -> Result<(), AdmissionError> {
        self.generations.generate_hidden(request, Box::new(sink), cancel)
    }

    /// A test oracle: the events in the ring of each stage lane, and the device bytes the lanes took when they opened.
    #[cfg(feature = "test-oracles")]
    pub fn lane_rings_for_tests(&self) -> (usize, u64) {
        (self.core.stage_ring(), self.core.lane_bytes())
    }

    /// A test hook: the sequence's owner panics at the end of the turn in which the next request has admitted `quanta`
    /// quanta. The request ends with a failure and the engine serves the next.
    #[cfg(feature = "test-oracles")]
    pub fn panic_after_admissions_for_tests(&self, quanta: u64) {
        self.generations.panic_after_admissions(quanta);
    }

    /// A test hook: the prompt's first chunks have the sizes of `plan` (each at most the stated chunk, and ending at the
    /// prompt's end); the chunk rule applies after them.
    #[cfg(feature = "test-oracles")]
    pub fn cut_plan_for_tests(&self, plan: &[usize]) {
        self.generations.cut_plan(plan);
    }

    /// A test hook: with `settle`, a speculative request that ends at its token budget ends with one decode quantum that
    /// feeds its last token, so that the sequence holds what greedy decode of one more token leaves (the replay of the
    /// last verification has run).
    #[cfg(feature = "test-oracles")]
    pub fn settle_after_speculation_for_tests(&self, settle: bool) {
        self.generations.settle_after_speculation(settle);
    }

    /// A test hook: `hook` is told, from the owner of the sequence, of each prefix-cache copy job it admits, `true` for
    /// a restore and `false` for a capture, while the job is in flight. It must not block. Set once per engine.
    #[cfg(feature = "test-oracles")]
    pub fn on_copy_admitted_for_tests(&self, hook: impl Fn(bool) + Send + Sync + 'static) {
        self.generations.copy_admitted(Arc::new(hook));
    }

    /// A test hook: `hook` runs on the owner once a restore's rows are reserved, before the cache plans the restore.
    /// It must not block. Set once per engine.
    #[cfg(feature = "test-oracles")]
    pub fn on_restore_reserved_for_tests(&self, hook: impl Fn() + Send + Sync + 'static) {
        self.generations.restore_reserved(Arc::new(hook));
    }

    /// A test hook: `hook` runs on the owner for each quantum it admits, with the quantum's start position. It must not
    /// block. Set once per engine.
    #[cfg(feature = "test-oracles")]
    pub fn on_quantum_admitted_for_tests(&self, hook: impl Fn(u64) + Send + Sync + 'static) {
        self.generations.quantum_admitted(Arc::new(hook));
    }

    /// A test hook: the next quantum of the first sequence whose key is at `sighting` ends as `fault`, after its work
    /// was queued: a first sighting (a direct run) and a second (the recording pass) in the middle of the body, a later
    /// one (a replay) after the replay was queued. A body keeps `token` alive in its run's hold; a replay runs none.
    /// At most one quantum is affected.
    #[cfg(feature = "test-oracles")]
    pub fn fail_next_quantum_for_tests(&self, fault: BodyFault, sighting: Sighting, token: Option<&Arc<()>>) {
        self.generations.fail_body(fault, sighting, token);
    }

    /// A test hook: the strong handles of the armed token at each event of
    /// [`body_events_for_tests`](Self::body_events_for_tests), one list for each sequence.
    #[cfg(feature = "test-oracles")]
    pub fn body_held_counts_for_tests(&self) -> Vec<Vec<usize>> {
        self.generations.body_held_counts()
    }

    /// A test hook: the graph cache around the run of the quantum a fault was applied to, by sequence.
    #[cfg(feature = "test-oracles")]
    pub fn run_snapshots_for_tests(&self) -> Vec<Option<RunSnapshot>> {
        self.generations.run_snapshots()
    }

    /// A test hook: faults of the hook itself (see [`Defect`]), by sequence. A test expects none.
    #[cfg(feature = "test-oracles")]
    pub fn hook_defects_for_tests(&self) -> Vec<Vec<Defect>> {
        self.generations.hook_defects()
    }

    /// A test hook: what each sequence's graph cache counted, and how many graphs it holds.
    #[cfg(feature = "test-oracles")]
    pub fn graph_counts_for_tests(&self) -> Vec<(GraphStats, usize)> {
        self.generations.graph_counts()
    }

    /// A test hook: the events of the hold of the quantum a fault was applied to, one list for each sequence.
    #[cfg(feature = "test-oracles")]
    pub fn body_events_for_tests(&self) -> Vec<Vec<HoldEvent>> {
        self.generations.body_events()
    }

    /// A test hook: the engine records no graphs from now on, so every quantum runs stage by stage. `false` while a
    /// request runs.
    #[cfg(feature = "test-oracles")]
    pub fn disable_graphs_for_tests(&self) -> bool {
        self.generations.disable_graphs()
    }

    /// Starts a teacher-forced run on the engine's sequence, as [`EngineRuntime::generate`] does: prefills `prefix`,
    /// then decodes the `forced` tokens one row at a time, and hands the logits row of each step to `sink`. Step `k`
    /// of the sink holds the model's prediction of `forced[k]`.
    pub fn teacher_forced(
        &self,
        prefix: Vec<u32>,
        forced: Vec<u32>,
        sink: Box<dyn LogitsSink>,
    ) -> Result<(), AdmissionError> {
        self.generations.teacher_forced(prefix, forced, 1, sink)
    }

    /// [`EngineRuntime::teacher_forced`] that feeds up to `rows` forced tokens in one pass, as a verification does, and
    /// hands the sink the same rows in the same order. The sequences are sized to verify at most `1 + draft depth` rows
    /// (more with `batching.forced-rows`); concurrent runs share their passes. `rows` of 0 or 1 is the one-row path. A
    /// sink that wants the hidden state needs one row.
    pub fn teacher_forced_rows(
        &self,
        prefix: Vec<u32>,
        forced: Vec<u32>,
        rows: usize,
        sink: Box<dyn LogitsSink>,
    ) -> Result<(), AdmissionError> {
        let rows = rows.max(1);
        if rows > 1 {
            if sink.wants_hidden() {
                return Err(AdmissionError::Engine(
                    "a teacher-forced run that takes the hidden state decodes one row at a time".to_string(),
                ));
            }
            let sized = self.plan().verified_rows() as usize;
            if rows > sized {
                return Err(AdmissionError::Engine(format!(
                    "the sequences verify at most {sized} rows: {rows} were asked (batching.forced-rows sizes them)"
                )));
            }
        }
        self.generations.teacher_forced(prefix, forced, rows, sink)
    }

    /// What stops the engine, which also keeps the result of the leak check of the memory account once the engine is
    /// shut down ([`Teardown::leaked_bytes`]).
    pub fn teardown(&self) -> Arc<Teardown> {
        Arc::clone(&self.core.teardown)
    }

    /// The bytes the memory account holds now, per location: the admitted bytes while every claim is held, less what a
    /// claim gave back (the prefix cache's trim to whole slots).
    pub fn memory_held(&self) -> LocationBytes {
        self.core.account.held()
    }

    /// What the startup measured.
    pub fn report(&self) -> &StartupReport {
        &self.report
    }

    /// The CUDA library.
    pub fn library(&self) -> &Arc<CudaLibrary> {
        &self.core.library
    }

    /// The pool of pinned buffers, for staging that outlives a call.
    pub fn pinned_pool(&self) -> &Arc<PinnedPool> {
        &self.core.pool
    }

    /// The buffers the sequence's caches gave up when their last holder let go. The engine's own generation frees
    /// them in stream order on each turn of a sequence's owner.
    pub fn released_buffers(&self) -> &Arc<ReleasedBuffers> {
        &self.core.released
    }

    /// The asynchronous file I/O.
    pub fn io(&self) -> &Arc<AsyncIo> {
        &self.core.io
    }

    /// The lanes the engine's tasks wait on.
    pub fn lanes(&self) -> &Arc<LanePool> {
        self.core.lanes()
    }

    /// The lattice every frame runs on.
    pub fn lattice(&self) -> &Arc<ControlPlaneLattice> {
        &self.core.lattice
    }

    /// The settings the runtime started with.
    pub fn settings(&self) -> &Settings {
        &self.core.settings
    }
}

impl EngineRuntime {
    /// Frees the device memory. Waits for the device.
    fn release(self) {
        let Self {
            device,
            generations,
            core,
            reservation,
            ..
        } = self;
        let DeviceState { weights, workspace } = ManuallyDrop::into_inner(device);
        // The sequences go first, by `close`, which refuses while a quantum is in flight. The lattice is closed by
        // now, so a quantum still counted will never be dropped: the caches are left allocated (the process is
        // ending) rather than freed under it.
        generations.close();
        // What the caches gave up and the owner had not yet freed. A queued buffer has no holder left, and the plain
        // free waits for the device, so nothing is freed under queued work.
        core.released.drain(drop);
        drop(workspace);
        drop(weights);
        // The generations hold the workspace's last handles and the prefix cache: they go before the check.
        drop(generations);
        // The reservation's unclaimed bytes are the account's own, not a leak: they go back before the check.
        drop(reservation);
        let report = core.account.close();
        core.teardown.leaked_bytes.store(report.bytes(), Ordering::Release);
        if report.is_clean() {
            log::info!("memory account closed: no claim is still held");
        } else {
            log::error!("memory account closed with claims still held: {report}");
        }
    }
}

/// The hold on `base` and on the source of each replacement of `composite`: every file the engine serves. Refuses with
/// the path of the first that cannot be held (missing, held by a writer, replaced meanwhile, or on a file system
/// without locks); the holds taken before it are released.
pub(crate) fn hold_artifacts(base: &Path, composite: &Composite) -> Result<Vec<ArtifactGuard>, GuardError> {
    iter::once(base)
        .chain(
            composite
                .replacements
                .iter()
                .map(|replacement| replacement.source.as_path()),
        )
        .map(ArtifactGuard::hold)
        .collect()
}

/// Builds the lattice, the device with its kernels and the pools of a startup, on the calling thread. The
/// lanes are not opened here: their rings depend on the sequences the plan resolves ([`Core::open_lanes`]).
pub(crate) fn build(
    settings: &Settings,
    library_path: &Path,
    close_timeout: Option<Duration>,
) -> Result<Arc<Core>, EngineError> {
    build_composite(settings, library_path, close_timeout, &Composite::default())
}

/// [`build`] for a model served from a composite: the engine holds each of its source files too.
fn build_composite(
    settings: &Settings,
    library_path: &Path,
    close_timeout: Option<Duration>,
    composite: &Composite,
) -> Result<Arc<Core>, EngineError> {
    let started = Instant::now();
    // First, before the engine's own opens of the artifact: it holds every file it serves for its life, and each later
    // open of one is checked against the hold (`admit_held`).
    let guards = hold_artifacts(&settings.model.artifact, composite)?;
    // Before anything is opened: a stated count the passes cannot hold is refused.
    check_stated_sequences(&settings.batching)?;
    let host_budget = HostBudget::probe(
        settings.memory.host_limit.value().map(|size| size.bytes()),
        settings.memory.host_margin,
        0,
    )?;
    startup::check_host_weights_limit(settings)?;
    let library = CudaLibrary::load(library_path)?;
    let runtime = |what: &str, error: &dyn fmt::Display| EngineError::Runtime(format!("{what}: {error}"));

    let cancel_bound = close_timeout.unwrap_or_else(|| lattice_config(settings).shutdown_timeout);
    let host = HostRuntime::start(settings, AsyncIoOptions::default(), |frame, reason| {
        log::debug!("a frame refused at the end of the engine's host runtime was dropped unrun: {reason:?}");
        drop(frame);
    })
    .map(Arc::new)
    .map_err(|error| runtime("the host runtime would not start", &error))?;
    let lattice = Arc::clone(host.lattice());
    let io = Arc::clone(host.io());
    // The device RustEE's lanes and kernels are on: the one the native library bound.
    let gpu = open_device(&library).map_err(EngineError::from)?;
    let partitions = settings.host.task_parallelism as usize;
    let watched = Arc::clone(&gpu);
    let tasks = Tasks::attach(
        &lattice,
        partitions,
        library.max_lanes(),
        host.dead_letters().clone(),
        move || watched.poisoned().is_some(),
    )
    .map(Arc::new)
    .map_err(|error| runtime("the engine's task pool would not start", &error))?;
    let loading = Instant::now();
    let sources = kernel_sources(&library, settings).map_err(|error| runtime("the kernels would not load", &error))?;
    let kernels = Arc::new(load(&gpu, &sources).map_err(|error| runtime("the kernels would not compile", &error))?);
    log::info!(
        "the kernels compiled and loaded in {:.2} s",
        loading.elapsed().as_secs_f64()
    );

    // The lanes open at the plan: their width and rings follow the model and the sequences it resolves ([`Core::open_lanes`]).
    let pool_bytes = startup::pinned_pool_bytes(settings, probe_host_memory().map(|memory| memory.total));
    let pool = PinnedPool::new(&library, pool_bytes);
    let teardown = Teardown::with_cancel_bound(Arc::clone(&host), Arc::clone(&tasks), cancel_bound);
    let host_pinned_bytes = startup::host_pinned_bytes(settings, &host_budget);
    let account = MemoryAccount::open(library.free_bytes().unwrap_or(0));
    Ok(Arc::new(Core {
        settings: settings.clone(),
        library,
        lattice,
        tasks,
        io,
        gpu,
        kernels,
        device_lanes: OnceLock::new(),
        pool,
        released: Arc::new(ReleasedBuffers::new()),
        host_pinned_bytes,
        host_budget,
        account,
        pool_bytes,
        started,
        teardown,
        guards,
    }))
}

#[cfg(test)]
#[path = "../tests/unit/runtime/seat.rs"]
mod seat_tests;

#[cfg(test)]
#[path = "../tests/unit/runtime/owner.rs"]
mod owner_tests;

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the fake port's reads are shared between the test and the closures the reader is given"
)]
mod tests {
    use std::fs;
    use std::io;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::thread;

    use euhedral_core::frames::FrameBox;

    const HANG: Duration = Duration::from_secs(60);
    use euhedral_core::ingest::DeadLetterReason;
    use euhedral_graph::testing::{FakeTimeline, StepClock};
    use euhedral_graph::{Stage, StageCx, StageError, StageGraphSpec, StageSpec, Submitted};
    use euhedral_inference_settings::{Auto, ModelSettings};

    use super::*;
    use crate::composite::Replacement;
    use crate::frames::{Kind, settled_step, step};
    use crate::residency::disk::{DiskUse, ReadDone, ReadPort, ReadSpec};
    use euhedral_inference_edrl::WriteClaim;
    use euhedral_inference_model::residency::offload::WindowGeometry;

    fn composite_of(sources: &[&Path]) -> Composite {
        Composite {
            replacements: sources
                .iter()
                .map(|source| Replacement {
                    source: source.to_path_buf(),
                    objects: Vec::new(),
                })
                .collect(),
            ..Composite::default()
        }
    }

    fn file_in(directory: &tempfile::TempDir, name: &str) -> PathBuf {
        let path = directory.path().join(name);
        fs::write(&path, b"bytes").unwrap();
        path
    }

    #[test]
    fn the_base_and_every_source_of_a_composite_are_held() {
        let directory = tempfile::tempdir().unwrap();
        let (base, first, second) = (
            file_in(&directory, "base.edrl"),
            file_in(&directory, "first.edrl"),
            file_in(&directory, "second.edrl"),
        );
        let held = hold_artifacts(&base, &composite_of(&[&first, &second])).unwrap();
        for path in [&base, &first, &second] {
            assert!(
                matches!(WriteClaim::take(path), Err(GuardError::Held { .. })),
                "{} is held",
                path.display()
            );
        }
        drop(held);
        for path in [&base, &first, &second] {
            WriteClaim::take(path).unwrap();
        }
    }

    #[test]
    fn a_composite_without_replacements_holds_the_base_alone() {
        let directory = tempfile::tempdir().unwrap();
        let (base, other) = (file_in(&directory, "base.edrl"), file_in(&directory, "other.edrl"));
        let held = hold_artifacts(&base, &Composite::default()).unwrap();
        assert_eq!(held.len(), 1);
        assert!(WriteClaim::take(&base).is_err());
        WriteClaim::take(&other).unwrap();
    }

    #[test]
    fn a_missing_source_refuses_the_start_by_path_and_releases_the_holds_taken_before_it() {
        let directory = tempfile::tempdir().unwrap();
        let (base, first) = (file_in(&directory, "base.edrl"), file_in(&directory, "first.edrl"));
        let missing = directory.path().join("missing.edrl");
        let refusal = hold_artifacts(&base, &composite_of(&[&first, &missing])).unwrap_err();
        assert!(
            refusal.to_string().contains(&missing.display().to_string()),
            "{refusal}"
        );
        WriteClaim::take(&base).unwrap();
        WriteClaim::take(&first).unwrap();
    }

    #[test]
    fn the_stage_ring_holds_the_quanta_in_flight_in_a_power_of_two() {
        let bound = Plan::stage_bound();
        let one = stage_ring(quanta_for(1));
        assert!(one.is_power_of_two() && one >= bound * STAGE_RING_QUANTA);
        for sequences in [1, 2, 3, 8, 100] {
            let ring = stage_ring(quanta_for(sequences));
            assert!(ring.is_power_of_two(), "{sequences}");
            assert!(ring >= bound * STAGE_RING_QUANTA * sequences, "{sequences}");
            assert!(
                ring / 2 < bound * STAGE_RING_QUANTA * sequences,
                "{sequences}: the smallest power of two"
            );
        }
        assert_eq!(
            stage_ring(usize::MAX),
            MAX_STAGE_RING,
            "a count too large for the ring is bounded, not wrapped"
        );
    }

    #[test]
    fn a_count_beyond_the_rows_of_a_pass_is_refused_before_anything_opens() {
        let mut settings = BatchingSettings {
            max_sequences: 100_000,
            ..BatchingSettings::default()
        };
        assert!(
            check_stated_sequences(&settings).is_ok(),
            "an unresolved chunk bounds nothing; the check runs again once it is resolved"
        );
        settings.prefill_chunk_tokens = Auto::Value(512);
        settings.max_sequences = 1;
        assert!(check_stated_sequences(&settings).is_ok());
        settings.max_sequences = 0;
        assert!(
            check_stated_sequences(&settings).is_ok(),
            "automatic is bounded by the plan"
        );
        settings.max_sequences = 512;
        assert!(check_stated_sequences(&settings).is_ok());
        settings.max_sequences = 100_000;
        let error = check_stated_sequences(&settings).unwrap_err().to_string();
        assert!(error.contains("batching.max-sequences"), "{error}");
        settings.max_sequences = 5;
        settings.max_tokens_per_pass = Auto::Value(4);
        assert!(check_stated_sequences(&settings).is_err());
    }

    /// A port whose reads end when the test says.
    #[derive(Default)]
    struct Reads(Mutex<Vec<ReadDone>>);

    impl ReadPort for Arc<Reads> {
        fn start(&self, _spec: ReadSpec, done: ReadDone) -> io::Result<()> {
            self.0.lock().unwrap().push(done);
            Ok(())
        }
        fn has_direct(&self) -> bool {
            false
        }
        fn file_len(&self) -> u64 {
            u64::MAX
        }
    }

    fn teardown_with_disk(bound: Duration) -> (Arc<Teardown>, DiskReader, Arc<Reads>) {
        let geometry = WindowGeometry {
            slots: 1,
            slot_bytes: 4096,
        };
        let reads = Arc::new(Reads::default());
        let reader = DiskReader::new(
            Arc::new(Arc::clone(&reads)),
            geometry,
            Box::new(|work| {
                work();
                true
            }),
        );
        let (host, tasks, ..) = host_and_tasks(|_frame, _reason| {});
        let teardown = Teardown::with_cancel_bound(host, tasks, bound);
        teardown.hold_disk(reader.clone());
        (teardown, reader, reads)
    }

    /// A host runtime whose dead letters go to `dead_letter`, and an engine pool on it that waits on one stepped lane.
    fn host_and_tasks(
        dead_letter: impl Fn(FrameBox, DeadLetterReason) + Send + Sync + 'static,
    ) -> (Arc<HostRuntime>, Arc<Tasks>, Arc<StepClock>, Arc<FakeTimeline>) {
        let settings = Settings::with_model(ModelSettings::default());
        let host =
            Arc::new(HostRuntime::start(&settings, AsyncIoOptions::default(), dead_letter).expect("the host starts"));
        let tasks = Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false)
            .map(Arc::new)
            .expect("the pool attaches");
        let clock = StepClock::new();
        let (lanes, mut timelines) = FakeTimeline::pool_stepped(&["lane"], &clock);
        tasks.watch(lanes).expect("the lanes open once");
        (host, tasks, clock, timelines.remove(0))
    }

    /// A layer that says when it was told to drain, and ends when the test says.
    struct Gate {
        name: &'static str,
        order: Arc<Mutex<Vec<&'static str>>>,
        drained: Arc<Handoff<()>>,
        forced: Arc<Handoff<&'static str>>,
        ended: Mutex<Option<Callback>>,
    }

    impl Gate {
        fn end(&self) {
            let callback = self.ended.lock().unwrap().take().expect("the close asked for the end");
            callback();
        }
    }

    impl Drains for Gate {
        fn drain(&self) {
            self.order.lock().unwrap().push(self.name);
            self.drained.send(());
        }

        fn when_drained(&self, callback: Callback) -> Result<(), Callback> {
            *self.ended.lock().unwrap() = Some(callback);
            Ok(())
        }

        fn force(&self) {
            self.forced.send(self.name);
        }
    }

    #[test]
    fn a_graceful_close_drains_each_layer_only_after_the_one_above_it_ended_and_the_pool_last() {
        let letters = Handoff::<DeadLetterReason>::new();
        let heard = Arc::clone(&letters);
        let (host, tasks, clock, timeline) = host_and_tasks(move |frame, reason| {
            // Dropping the frame tells its work that it never ran.
            drop(frame);
            heard.send(reason);
        });
        let teardown = Teardown::with_cancel_bound(host, Arc::clone(&tasks), Duration::from_secs(60));
        let order = Arc::new(Mutex::new(Vec::new()));
        let gates: Vec<Arc<Gate>> = ["top", "bottom"]
            .into_iter()
            .map(|name| {
                Arc::new(Gate {
                    name,
                    order: Arc::clone(&order),
                    drained: Handoff::new(),
                    forced: Handoff::new(),
                    ended: Mutex::new(None),
                })
            })
            .collect();
        teardown.hold_layers(gates.iter().map(|gate| Arc::clone(gate) as Arc<dyn Drains>).collect());
        // A task the pool holds until the lane reaches its marker keeps the pool from ending.
        let held = Handoff::<bool>::new();
        let marker = timeline.submit(Duration::from_millis(1), &[]);
        let work = Arc::clone(&held);
        assert!(tasks.after(marker, step(Kind::Startup, 0, move || work.send(true))));
        let closed = Handoff::<()>::new();
        let signal = Arc::clone(&closed);
        let closer = Arc::clone(&teardown);
        let thread = thread::spawn(move || {
            closer.close();
            signal.send(());
        });
        assert!(
            gates[0].drained.wait(HANG).is_ok(),
            "the top layer was never told to drain"
        );
        assert_eq!(
            *order.lock().unwrap(),
            ["top"],
            "the layer below drained before the top one ended"
        );
        let early = Handoff::<bool>::new();
        let work = Arc::clone(&early);
        assert!(
            tasks.run(Kind::Startup, 1, move || work.send(true)),
            "the pool closed while a layer above it was still draining"
        );
        assert_eq!(early.wait(HANG).ok(), Some(true));
        gates[0].end();
        assert!(
            gates[1].drained.wait(HANG).is_ok(),
            "the bottom layer was never told to drain"
        );
        gates[1].end();
        // The last layer ended, so the pool is closing; it still holds the task behind the marker, so it has not
        // ended and still takes a task.
        let late = Handoff::<bool>::new();
        let work = Arc::clone(&late);
        assert!(
            tasks.offer(settled_step(Kind::Startup, 0, move |ran| work.send(ran))),
            "the pool refused a task before it ended"
        );
        assert_eq!(
            late.wait(HANG).ok(),
            Some(true),
            "the task the closing pool took never ran"
        );
        clock.advance_by(Duration::from_millis(1));
        assert_eq!(held.wait(HANG).ok(), Some(true), "the task the pool held never ran");
        assert!(closed.wait(HANG).is_ok(), "the close never reached the lattice");
        thread.join().expect("the closer ended");
    }

    /// What a quantum holds: tells `released` when it is dropped.
    struct Lease {
        released: Arc<Handoff<()>>,
    }

    impl Drop for Lease {
        fn drop(&mut self) {
            self.released.send(());
        }
    }

    /// A stage that waits for a time the stepped clock never reaches.
    struct Waits {
        until: Instant,
    }

    impl Stage<Lease> for Waits {
        fn run(&self, _quantum: &Lease, _cx: &StageCx<'_>) -> Result<Submitted, StageError> {
            Err(StageError::RetryAt(self.until))
        }
    }

    /// A graph of one `stage` on `host`'s lattice.
    fn graph_of<Q: Send + Sync + 'static>(
        host: &HostRuntime,
        clock: &Arc<StepClock>,
        stage: Arc<dyn Stage<Q>>,
    ) -> Arc<StageGraph<Q>> {
        let (lanes, _timelines) = FakeTimeline::pool_stepped(&["lane"], clock);
        let graph_clock = Clock::stepped(Arc::clone(clock));
        let mut spec = StageGraphSpec::new();
        spec.stage(StageSpec {
            name: "waits",
            lanes: Vec::new(),
        });
        StageGraph::new(
            spec,
            vec![stage],
            GraphRuntime {
                lanes,
                clock: graph_clock,
                retries: Arc::new(RetryCounts::default()),
                retry_backstop: DEFAULT_RETRY_BACKSTOP,
            },
            host.lattice(),
            NonZeroUsize::MIN,
            |quantum, _outcome| drop(quantum),
        )
        .expect("the graph is built")
    }

    /// A graph whose one quantum waits for ever.
    fn waiting_graph(host: &HostRuntime, clock: &Arc<StepClock>) -> Arc<StageGraph<Lease>> {
        let until = Clock::stepped(Arc::clone(clock)).now() + Duration::from_secs(3600);
        graph_of(host, clock, Arc::new(Waits { until }))
    }

    #[test]
    fn a_forced_close_releases_what_the_quantum_of_a_graph_that_waits_for_ever_holds() {
        let (host, tasks, clock, _timeline) = host_and_tasks(|frame, _reason| drop(frame));
        let released = Handoff::<()>::new();
        let graph = waiting_graph(&host, &clock);
        drop(
            graph
                .start(
                    Lease {
                        released: Arc::clone(&released),
                    },
                    [],
                    None,
                )
                .expect("the quantum starts"),
        );
        let teardown = Teardown::with_cancel_bound(host, tasks, Duration::from_millis(10));
        teardown.hold_layers(vec![Arc::clone(&graph) as Arc<dyn Drains>]);
        // The graph holds a quantum that never ends, so the graceful close never reaches the lattice: it is forced.
        teardown.close();
        assert!(
            released.wait(HANG).is_ok(),
            "the forced close left the quantum alive, holding what it held"
        );
    }

    #[test]
    fn a_forced_close_ends_the_layers_from_the_bottom_up_and_the_task_pool_last() {
        let letters = Handoff::<DeadLetterReason>::new();
        let heard = Arc::clone(&letters);
        let (host, tasks, clock, timeline) = host_and_tasks(move |frame, reason| {
            drop(frame);
            heard.send(reason);
        });
        let teardown = Teardown::with_cancel_bound(host, Arc::clone(&tasks), Duration::from_millis(10));
        let order = Arc::new(Mutex::new(Vec::new()));
        let gates: Vec<Arc<Gate>> = ["top", "bottom"]
            .into_iter()
            .map(|name| {
                Arc::new(Gate {
                    name,
                    order: Arc::clone(&order),
                    drained: Handoff::new(),
                    forced: Handoff::new(),
                    ended: Mutex::new(None),
                })
            })
            .collect();
        teardown.hold_layers(gates.iter().map(|gate| Arc::clone(gate) as Arc<dyn Drains>).collect());
        let held = Handoff::<bool>::new();
        let marker = timeline.submit(Duration::from_millis(1), &[]);
        let work = Arc::clone(&held);
        assert!(tasks.after(marker, settled_step(Kind::Startup, 0, move |ran| work.send(ran))));
        // The top layer never ends, so the close is forced.
        teardown.close();
        assert_eq!(
            gates[1].forced.wait(HANG).ok(),
            Some("bottom"),
            "the bottom layer was never forced"
        );
        assert_eq!(
            gates[0].forced.wait(HANG).ok(),
            Some("top"),
            "the top layer was never forced"
        );
        assert_eq!(
            held.wait(HANG).ok(),
            Some(false),
            "the task the forced close found in the pool ran, or was lost without being told"
        );
        drop((clock, letters));
    }

    fn read_of_one_use(reader: &DiskReader) -> Arc<Mutex<Vec<String>>> {
        let failures = Arc::new(Mutex::new(Vec::new()));
        let told = Arc::clone(&failures);
        let use_ = DiskUse {
            name: "w".to_string(),
            file_offset: 0,
            bytes: 100,
            slot: 0,
        };
        reader
            .enqueue(1, vec![use_], Arc::new(move |why| told.lock().unwrap().push(why)))
            .expect("accepted");
        failures
    }

    #[test]
    fn closing_the_teardown_closes_the_disk_reader_once() {
        let (teardown, reader, reads) = teardown_with_disk(Duration::from_secs(10));
        teardown.close();
        assert!(!teardown.disk_stuck(), "no read was in flight");
        // A closed reader reads nothing more: a use posted to it is failed, and no read starts.
        let failures = read_of_one_use(&reader);
        assert_eq!(failures.lock().unwrap().len(), 1);
        assert!(reads.0.lock().unwrap().is_empty());
        // The reader was taken: a second close has none to close and is harmless.
        teardown.close();
        assert!(!teardown.disk_stuck());
    }

    #[test]
    fn a_read_still_in_flight_when_the_close_gives_up_marks_the_disk_stuck() {
        let (teardown, reader, reads) = teardown_with_disk(Duration::from_millis(1));
        let _failures = read_of_one_use(&reader);
        assert_eq!(reads.0.lock().unwrap().len(), 1);
        teardown.close();
        assert!(teardown.disk_stuck(), "the window may still be written to");
    }

    #[test]
    fn a_forced_close_with_a_read_in_flight_marks_the_disk_stuck_and_one_without_does_not() {
        let (teardown, reader, reads) = teardown_with_disk(Duration::from_secs(10));
        let _failures = read_of_one_use(&reader);
        assert_eq!(reads.0.lock().unwrap().len(), 1);
        teardown.close_by(Closing::Forced);
        assert!(teardown.disk_stuck(), "the window may still be written to");
        let (clean, _reader, _reads) = teardown_with_disk(Duration::from_secs(10));
        clean.close_by(Closing::Forced);
        assert!(!clean.disk_stuck(), "no read was in flight");
    }
}
