//! The startup of a Flash-Next engine, as a chain of frames over the runtime's task pool.
//!
//! The dense startup ([`crate::startup`]) is one chain too; this one differs where the model does. The steps, in order:
//! 1. open the artifact and read its header and footer, then its metadata, tables and tokenizer;
//! 2. parse them and check the inventory against the configuration (nothing is allocated yet);
//! 3. open the lanes, then plan the placement of every object against the device and the host, and admit the plan;
//! 4. allocate the weight arena, the host arena, the expert cache's memory and its pinned staging, and the region the
//!    shared expert's widened down projections go to;
//! 5. upload the fixed objects ([`crate::residency::loader`]), then widen the shared down projections on a lane;
//! 6. build the n-gram tables over the file and the expert cache over the lattice, and deliver the [`FlashModel`].
//!
//! The workspace, the sequence state and the graphs are the session's: they are made over the model this delivers.
//! A plan this upload cannot serve (staged or cached fixed objects, pinned n-gram tables, experts all held in RAM) is
//! refused before the device is touched, naming the object.

use std::fmt;
use std::fs::File;
use std::io;
use std::mem::{self, ManuallyDrop};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use euhedral_core::frames::FrameBox;
use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel;
use euhedral_inference_cuda::{DeviceBuffer, DevicePtr, HostWeightsArena, PinnedBuffer, PinnedPool, PooledPinned};
use euhedral_inference_edrl::{
    ArtifactGuard, ComponentGroup, DETECT_BYTES, FLASH_HEADER_BYTES, FOOTER_BYTES, FlashArtifact, FlashConfig,
    FlashHeader, FlashLayerType, FlashTensor, ModelFamily, ReadPlan, TokenizerFooter, TokenizerSection, content_end,
    shard_name,
};
use euhedral_inference_settings::{KvFormat, Qwen4ExpertRouting, Settings};
use euhedral_io::{AsyncIo, OpenSpec, OwnedFile};
use euhedral_memory::{Claim, SlotArena, TierPool};

use super::assembly::{ngram_ids, sequence_spec};
use super::compact_boot::{self, Bound, DEVICE_AUX_BYTES, PINNED_DIRECTORY_BYTES, UploadRing};
use super::compact_route::{Bank as CompactBank, MAX_PREFILL_ROWS};
use super::engine::CloseRefusal;
use super::load::{FixedLayout, FixedWeights, Home, PadJob, layer_prefix, pad_launches, padding};
use super::moe::routing::DescriptorLayout;
use super::ple::{FileShard, NgramRows, ShardBytes};
use super::prefix_geometry::{Admitted, Geometry};
use super::replay::Layers;
use super::start::{check_settings, family_of};
use super::static_bank::populate::{self, PublishedBank};
use super::static_bank::{StaticBankPlan, StaticChoice, UPLOAD_BYTES};
use super::step::{Buckets, MAX_INDEXED_PREFILL_CHUNK_TOKENS, indexed_prefill_kernels, indexed_prefill_shape};
use super::{FlashError, head_sidecar};
use crate::error::EngineError;
use crate::frames::{Kind, Task, transition};
use crate::residency::expert_cache::{
    CacheConfig, CacheError, CopyLane, DeviceSlots, ExpertCache, Frames, RuntimeLanes,
};
use crate::residency::experts::{
    ExpertError, ExpertLayout, ExpertStore, FilePartPort, FileRecordSource, HostArena, PartPort, RamTier,
};
use crate::residency::loader::{self, LoadOutcome, Ring, UploadClaims};
use crate::runtime::{Closing, Core, RuntimeOwner, build_flash};
use crate::stages::sampling::KEY_BYTES;
use crate::startup::{self, read_region};
use euhedral_inference_model::flash::buffers::Weight;
use euhedral_inference_model::flash::sequence::Op;
use euhedral_inference_model::flash_config::{FlashModelConfig, LARGEST_PREFILL_CHUNK_TOKENS};
use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;
use euhedral_inference_model::residency::accounting::PlanReservation;
use euhedral_inference_model::residency::budget::DiskReadPiece;
use euhedral_inference_model::residency::budget::{BudgetSource, HostBudget};
use euhedral_inference_model::residency::consumers::Consumer;
use euhedral_inference_model::residency::flash::{
    ExpertStoreMode, FlashMode, FlashPlan, FlashPlanInputs, NgramMode, plan_flash_with_compact, plan_flash_with_head,
};
use euhedral_inference_model::residency::layout::PAGE_TOKENS;
use euhedral_inference_model::residency::planner::LocationBytes;
use euhedral_inference_model::workspace_layout::input_record_bytes;
use euhedral_inference_runtime::{Handoff, raw_file};

/// What a Flash-Next start delivers: the model on the device, or why it did not start.
pub type FlashReady = Arc<Handoff<Result<FlashModel, EngineError>>>;

/// A chain of reads: each range is read in turn, and `then` gets every one's bytes in order, or the first failure.
type Reads = Box<dyn FnOnce(Result<Vec<Vec<u8>>, EngineError>) + Send>;

/// The widened copies of the shared expert's down projections, one per layer that has one.
#[derive(Clone, Debug)]
pub struct PaddedDown {
    jobs: Vec<PadJob>,
    /// Where the widened copies are; `None` when there are none.
    base: Option<DevicePtr>,
}

impl PaddedDown {
    /// No widened copies.
    #[cfg(test)]
    pub(crate) fn none() -> Self {
        Self {
            jobs: Vec::new(),
            base: None,
        }
    }

    /// The widened down projection of `layer`; `None` for a layer that has none (the width needed no widening, or the
    /// layer's tensor is not a plain NVFP4 one).
    pub fn weight(&self, layer: u32) -> Option<Weight> {
        let base = self.base?;
        self.jobs.iter().find(|job| job.layer == layer).map(|job| Weight {
            address: base.offset(job.target_offset),
            bytes: job.target_bytes,
        })
    }
}

/// What the model holds on the device and the host, freed together by [`FlashModel::shutdown`]. Fields drop in
/// declaration order: the cache, whose slots and staging the others back, goes first.
struct Held {
    static_bank: Option<PublishedBank>,
    compact_bank: Option<Arc<CompactBank>>,
    cache: Option<Arc<ExpertCache>>,
    expert_memory: Option<DeviceBuffer>,
    pad: Option<DeviceBuffer>,
    _arena: DeviceBuffer,
    _host: Option<Arc<HostWeightsArena>>,
    /// The arenas' bytes in the memory account, released when they are freed.
    claims: Vec<Claim>,
}

/// A Flash-Next model on the device: its fixed weights by address, its expert cache, its n-gram tables, and the
/// tokenizer it was started with. Built by [`start`]; freed only by [`FlashModel::shutdown`], because freeing waits
/// for the device.
pub struct FlashModel {
    pub artifact: Arc<FlashArtifact>,
    pub dimensions: FlashModelConfig,
    pub plan: FlashPlan,
    pub weights: FixedWeights,
    pub padded_down: PaddedDown,
    /// The n-gram table of each layer that has one, by layer.
    pub tables: Vec<(u32, Arc<NgramRows>)>,
    core: Arc<Core>,
    held: ManuallyDrop<Held>,
    reservation: Option<PlanReservation>,
    pub(super) admitted_pinned: u64,
    pub(super) ple_lookahead: Option<Arc<super::ple::prepared::Allowance>>,
    pub(super) prompt_checkpoint: Option<Admitted>,
}

impl fmt::Debug for FlashModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("FlashModel").finish_non_exhaustive()
    }
}

impl FlashModel {
    pub(super) fn admitted_pageable(&self) -> u64 {
        self.reservation
            .as_ref()
            .map_or(0, |reservation| reservation.admitted().host - self.admitted_pinned)
    }

    pub(super) fn has_int8_head(&self) -> bool {
        self.weights
            .output_head()
            .is_ok_and(|weight| matches!(weight, super::head::HeadWeights::Int8(_)))
    }

    pub(super) fn static_bank_view(&self) -> Option<super::static_bank::BankView> {
        self.held.static_bank.as_ref().map(PublishedBank::view)
    }

    pub(super) fn compact_bank(&self) -> Option<Arc<CompactBank>> {
        self.held.compact_bank.clone()
    }

    /// The admitted immutable device bank, when installed.
    pub fn static_bank_plan(&self) -> Option<&StaticBankPlan> {
        self.held.static_bank.as_ref().map(|bank| &bank.plan)
    }

    /// The routed-expert cache.
    pub fn cache(&self) -> Option<&ExpertCache> {
        self.held.cache.as_deref()
    }

    /// The routed-expert cache, shared with the layers that fetch from it. Whoever holds it lets go before
    /// [`FlashModel::shutdown`] frees the device memory its slots lie in.
    pub fn shared_cache(&self) -> Option<Arc<ExpertCache>> {
        self.held.cache.clone()
    }

    /// The engine's runtime: its library, pinned pool, lanes and task pool.
    pub(crate) fn core(&self) -> &Arc<Core> {
        &self.core
    }

    /// The device address of the cache's slots: its memory, `plan.expert_cache.bytes()` long.
    pub fn expert_memory(&self) -> DevicePtr {
        self.held
            .expert_memory
            .as_ref()
            .map_or(DevicePtr::NULL, DeviceBuffer::ptr)
    }

    /// Stops the engine: closes the task pool and the lattice with `owner`, then frees the device memory. Call it from the
    /// thread that started the engine, once no frame is running. `engine_ended` is [`FlashEngine::close`]'s answer: when
    /// it is `false` a graph may still read the weights, the expert cache and the pool, so nothing is freed and the
    /// model is forgotten (its device memory stays allocated until the process exits, and the bytes are logged). Else
    /// the cache's loads end first, and the memory is freed unless they do not end.
    ///
    /// [`FlashEngine::close`]: super::engine::FlashEngine::close
    pub fn shutdown(self, owner: RuntimeOwner, engine_ended: bool) {
        // The refusal is already logged, and a start that failed has no caller to tell.
        let bound = self.core.teardown.cancel_bound;
        let _ = self.shutdown_closing(owner, |_| engine_ended, Closing::within(bound));
    }

    /// [`shutdown`](FlashModel::shutdown) as `closing` says. `close_engine` closes the engine's sequence, waiting at
    /// most the bound it is given for the claim, and answers as [`FlashEngine::close`] does. A graceful close calls it
    /// first, with what is left of the deadline, then waits for the cache's loads and for the layers until the deadline
    /// and forces what has not ended; a forced close closes the lattice first, which ends the cache's source and the
    /// engine's graphs, then calls it with no wait, and frees only if the engine ended and the cache then reports no
    /// load left. A model that is not freed is forgotten, its bytes logged, and the reason returned as the error.
    ///
    /// [`FlashEngine::close`]: super::engine::FlashEngine::close
    pub fn shutdown_closing(
        self,
        owner: RuntimeOwner,
        close_engine: impl FnOnce(Duration) -> bool,
        closing: Closing,
    ) -> Result<(), EngineError> {
        self.shutdown_model(
            owner,
            |bound| {
                if close_engine(bound) {
                    Ok(())
                } else {
                    Err(CloseRefusal::Active)
                }
            },
            closing,
            None,
        )
    }

    pub(super) fn shutdown_model(
        mut self,
        owner: RuntimeOwner,
        close_engine: impl FnOnce(Duration) -> Result<(), CloseRefusal>,
        closing: Closing,
        original_window: Option<Duration>,
    ) -> Result<(), EngineError> {
        // A graceful close decides before the lattice closes: the cache's loads end on it.
        let before = match closing {
            Closing::Within(_) => {
                let ended = close_engine(closing.left());
                Ok(Release::from_close(ended, original_window, || {
                    let static_bank = self.held.static_bank.is_some();
                    if !self.retire_static_bank(closing.left()) || !self.cache_ended(closing.left()) {
                        return false;
                    }
                    if static_bank {
                        let forced = self.cache().map_or(0, |cache| cache.stats().forced_leases);
                        if forced != 0 {
                            log::error!("the device expert bank closed with {forced} forced leases");
                            return false;
                        }
                        log::info!("device expert bank drained with zero forced leases");
                    }
                    true
                }))
            }
            Closing::Forced => Err(close_engine),
        };
        let allocated = self.core.teardown.device_bytes.load(Ordering::Acquire);
        let teardown = Arc::clone(&self.core.teardown);
        let result = owner.shutdown_with(closing, move || {
            let decided = before.unwrap_or_else(|close_engine| {
                let ended = close_engine(Duration::ZERO);
                if ended.is_ok() && (self.held.static_bank.is_some() || self.held.compact_bank.is_some()) {
                    return Release::Keep("forced shutdown cannot confirm the device expert bank's final reader");
                }
                Release::from_close(ended, original_window, || self.cache_ended(Duration::ZERO))
            });
            let decided = decided
                .after_teardown(|| self.held.cache.as_deref().is_none_or(ExpertCache::writes_retired))
                .after_disk_teardown(|| {
                    self.ple_lookahead
                        .as_ref()
                        .is_none_or(|allowance| allowance.released_after_shutdown())
                });
            conclude(decided, allocated, self, FlashModel::release)
        });
        counted(&result, &teardown.device_bytes, allocated);
        result
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "the engine owner waits for confirmed device retirement during shutdown"
    )]
    fn retire_static_bank(&mut self, bound: Duration) -> bool {
        if self.held.static_bank.is_none() && self.held.compact_bank.is_none() {
            return true;
        }
        let Some(marker) = self.core.fence_static_route() else {
            return false;
        };
        let done = euhedral_inference_runtime::Handoff::new();
        let notify = Arc::clone(&done);
        let tasks = Arc::clone(&self.core.tasks);
        let confirm = Arc::clone(&tasks);
        let offered = tasks.after(
            marker,
            transition(
                Kind::Startup,
                0,
                (),
                move |_| confirm.confirmed(marker),
                move |(), confirmed| {
                    notify.send(confirmed == Some(true));
                },
            ),
        );
        if !offered || done.wait(bound) != Ok(true) {
            return false;
        }
        if let Some(bank) = self.held.static_bank.take() {
            drop(bank.release_leases(Some(marker)));
        }
        true
    }

    /// Whether the expert cache's loads ended within `bound` (no cache: they did).
    fn cache_ended(&self, bound: Duration) -> bool {
        self.held.cache.as_deref().is_none_or(|cache| wait_closed(cache, bound))
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "no-wait, shutdown's: freeing device memory waits for the device, on the thread that owns the engine"
    )]
    fn release(self) {
        let Self {
            held,
            reservation,
            ple_lookahead,
            core,
            ..
        } = self;
        drop(ManuallyDrop::into_inner(held));
        drop(ple_lookahead);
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

/// Whether a model's memory may be freed at shutdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Release {
    Free,
    /// Nothing is freed, for the reason.
    Keep(&'static str),
    Deadline(Option<Duration>),
}

impl Release {
    /// The cache can close only after the sequence ended.
    fn from_close(
        ended: Result<(), CloseRefusal>,
        original_window: Option<Duration>,
        cache_ended: impl FnOnce() -> bool,
    ) -> Release {
        match ended {
            Err(CloseRefusal::Deadline) => return Release::Deadline(original_window),
            Err(refusal) => return Release::Keep(refusal.reason()),
            Ok(()) => {}
        }
        if !cache_ended() {
            return Release::Keep("the expert cache did not end its loads");
        }
        Release::Free
    }

    fn after_teardown(self, expert_writes_retired: impl FnOnce() -> bool) -> Release {
        if matches!(self, Release::Free) && !expert_writes_retired() {
            Release::Keep("the device did not confirm every expert write")
        } else {
            self
        }
    }

    fn after_disk_teardown(self, disk_slots_retired: impl FnOnce() -> bool) -> Release {
        if matches!(self, Release::Free) && !disk_slots_retired() {
            Release::Keep("the disk did not return every prepared PLE slot")
        } else {
            self
        }
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, shutdown's: the owner of the engine waits, before the lattice closes, for the cache's owner to end \
              its loads"
)]
fn wait_closed(cache: &ExpertCache, bound: Duration) -> bool {
    cache.close().wait(bound).is_ok()
}

/// Frees a model only after the lattice closed and its readers retired. An unretired model is retained and
/// the error names the reason and how many bytes it holds.
fn conclude<M>(decided: Release, allocated: u64, model: M, free: impl FnOnce(M)) -> Result<(), EngineError> {
    let why = match decided {
        Release::Free => {
            free(model);
            return Ok(());
        }
        Release::Keep(why) => why.to_owned(),
        Release::Deadline(Some(window)) => format!(
            "the sequence owner did not close within the {} ms shutdown window",
            window.as_millis()
        ),
        Release::Deadline(None) => CloseRefusal::Deadline.reason().to_owned(),
    };
    let left = format!("{why}; {allocated} bytes of device memory stay allocated until the process exits");
    log::error!("{left}");
    mem::forget(model);
    Err(EngineError::Runtime(left))
}

/// Counts a kept model's `allocated` bytes again: the owner's shutdown counted them as freed.
fn counted(result: &Result<(), EngineError>, device_bytes: &AtomicU64, allocated: u64) {
    if result.is_err() {
        device_bytes.store(allocated, Ordering::Release);
    }
}

/// Starts the Flash-Next engine of `settings` on the CUDA library at `library`, and returns at once: the rest runs as
/// frames. The returned hand-off gets the model when it is on the device, or the error that stopped the start (before
/// anything was allocated, when the artifact or the plan is what failed). Keep the owner until the engine is done:
/// [`FlashModel::shutdown`] takes it.
pub fn start(settings: &Settings, library: &Path, close_timeout: Option<Duration>) -> (RuntimeOwner, FlashReady) {
    start_with_artifact(settings, library, close_timeout, None)
}

/// Starts a Flash model whose tokenizer was read from `opened`. The engine admits only that file.
pub fn start_over_artifact(
    settings: &Settings,
    library: &Path,
    close_timeout: Option<Duration>,
    opened: &File,
) -> (RuntimeOwner, FlashReady) {
    start_with_artifact(settings, library, close_timeout, Some(opened))
}

fn start_with_artifact(
    settings: &Settings,
    library: &Path,
    close_timeout: Option<Duration>,
    opened: Option<&File>,
) -> (RuntimeOwner, FlashReady) {
    let ready: FlashReady = Handoff::new();
    // The settings are refused before the runtime is built: nothing is opened or allocated for a start that cannot serve them.
    let kv_format = match check_settings(settings) {
        Ok((_, kv_format)) => kv_format,
        Err(error) => {
            ready.send(Err(error));
            return (RuntimeOwner::idle(), ready);
        }
    };
    let sidecar = match settings
        .qwen4_int8_output_head
        .as_deref()
        .map(head_sidecar::HeadSidecar::scan_path)
        .transpose()
    {
        Ok(sidecar) => sidecar,
        Err(error) => {
            ready.send(Err(error));
            return (RuntimeOwner::idle(), ready);
        }
    };
    match build_flash(settings, library, close_timeout, opened) {
        Ok(core) => {
            let owner = RuntimeOwner::over(Arc::clone(&core.teardown));
            begin(core, Arc::clone(&ready), kv_format, sidecar);
            (owner, ready)
        }
        Err(error) => {
            ready.send(Err(error));
            (RuntimeOwner::idle(), ready)
        }
    }
}

/// The start in flight: the shared parts and the hand-off to send.
struct Boot {
    kv_format: KvFormat,
    core: Arc<Core>,
    ready: Option<FlashReady>,
    reservation: Option<PlanReservation>,
    admitted_pinned: u64,
    head_sidecar: Option<head_sidecar::HeadSidecar>,
    head_file: Option<OwnedFile>,
    compact: Option<Bound>,
    upload_ring: Option<UploadRing>,
    compact_bank: Option<Arc<CompactBank>>,
    ple_lookahead: Option<Arc<super::ple::prepared::Allowance>>,
    prompt_checkpoint: Option<Admitted>,
}

impl Boot {
    fn fail(mut self, error: EngineError) {
        drop(self.ple_lookahead.take());
        if let Some(ready) = self.ready.take() {
            ready.send(Err(error));
        }
    }

    /// Offers `work` as the next frame of the start. A refused frame is dropped, which ends the start.
    fn then(self, work: impl FnOnce(Boot) + Send + 'static) {
        let core = Arc::clone(&self.core);
        core.tasks.run(Kind::Startup, 0, move || work(self));
    }

    fn stage<T: Send + 'static, R: Send + 'static>(
        self,
        inputs: T,
        run: impl FnOnce(&mut Boot, &mut T) -> Result<R, EngineError> + Send + 'static,
        next: impl FnOnce(Boot, T, R) + Send + 'static,
    ) {
        let tasks = Arc::clone(&self.core.tasks);
        tasks.offer(transition(
            Kind::Startup,
            0,
            (self, inputs),
            move |(boot, inputs)| run(boot, inputs),
            move |(boot, inputs), result| match result {
                Some(Ok(result)) => next(boot, inputs, result),
                Some(Err(error)) => boot.fail(error),
                None => boot.fail(EngineError::Runtime("a Flash startup frame did not finish".to_string())),
            },
        ));
    }

    fn reservation(&mut self) -> Result<&mut PlanReservation, EngineError> {
        self.reservation
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("the plan was not admitted before its allocations".to_string()))
    }
}

impl Drop for Boot {
    fn drop(&mut self) {
        // A frame dropped before it ran must not leave the main thread waiting on the hand-off.
        if let Some(ready) = self.ready.take() {
            ready.send(Err(EngineError::Runtime(
                "the startup was abandoned: a frame was dropped before it ran".to_string(),
            )));
        }
    }
}

fn begin(core: Arc<Core>, ready: FlashReady, kv_format: KvFormat, head_sidecar: Option<head_sidecar::HeadSidecar>) {
    let boot = Boot {
        kv_format,
        core,
        ready: Some(ready),
        reservation: None,
        admitted_pinned: 0,
        head_sidecar,
        head_file: None,
        compact: None,
        upload_ring: None,
        compact_bank: None,
        ple_lookahead: None,
        prompt_checkpoint: None,
    };
    if boot.head_sidecar.is_some() {
        boot.then(open_head);
    } else {
        boot.then(open);
    }
}

/// Opens a transport-compatible read handle before starting the base artifact load.
fn open_head(boot: Boot) {
    let Some(head) = &boot.head_sidecar else {
        return boot.fail(EngineError::Runtime("the INT8 output head preflight is missing".into()));
    };
    let path = head.path().to_owned();
    let core = Arc::clone(&boot.core);
    let then = Box::new(move |opened: io::Result<OwnedFile>| -> FrameBox {
        transition(
            Kind::Startup,
            0,
            (boot, Some(opened)),
            |(_, opened)| opened.take(),
            move |(boot, _), opened| match opened.flatten() {
                Some(Ok(file)) => measure_head(boot, file),
                Some(Err(error)) => boot.fail(EngineError::io("opening the INT8 output head", error)),
                None => boot.fail(EngineError::Runtime(
                    "opening the INT8 output head did not finish".into(),
                )),
            },
        )
        .into_box()
    });
    // A refused submission returns and drops the continuation, whose Boot reports startup failure.
    drop(core.io.open_path(&path, OpenSpec::default(), then));
}

/// Checks the extent of the actual handle the fixed loader will own.
fn measure_head(boot: Boot, file: OwnedFile) {
    let core = Arc::clone(&boot.core);
    let raw = raw_file(&file);
    let then = Box::new(move |length: io::Result<u64>| -> FrameBox {
        transition(
            Kind::Startup,
            0,
            (boot, file, Some(length)),
            |(_, _, length)| {
                length.take().map(|result| {
                    let length = result.map_err(|error| EngineError::io("measuring the INT8 output head", error))?;
                    head_sidecar::verify_extent(length)
                })
            },
            move |(mut boot, file, _), checked| match checked.flatten() {
                Some(Ok(())) => {
                    boot.head_file = Some(file);
                    boot.then(open);
                }
                Some(Err(error)) => boot.fail(error),
                None => boot.fail(EngineError::Runtime(
                    "measuring the INT8 output head did not finish".into(),
                )),
            },
        )
        .into_box()
    });
    // The continuation owns both the handle and startup, including when the submission is refused.
    drop(core.io.file_len(raw, then));
}

/// Reads each of `ranges` of `file` in turn, then calls `then` with the bytes of all of them.
fn read_all(
    core: &Arc<Core>,
    file: Arc<OwnedFile>,
    path: PathBuf,
    mut ranges: Vec<(Range<u64>, &'static str)>,
    mut read: Vec<Vec<u8>>,
    then: Reads,
) {
    if ranges.is_empty() {
        return then(Ok(read));
    }
    let (range, what) = ranges.remove(0);
    let next = Arc::clone(core);
    let (handle, named) = (Arc::clone(&file), path.clone());
    read_region(core, &file, &path, range, what, move |bytes| match bytes {
        Ok(bytes) => {
            read.push(bytes);
            read_all(&next, handle, named, ranges, read, then);
        }
        Err(error) => then(Err(error)),
    });
}

/// What the steps after the index need of the artifact file.
struct Opened {
    file: Arc<OwnedFile>,
    length: u64,
    artifact: Arc<FlashArtifact>,
}

/// Step 1: opens the artifact.
fn open(boot: Boot) {
    let core = Arc::clone(&boot.core);
    let path = core.settings.model.artifact.clone();
    let named = path.clone();
    let then = Box::new(move |opened| {
        continue_open(
            boot,
            path,
            opened,
            |boot| &boot.core.guards,
            |boot, path, result| match result {
                Ok((file, length, ranges)) => index(boot, path, file, length, ranges),
                Err(error) => boot.fail(error),
            },
        )
        .into_box()
    });
    let _ = core.io.open_path(&named, OpenSpec::default(), then);
}

type Probed = (Arc<OwnedFile>, u64, Vec<(Range<u64>, &'static str)>);

fn continue_open<T: Send + 'static>(
    state: T,
    path: PathBuf,
    opened: io::Result<OwnedFile>,
    guards: impl Fn(&T) -> &[ArtifactGuard] + Send + 'static,
    next: impl FnOnce(T, PathBuf, Result<Probed, EngineError>) + Send + 'static,
) -> Task {
    transition(
        Kind::Startup,
        0,
        (state, path, Some(opened)),
        move |(state, path, opened)| {
            opened.take().map(|opened| {
                let (file, length) = startup::size_opened(guards(state), path, opened)?;
                let probe = ReadPlan::probe_flash(length).map_err(|error| EngineError::artifact(path, error))?;
                let ranges = probe
                    .reads()
                    .iter()
                    .zip(["header", "footer"])
                    .map(|(planned, what)| (planned.range.clone(), what))
                    .collect();
                Ok((file, length, ranges))
            })
        },
        move |(state, path, _), opened| {
            let result = opened.flatten().unwrap_or_else(|| {
                Err(EngineError::Runtime(format!(
                    "opening {} did not finish",
                    path.display()
                )))
            });
            next(state, path, result);
        },
    )
}

/// Starts the index reads for the admitted Flash artifact.
fn index(boot: Boot, path: PathBuf, file: Arc<OwnedFile>, length: u64, ranges: Vec<(Range<u64>, &'static str)>) {
    let core = Arc::clone(&boot.core);
    let (named, handle) = (path.clone(), Arc::clone(&file));
    let heads: Reads = Box::new(move |read| match read {
        Ok(read) => locate(boot, named, handle, length, read),
        Err(error) => boot.fail(error),
    });
    read_all(&core, file, path, ranges, Vec::new(), heads);
}

/// The header and the footer are in `read`: checks the family, then reads what they locate.
fn locate(boot: Boot, path: PathBuf, file: Arc<OwnedFile>, length: u64, read: Vec<Vec<u8>>) {
    boot.stage(
        (path, file, read),
        move |boot, (path, _, read)| {
            let [header_bytes, footer_bytes] = read.as_slice() else {
                return Err(EngineError::Runtime(
                    "the header and footer reads came back short".to_string(),
                ));
            };
            let head: [u8; DETECT_BYTES] = header_bytes
                .get(..DETECT_BYTES)
                .and_then(|head| head.try_into().ok())
                .ok_or_else(|| EngineError::Runtime("the header read returned too few bytes".to_string()))?;
            let family = family_of(&head)?;
            if family == ModelFamily::DenseV2 {
                return Err(EngineError::Runtime(
                    "the artifact is a dense model, not a Flash-Next one".to_string(),
                ));
            }
            if boot.core.settings.flash_prefix_single_tenant && family != ModelFamily::Qwen4MoeV3 {
                return Err(EngineError::Runtime(
                    "prefix-cache.flash=single-tenant requires a Qwen4 MoE artifact".into(),
                ));
            }
            if boot.head_sidecar.is_some() && family != ModelFamily::Qwen4MoeV3 {
                return Err(EngineError::Runtime(
                    "the INT8 output head requires the supported Qwen4 artifact".into(),
                ));
            }
            if boot.core.settings.qwen4_compact_expert_bank.is_some() && family != ModelFamily::Qwen4MoeV3 {
                return Err(EngineError::Runtime(
                    "the compact expert companion requires the supported Qwen4 artifact".into(),
                ));
            }
            let header_bytes: [u8; FLASH_HEADER_BYTES] = header_bytes
                .as_slice()
                .try_into()
                .map_err(|_| EngineError::Runtime("the header read returned the wrong number of bytes".to_string()))?;
            let footer_bytes: [u8; FOOTER_BYTES] = footer_bytes
                .as_slice()
                .try_into()
                .map_err(|_| EngineError::Runtime("the footer read returned the wrong number of bytes".to_string()))?;
            let failed = |error| EngineError::artifact(path, error);
            let header = FlashHeader::parse(&header_bytes).map_err(failed)?;
            let footer = TokenizerFooter::parse(&footer_bytes).map_err(failed)?;
            let plan = ReadPlan::for_flash(&header, length, footer.as_ref()).map_err(failed)?;
            content_end(length, footer.as_ref()).map_err(failed)?;
            let ranges: Vec<(Range<u64>, &'static str)> = plan
                .reads()
                .iter()
                .zip(["metadata", "tables", "tokenizer"])
                .map(|(planned, what)| (planned.range.clone(), what))
                .collect();
            Ok((header, footer, ranges))
        },
        move |boot, (path, file, _), (header, footer, ranges)| {
            let core = Arc::clone(&boot.core);
            let named = path.clone();
            let handle = Arc::clone(&file);
            let regions: Reads = Box::new(move |read| match read {
                Ok(read) => boot.stage(
                    Some(read),
                    move |_, read| {
                        let read = read.take().ok_or_else(|| {
                            EngineError::Runtime("the Flash artifact regions are missing".to_string())
                        })?;
                        parse(&named, header, footer, read)
                    },
                    move |boot, _, artifact| {
                        let opened = Opened {
                            file: handle,
                            length,
                            artifact: Arc::new(artifact),
                        };
                        if let Some(path) = boot.core.settings.qwen4_compact_expert_bank.clone() {
                            let core = Arc::clone(&boot.core);
                            compact_boot::open(
                                &core,
                                path,
                                Arc::clone(&opened.artifact),
                                Box::new(move |result| {
                                    let mut boot = boot;
                                    match result {
                                        Ok(compact) => {
                                            boot.compact = Some(compact);
                                            lanes(boot, opened);
                                        }
                                        Err(error) => boot.fail(error),
                                    }
                                }),
                            );
                        } else {
                            lanes(boot, opened);
                        }
                    },
                ),
                Err(error) => boot.fail(error),
            });
            read_all(&core, file, path, ranges, Vec::new(), regions);
        },
    );
}

/// Step 2: the artifact from the regions read: metadata, tables and (when the file has one) the tokenizer.
fn parse(
    path: &Path,
    header: FlashHeader,
    footer: Option<TokenizerFooter>,
    mut read: Vec<Vec<u8>>,
) -> Result<FlashArtifact, EngineError> {
    let failed = |error| EngineError::artifact(path, error);
    let body = (read.len() == 3).then(|| read.pop()).flatten();
    let [metadata, tables] = read.as_slice() else {
        return Err(EngineError::Runtime(
            "the metadata and table reads came back short".to_string(),
        ));
    };
    let tokenizer = match (footer, body) {
        (Some(footer), Some(body)) => Some(TokenizerSection::parse(body, &footer).map_err(failed)?),
        _ => None,
    };
    FlashArtifact::parse(header, metadata, tables, tokenizer).map_err(failed)
}

/// Where a host budget came from, as an operator reads it.
fn source_name(source: BudgetSource) -> &'static str {
    match source {
        BudgetSource::Explicit => "memory.host-limit",
        BudgetSource::Automatic => "the memory the machine can spare, less memory.host-margin",
        BudgetSource::Unknown => "not reported by the machine",
    }
}

/// The refusal of a plan the upload cannot serve, naming what asks for it and the budget it was made against.
fn refuse_unserved(plan: &FlashPlan, host: &HostBudget) -> Result<(), EngineError> {
    if plan.expert_store == ExpertStoreMode::RamResident {
        return Err(EngineError::Runtime(format!(
            "the host budget of {} bytes ({}) holds all {} bytes of expert records in memory, which this start does \
             not preload: lower memory.host-limit or raise memory.host-margin, so that less host memory counts as \
             available and the plan caches the records",
            host.resident_bytes,
            source_name(host.source),
            plan.host.expert_ram,
        )));
    }
    if plan.ngram == NgramMode::PinnedArena {
        return Err(EngineError::Runtime(
            "the plan pins the n-gram tables in host memory, which this start does not load: they are read from the \
             artifact file"
                .to_string(),
        ));
    }
    Ok(())
}

/// What the plan and the allocations are made from.
struct Planned {
    opened: Opened,
    dimensions: FlashModelConfig,
    plan: FlashPlan,
    layout: FixedLayout,
    experts: Arc<ExpertLayout>,
    piece: DiskReadPiece,
    static_plan: Option<StaticBankPlan>,
}

/// Step 3a, in a task of the engine's pool: refuses what the start cannot serve, opens the lanes (their rings take device
/// memory), then reads the device's free memory, which is the figure the plan is made from.
fn lanes(boot: Boot, opened: Opened) {
    boot.stage(
        opened,
        |boot, _| {
            let core = &boot.core;
            core.open_lanes(1, core.settings.memory.weight_streaming.gpu_streams as usize)?;
            Ok(startup::device_inputs(core)?.device_free)
        },
        plan,
    );
}

/// Sizes the checkpoint only against the final plan. Explicit sharing cannot displace admitted weights or live context.
fn checkpoint_geometry(
    core: &Core,
    config: &FlashConfig,
    plan: &FlashPlan,
    budget: HostBudget,
    extra: LocationBytes,
) -> Result<(Option<Geometry>, LocationBytes), EngineError> {
    if !core.settings.flash_prefix_single_tenant {
        return Ok((None, extra));
    }
    let (geometry, charge) = checkpoint_at(
        config,
        plan.max_context_tokens,
        plan.kv_format,
        plan.prefill_chunk_tokens,
    )?;
    let rows = geometry.rows;
    let cap = core.settings.prefix_cache.size.bytes();
    let available = LocationBytes {
        device: plan.device.slack,
        host: budget.resident_bytes.saturating_sub(plan.host.resident()),
    };
    let total = checkpoint_placement(rows, cap, available, extra, charge)?;
    log::info!(
        "Flash prefix checkpoint: {rows} rows; {} device and {} host bytes",
        charge.device,
        charge.host
    );
    Ok((Some(geometry), total))
}

fn checkpoint_at(
    config: &FlashConfig,
    context: usize,
    kv_format: KvFormat,
    rows: u64,
) -> Result<(Geometry, LocationBytes), EngineError> {
    let rows =
        u32::try_from(rows).map_err(|_| EngineError::Runtime("Flash checkpoint width exceeds 32 bits".into()))?;
    let limit = context.min(config.text.max_position_embeddings as usize);
    let max_tokens =
        u32::try_from(limit).map_err(|_| EngineError::Runtime("Flash checkpoint context exceeds 32 bits".into()))?;
    let spec = sequence_spec(config, max_tokens).map_err(flash_failed)?;
    let kv_width = u64::from(config.attention.num_kv_heads) * u64::from(config.attention.head_dim);
    let context_words = ngram_ids(config).map_err(flash_failed)?.context_length();
    let geometry = Geometry::new(&spec, rows, kv_width, kv_format, context_words)
        .map_err(|error| EngineError::Runtime(format!("prefix-cache.flash at {rows} rows of {max_tokens}: {error}")))?;
    let charge = geometry.charges().map_err(|error| EngineError::Runtime(error.into()))?;
    Ok((geometry, charge))
}

/// The checkpoint and all startup extras share the space left by the admitted model.
fn checkpoint_placement(
    rows: u32,
    cap: u64,
    available: LocationBytes,
    extra: LocationBytes,
    charge: LocationBytes,
) -> Result<LocationBytes, EngineError> {
    if charge.device > cap {
        return Err(EngineError::Runtime(format!(
            "prefix-cache.flash at {rows} rows needs {} device bytes; prefix-cache.size is {cap}",
            charge.device,
        )));
    }
    let device_room = available.device.saturating_sub(extra.device);
    let host_room = available.host.saturating_sub(extra.host);
    if extra.device > available.device
        || extra.host > available.host
        || charge.device > device_room
        || charge.host > host_room
    {
        return Err(EngineError::Runtime(format!(
            "prefix-cache.flash at {rows} rows needs {} device and {} host bytes; the plan leaves {device_room} device and {host_room} host bytes",
            charge.device, charge.host,
        )));
    }
    Ok(LocationBytes {
        device: extra.device + charge.device,
        host: extra.host + charge.host,
    })
}

/// A single upload ring serves both the optional companion and fixed weights. Its pooled loans
/// can stay allocated while the inference workspace and the ordinary expert tier are live.
#[derive(Clone, Copy)]
struct UploadLimits {
    parallelism: u32,
    pool: u64,
    lanes: usize,
}

impl UploadLimits {
    fn ring(
        self,
        budget: HostBudget,
        plan: &FlashPlan,
        directory: u64,
        workspace: (u64, u64),
    ) -> Result<Ring, EngineError> {
        let pinned = plan.host.pinned() + directory + workspace.0;
        let total = plan.host.pinned() + directory + workspace.1;
        let room = budget
            .pinnable_bytes
            .saturating_sub(pinned)
            .min(budget.resident_bytes.saturating_sub(total));
        let ring = Ring::sized(self.parallelism, self.pool, room, self.lanes);
        if ring.pinned_bytes() > room || ring.pinned_bytes() > self.pool {
            return Err(EngineError::Runtime(format!(
                "Flash placement needs {pinned} pinned and {total} total host bytes plus a {} byte upload ring; memory.host-weights-limit allows {} pinned, memory.host-limit allows {} total, memory.pinned-buffer-pool allows {}",
                ring.pinned_bytes(),
                budget.pinnable_bytes,
                budget.resident_bytes,
                self.pool,
            )));
        }
        Ok(ring)
    }
}

fn resident_budget(settings: &Settings, transport: HostBudget) -> HostBudget {
    if settings.memory.host_limit.value().is_some_and(|size| size.bytes() == 0) {
        HostBudget {
            resident_bytes: 0,
            ..transport
        }
    } else {
        transport
    }
}

fn remaining(host: HostBudget, pinned: u64, total: u64) -> HostBudget {
    HostBudget {
        pinnable_bytes: host.pinnable_bytes.saturating_sub(pinned),
        resident_bytes: host.resident_bytes.saturating_sub(total),
        ..host
    }
}

fn demand_cache(plan: &mut FlashPlan, experts: &ExpertLayout, available: u64) {
    let (slots, bytes) = RamTier::demand_capacity(experts, plan.expert_cache.total_experts, available);
    if slots > plan.expert_cache.slot_count {
        plan.expert_store = ExpertStoreMode::RamCached;
        plan.host.expert_ram_slots = slots;
        plan.host.expert_ram = bytes;
    } else {
        plan.expert_store = ExpertStoreMode::FileBacked;
        plan.host.expert_ram_slots = 0;
        plan.host.expert_ram = 0;
    }
}

fn use_companion(supplied: bool, native: Option<&FlashPlan>) -> bool {
    supplied && native.is_none_or(|plan| plan.expert_cache.slot_count as u64 != plan.expert_cache.total_experts)
}

struct UploadPlacement {
    plan: FlashPlan,
    ring: Ring,
    base_pinned: u64,
    base_host: u64,
}

/// Retry only a calibrated placement whose embedding alone qualified for mapping. The second
/// plan must pay for the device embedding out of the same device budget. Its transport is still
/// checked against the original host limits.
fn place_upload(
    inputs: FlashPlanInputs,
    tensors: &[FlashTensor],
    calibrated: bool,
    mut attempt: impl FnMut(FlashPlanInputs) -> Result<UploadPlacement, EngineError>,
) -> Result<UploadPlacement, EngineError> {
    let first = attempt(inputs);
    if first.is_ok() || !calibrated {
        return first;
    }
    let Some(embedding) = tensors
        .iter()
        .find(|tensor| tensor.group == ComponentGroup::TokenEmbedding)
    else {
        return first;
    };
    if embedding.bytes == 0 || embedding.bytes > inputs.host.pinnable_bytes {
        return first;
    }
    let mut device = inputs;
    device.host.pinnable_bytes = embedding.bytes - 1;
    attempt(device).or(first)
}

fn native_upload(
    config: &FlashConfig,
    budget: HostBudget,
    limits: UploadLimits,
    mut plan: FlashPlan,
) -> Result<UploadPlacement, EngineError> {
    refuse_unserved(&plan, &budget)?;
    let workspace = if config.qwen4_moe.is_some() {
        host_workspace(config, plan.prefill_chunk_tokens, plan.max_context_tokens).ok_or_else(|| {
            EngineError::Runtime(format!(
                "invalid Flash host workspace at {} rows",
                plan.prefill_chunk_tokens
            ))
        })?
    } else {
        (0, 0)
    };
    let ring = limits.ring(budget, &plan, 0, workspace)?;
    // Reserve the ordinary tier only after the checkpoint and inference workspace are sized.
    plan.host.expert_ram_slots = 0;
    plan.host.expert_ram = 0;
    plan.expert_store = ExpertStoreMode::FileBacked;
    Ok(UploadPlacement {
        plan,
        ring,
        base_pinned: workspace.0,
        base_host: workspace.1,
    })
}

/// Step 3b: plans the placement against the device (`device_free`, as the lanes left it) and the host, checks everything
/// the later steps rely on, and admits the plan. Allocates nothing on the device.
fn plan(boot: Boot, opened: Opened, device_free: u64) {
    boot.stage(
        opened,
        move |boot, opened| {
            let core = &boot.core;
            let dimensions = FlashModelConfig::from_flash(opened.artifact.config())?;
            let tables = opened.artifact.tables();
            if let Some(sidecar) = &boot.head_sidecar {
                sidecar.check_source(tables.tensors())?;
                if core.library.exact_numerics() {
                    return Err(EngineError::Runtime(
                        "the INT8 output head requires ordinary numerical mode".into(),
                    ));
                }
            }
            let stated_chunk = core.settings.batching.prefill_chunk_tokens.into_value().map(u64::from);
            let base_chunk = stated_chunk.map(|rows| rows.min(LARGEST_PREFILL_CHUNK_TOKENS));
            let memory = &core.settings.memory;
            let experts = Arc::new(ExpertLayout::new(tables.banks(), opened.length).map_err(expert_failed)?);
            let transport = HostBudget::probe_flash(
                memory.host_limit.value().map(|size| size.bytes()),
                memory.host_weights_limit.value().map(|size| size.bytes()),
                memory.host_margin,
            )?;
            let transport_only = memory.host_limit.value().is_some_and(|size| size.bytes() == 0);
            let budget = resident_budget(&core.settings, transport);
            let limits = UploadLimits {
                parallelism: core.settings.host.task_parallelism,
                pool: core.pool_bytes,
                lanes: core.transfer_lanes(),
            };
            let inputs = FlashPlanInputs {
                kv_format: boot.kv_format,
                device_free,
                host: budget,
                max_context_tokens: core.settings.context.max_tokens as usize,
                mode: FlashMode::TEXT,
            };
            let int8 = boot.head_sidecar.is_some();
            let native = place_upload(inputs, tables.tensors(), dimensions.calibrated_experts, |inputs| {
                let plan = plan_flash_with_head(
                    &dimensions,
                    tables.tensors(),
                    tables.banks(),
                    &core.settings.memory,
                    inputs,
                    base_chunk,
                    int8,
                )?;
                native_upload(opened.artifact.config(), transport, limits, plan)
            });
            let use_compact = use_companion(boot.compact.is_some(), native.as_ref().ok().map(|upload| &upload.plan));
            let UploadPlacement {
                mut plan,
                ring,
                base_pinned,
                base_host,
            } = if let Some(bound) = boot.compact.as_ref().filter(|_| use_compact) {
                place_upload(inputs, tables.tensors(), dimensions.calibrated_experts, |inputs| {
                    let auxiliary = DEVICE_AUX_BYTES;
                    let mut plan = plan_flash_with_compact(
                        &dimensions,
                        tables.tensors(),
                        tables.banks(),
                        &core.settings.memory,
                        inputs,
                        LARGEST_PREFILL_CHUNK_TOKENS,
                        int8,
                        bound.body_bytes() + auxiliary,
                    )?;
                    plan.device.expert_cache -= auxiliary;
                    plan.device.slack += auxiliary;
                    let (base_pinned, base_host, ring) = compact_plan(
                        core,
                        opened.artifact.config(),
                        &dimensions,
                        &mut plan,
                        stated_chunk,
                        transport,
                        limits,
                    )?;
                    Ok(UploadPlacement {
                        plan,
                        ring,
                        base_pinned,
                        base_host,
                    })
                })?
            } else {
                boot.compact = None;
                native?
            };
            let layout =
                FixedLayout::with_head(&plan, tables.tensors(), boot.head_sidecar.is_some()).map_err(flash_failed)?;
            if boot.head_sidecar.is_some() && !core.qwen4_kernel_resolved(Qwen4Kernel::HeadInt8) {
                return Err(EngineError::Runtime(
                    "the INT8 output head kernel is unavailable".into(),
                ));
            }
            let streaming = &core.settings.memory.weight_streaming;
            let piece =
                DiskReadPiece::from_setting(core.settings.memory.disk_read_piece).map_err(EngineError::Runtime)?;
            check_ngram(opened.artifact.config(), |name| layout.home(name))?;
            if boot.compact.is_some() {
                let extra = LocationBytes {
                    device: DEVICE_AUX_BYTES,
                    host: base_host + PINNED_DIRECTORY_BYTES + ring.pinned_bytes(),
                };
                let (geometry, charged) = checkpoint_geometry(core, opened.artifact.config(), &plan, budget, extra)?;
                let mut reservation = core.account.admit_flash_with(&plan, charged.device, charged.host)?;
                boot.prompt_checkpoint = Admitted::claim(geometry, &mut reservation)?;
                boot.upload_ring = Some(UploadRing::admit(ring, &mut reservation)?);
                boot.admitted_pinned = plan.host.pinned() + PINNED_DIRECTORY_BYTES + ring.pinned_bytes() + base_pinned;
                let admitted = reservation.admitted();
                log::info!(
                    "compact bank admitted: {} bytes on the device, {} bytes of host memory, {} prefill rows",
                    admitted.device,
                    admitted.host,
                    plan.prefill_chunk_tokens,
                );
                return Ok((dimensions, plan, layout, experts, piece, reservation, None));
            }
            check_cache(&plan, &experts, streaming.read_split, streaming.concurrent_reads)?;
            let ring_bytes = ring.pinned_bytes();
            let route_budget = remaining(budget, ring_bytes + base_pinned, ring_bytes + base_host);
            let routing = StaticBankPlan::choose(
                streaming.qwen4_expert_routing,
                core.static_route_supported(),
                opened.artifact.config(),
                tables.banks(),
                &plan,
                &route_budget,
                streaming.concurrent_reads as usize,
            );
            let mut static_plan = match routing {
                StaticChoice::Host(reason) => {
                    if opened.artifact.config().qwen4_moe.is_some()
                        || streaming.qwen4_expert_routing == Qwen4ExpertRouting::DeviceIfResident
                    {
                        log::info!("Qwen4 expert routing uses host: {reason:?}");
                    }
                    None
                }
                StaticChoice::Device(static_plan) => Some(static_plan),
            };
            let (route_device, route_pinned, route_host) = static_plan.as_ref().map_or((0, 0, 0), |plan| {
                let charge = plan.charge();
                (charge.device, charge.pinned, charge.pinned + charge.host)
            });
            let config = opened.artifact.config();
            let stated_wide = stated_chunk.filter(|rows| *rows > LARGEST_PREFILL_CHUNK_TOKENS);
            let context = plan.max_context_tokens;
            let prefill_host = if (stated_chunk.is_none() || stated_wide.is_some())
                && indexed_prefill_shape(config)
                && indexed_prefill_kernels(|kernel| core.qwen4_kernel_resolved(kernel))
            {
                let host = remaining(budget, ring_bytes, ring_bytes);
                let pinnable = host.pinnable_bytes.saturating_sub(plan.host.pinned() + route_pinned);
                let resident = host.resident_bytes.saturating_sub(plan.host.resident() + route_host);
                let limit = stated_wide.unwrap_or(MAX_INDEXED_PREFILL_CHUNK_TOKENS);
                let checkpoint = CheckpointRoom::for_auto(&core.settings, &plan, budget, stated_chunk);
                grow_native_prefill(
                    &mut plan,
                    config,
                    &dimensions,
                    limit,
                    route_device,
                    checkpoint,
                    |rows| {
                        let (pinned, total) = host_workspace(config, rows, context)?;
                        if stated_wide.is_some_and(|stated| stated != rows) || pinned > pinnable || total > resident {
                            return None;
                        }
                        Some((total, route_host + ring_bytes + total.max(base_host)))
                    },
                )
            } else {
                0
            };
            if let Some(stated) = stated_wide
                && plan.prefill_chunk_tokens != stated
            {
                return Err(EngineError::Runtime(format!(
                    "batching.prefill-chunk-tokens is {stated}; that width needs indexed Qwen4 prefill, a resident \
                     expert bank, and enough context, device memory and host workspace"
                )));
            }
            let workspace_pinned = if prefill_host == 0 {
                base_pinned
            } else {
                host_workspace(config, plan.prefill_chunk_tokens, context)
                    .ok_or_else(|| EngineError::Runtime("invalid widened Flash host workspace".into()))?
                    .0
            };
            let extra = LocationBytes {
                device: route_device,
                host: route_host + ring_bytes + prefill_host.max(base_host),
            };
            let (geometry, mut charged) = checkpoint_geometry(core, config, &plan, budget, extra)?;
            if let Some(bank) = &mut static_plan {
                let runtime = plan
                    .device
                    .runtime_reserve
                    .saturating_sub(core.settings.memory.gpu_reserve.bytes());
                let layers = replay_after_checkpoint(
                    config,
                    runtime,
                    budget.resident_bytes.saturating_sub(plan.host.resident()),
                    charged.host,
                    core.library.exact_numerics(),
                    core.settings.kernels.graphs.captures_per_view,
                );
                charged.host += bank.admit_replay(layers);
            }
            if !transport_only {
                let available = budget.resident_bytes.saturating_sub(plan.host.pinned() + charged.host);
                demand_cache(&mut plan, &experts, available);
            }
            let headroom = ple_lookahead_headroom(
                core,
                config,
                &plan,
                static_plan.is_some(),
                remaining(budget, ring_bytes, 0),
                route_pinned,
                charged.host,
            );
            let (mut reservation, lookahead) = super::ple::prepared::Allowance::admit_optional(
                &core.account,
                &plan,
                charged.device,
                charged.host,
                headroom,
            )?;
            boot.prompt_checkpoint = Admitted::claim(geometry, &mut reservation)?;
            boot.upload_ring = Some(UploadRing::admit(ring, &mut reservation)?);
            let prepared = if lookahead.is_some() {
                super::ple::prepared::extra_host_charge()
                    .ok_or_else(|| EngineError::Runtime("invalid prepared gather charge".into()))?
                    .0 as u64
            } else {
                0
            };
            boot.admitted_pinned = plan.host.pinned() + ring_bytes + route_pinned + workspace_pinned + prepared;
            boot.ple_lookahead = lookahead;
            let admitted = reservation.admitted();
            log::info!(
                "memory admitted: {} bytes on the device, {} bytes of host memory, {:?} KV cache, {} prefill rows",
                admitted.device,
                admitted.host,
                plan.kv_format,
                plan.prefill_chunk_tokens
            );
            Ok((dimensions, plan, layout, experts, piece, reservation, static_plan))
        },
        |mut boot, opened, (dimensions, plan, layout, experts, piece, reservation, static_plan)| {
            boot.reservation = Some(reservation);
            let planned = Planned {
                opened,
                dimensions,
                plan,
                layout,
                experts,
                piece,
                static_plan,
            };
            if boot.compact.is_some() {
                publish_compact(boot, planned);
            } else {
                allocate(boot, planned);
            }
        },
    );
}

/// The configured checkpoint capacity and the host room shared by the checkpoint and startup extras.
struct CheckpointRoom {
    cap: u64,
    host: u64,
}

impl CheckpointRoom {
    fn for_auto(settings: &Settings, plan: &FlashPlan, budget: HostBudget, stated: Option<u64>) -> Option<Self> {
        (stated.is_none() && settings.flash_prefix_single_tenant).then(|| Self {
            cap: settings.prefix_cache.size.bytes(),
            host: budget.resident_bytes.saturating_sub(plan.host.resident()),
        })
    }

    fn fit(
        &self,
        config: &FlashConfig,
        context: usize,
        kv_format: KvFormat,
        rows: u64,
        device: u64,
        extra: LocationBytes,
    ) -> Option<()> {
        let (geometry, charge) = checkpoint_at(config, context, kv_format, rows).ok()?;
        checkpoint_placement(
            geometry.rows,
            self.cap,
            LocationBytes {
                device,
                host: self.host,
            },
            extra,
            charge,
        )
        .ok()?;
        Some(())
    }
}

fn replay_after_checkpoint(
    config: &FlashConfig,
    runtime: u64,
    resident_room: u64,
    charged_host: u64,
    exact: bool,
    captures_per_view: u32,
) -> Layers {
    Layers::admit(
        &config.text.layer_types,
        runtime,
        resident_room.saturating_sub(charged_host),
        exact,
        captures_per_view,
    )
}

fn grow_native_prefill(
    plan: &mut FlashPlan,
    config: &FlashConfig,
    dimensions: &FlashModelConfig,
    limit: u64,
    route_device: u64,
    checkpoint: Option<CheckpointRoom>,
    host_charge: impl Fn(u64) -> Option<(u64, u64)>,
) -> u64 {
    let context = plan.max_context_tokens;
    let kv_format = plan.kv_format;
    plan.grow_prefill_with(dimensions, limit, route_device, |rows, device| {
        let (workspace, host) = host_charge(rows)?;
        if let Some(room) = &checkpoint {
            room.fit(
                config,
                context,
                kv_format,
                rows,
                device,
                LocationBytes {
                    device: route_device,
                    host,
                },
            )?;
        }
        Some(workspace)
    })
    .unwrap_or(0)
}

fn grow_compact_prefill(
    plan: &mut FlashPlan,
    config: &FlashConfig,
    dimensions: &FlashModelConfig,
    limit: u64,
    checkpoint: Option<CheckpointRoom>,
    host_charge: impl Fn(u64) -> Option<u64>,
) {
    let context = plan.max_context_tokens;
    let kv_format = plan.kv_format;
    plan.grow_resident_prefill_with(dimensions, limit, DEVICE_AUX_BYTES, |rows, device| {
        let host = host_charge(rows)?;
        if let Some(room) = &checkpoint {
            room.fit(
                config,
                context,
                kv_format,
                rows,
                device,
                LocationBytes {
                    device: DEVICE_AUX_BYTES,
                    host,
                },
            )?;
        }
        Some(())
    });
}

fn compact_plan(
    core: &Core,
    config: &FlashConfig,
    dimensions: &FlashModelConfig,
    plan: &mut FlashPlan,
    stated: Option<u64>,
    budget: HostBudget,
    limits: UploadLimits,
) -> Result<(u64, u64, Ring), EngineError> {
    let refuse = |reason: &str| EngineError::Runtime(format!("the compact expert companion {reason}"));
    let max = u64::from(MAX_PREFILL_ROWS);
    if stated.is_some_and(|width| !(LARGEST_PREFILL_CHUNK_TOKENS..=max).contains(&width))
        || plan.kv_format != KvFormat::Fp8
        || core.library.exact_numerics()
        || !indexed_prefill_shape(config)
        || !indexed_prefill_kernels(|kernel| core.qwen4_kernel_resolved(kernel))
        || !Qwen4Kernel::ALL[Qwen4Kernel::CompactPrefillBind.index() as usize..]
            .iter()
            .all(|kernel| core.qwen4_kernel_resolved(*kernel))
    {
        return Err(refuse(
            "requires FP8 KV, ordinary numerics and the supported compact CUDA kernels and width",
        ));
    }
    let pinned_directory = PINNED_DIRECTORY_BYTES;
    let base = host_workspace(config, LARGEST_PREFILL_CHUNK_TOKENS, plan.max_context_tokens)
        .ok_or_else(|| refuse("has an invalid host workspace extent"))?;
    let ring = limits.ring(budget, plan, pinned_directory, base)?;
    let ring_bytes = ring.pinned_bytes();
    let fixed = plan.host.pinned() + pinned_directory + ring_bytes;
    let pinned = budget.pinnable_bytes - fixed;
    let resident = budget.resident_bytes - fixed;
    let context = plan.max_context_tokens;
    let host_charge = |rows| {
        let (pin, total) = host_workspace(config, rows, context)?;
        (pin <= pinned && total <= resident).then_some((pin, total))
    };
    let checkpoint = CheckpointRoom::for_auto(&core.settings, plan, resident_budget(&core.settings, budget), stated);
    grow_compact_prefill(plan, config, dimensions, stated.unwrap_or(max), checkpoint, |rows| {
        host_charge(rows).map(|(_, total)| total + pinned_directory + ring_bytes)
    });
    if stated.is_some_and(|width| width != plan.prefill_chunk_tokens) {
        return Err(refuse("does not admit the stated prefill width"));
    }
    let rows = u32::try_from(plan.prefill_chunk_tokens).map_err(|_| refuse("has an invalid prefill width"))?;
    Buckets::for_graph(
        rows,
        config,
        true,
        Nvfp4Device::new(&core.library).supports_native(),
        core.library.exact_numerics(),
        |kernel| core.qwen4_kernel_resolved(kernel),
    )
    .and_then(Buckets::compact_prompts)
    .map_err(|error| refuse(&format!("cannot serve a {rows}-row prefill: {error}")))?;
    let (pin, host) =
        host_charge(plan.prefill_chunk_tokens).ok_or_else(|| refuse("does not fit the prefill host workspace"))?;
    Ok((pin, host, ring))
}

fn publish_compact(mut boot: Boot, planned: Planned) {
    let (Some(compact), Some(reservation), Some(ring)) =
        (boot.compact.take(), boot.reservation.take(), boot.upload_ring.take())
    else {
        return boot.fail(EngineError::Runtime(
            "the compact startup has no admitted owner".to_owned(),
        ));
    };
    let core = Arc::clone(&boot.core);
    let ready = boot.ready.clone();
    compact_boot::publish(
        core,
        compact,
        reservation,
        ring,
        Arc::new(move || ready.as_ref().is_none_or(|value| value.is_abandoned())),
        Box::new(move |result| match result {
            Ok((bank, reservation, shared_ring)) => {
                boot.upload_ring = Some(shared_ring);
                boot.compact_bank = Some(bank);
                boot.reservation = Some(reservation);
                allocate(boot, planned);
            }
            Err(error) => boot.fail(error),
        }),
    );
}

fn ple_lookahead_headroom(
    core: &Core,
    config: &FlashConfig,
    plan: &FlashPlan,
    static_bank: bool,
    budget: HostBudget,
    route_pinned: u64,
    ordinary_host: u64,
) -> Option<(usize, usize)> {
    if !cfg!(target_os = "linux")
        || plan.prefill_chunk_tokens != MAX_INDEXED_PREFILL_CHUNK_TOKENS
        || plan.kv_format != KvFormat::Fp8
        || plan.ngram != NgramMode::MappedFile
        || config.ngram.heads() != 16
        || ngram_layers(config).next().is_none()
    {
        return None;
    }
    let rows = u32::try_from(plan.prefill_chunk_tokens).ok()?;
    if !supports_lookahead_prefill(
        config,
        rows,
        static_bank,
        Nvfp4Device::new(&core.library).supports_native(),
        core.library.exact_numerics(),
        |kernel| core.qwen4_kernel_resolved(kernel),
    ) {
        return None;
    }
    let geometry = NgramGeometry::of(config).ok()?;
    if geometry.row_width != 128 || geometry.shared_scale.is_none() {
        return None;
    }
    let (ordinary_pinned, _) = host_workspace(config, plan.prefill_chunk_tokens, plan.max_context_tokens)?;
    let extra_pool_users = route_pinned.checked_add(ordinary_pinned)?;
    let room = ple_pinned_headroom(
        budget.pinnable_bytes,
        core.pool_bytes,
        plan.host.pinned(),
        plan.host.mapped,
        extra_pool_users,
    );
    let host_room = budget
        .resident_bytes
        .saturating_sub(plan.host.resident().checked_add(ordinary_host)?);
    Some((usize::try_from(room).ok()?, usize::try_from(host_room).ok()?))
}

fn supports_lookahead_prefill(
    config: &FlashConfig,
    rows: u32,
    static_bank: bool,
    native: bool,
    exact: bool,
    resolved: impl Fn(Qwen4Kernel) -> bool,
) -> bool {
    Buckets::for_graph(rows, config, static_bank, native, exact, resolved)
        .and_then(|buckets| buckets.uses_bank(rows, true, false))
        .unwrap_or(false)
}

fn ple_pinned_headroom(pinnable: u64, pool: u64, pinned: u64, mapped: u64, ordinary: u64) -> u64 {
    // Fixed mapped weights have their own arena. They count against the process but do not occupy the buffer pool.
    let process = pinnable.saturating_sub(pinned.saturating_add(ordinary));
    let pooled = pool.saturating_sub(pinned.saturating_sub(mapped).saturating_add(ordinary));
    process.min(pooled)
}

/// The pool retains every smaller class after a short prompt, a tail or a KV growth step.
/// Charge each loan independently even when different uses can reuse the same class.
fn class_inventory(bytes: usize) -> Option<usize> {
    let largest = PinnedPool::class_bytes(bytes)?;
    largest.checked_add(largest - PinnedPool::class_bytes(1)?)
}

/// One Flash sequence holds the selection and row readbacks throughout service. Each
/// reservation can stage one table per attention layer. Routing uses only the graph
/// buckets, whereas the input and gather see the actual row count.
fn host_workspace(config: &FlashConfig, rows: u64, context: usize) -> Option<(u64, u64)> {
    let (active, total) = prefill_host_workspace(config, rows)?;
    let moe = &config.moe;
    let buckets = Buckets::new(rows.try_into().ok()?, moe.num_experts, moe.experts_per_token).ok()?;
    let mut route = [0u8; usize::BITS as usize];
    for bucket in buckets.sizes() {
        let layout = DescriptorLayout::new(moe.num_experts, moe.experts_per_token, bucket).ok()?;
        let mut counts = [0u8; usize::BITS as usize];
        for bytes in layout.staging_bytes() {
            let class = PinnedPool::class_bytes(bytes)?.ilog2() as usize;
            counts[class] += 1;
            route[class] = route[class].max(counts[class]);
        }
    }
    let mut pinned = class_inventory(input_record_bytes(rows) as usize)?;
    for (class, count) in route.into_iter().enumerate() {
        pinned = pinned.checked_add((1usize << class).checked_mul(count as usize)?)?;
    }
    if ngram_layers(config).next().is_some() {
        let records = (rows as usize).checked_mul(config.ngram.heads() as usize)?;
        let width = NgramGeometry::of(config).ok()?.row_width as usize;
        let (parts, longest) = super::ple::gather_bounds(records);
        pinned = pinned.checked_add(parts.checked_mul(class_inventory(longest.checked_mul(width)?)?)?)?;
    }
    let layers = config
        .text
        .layer_types
        .iter()
        .filter(|&&kind| kind == FlashLayerType::SparseAttention)
        .count();
    let slots = context.div_ceil(PAGE_TOKENS as usize).checked_next_power_of_two()?;
    let tables = layers.checked_mul(class_inventory(slots.checked_mul(16)?)?)?;
    let readbacks = (config.text.vocab_size as usize)
        .checked_mul(2)?
        .checked_add(KEY_BYTES)?;
    let pinned = pinned.checked_add(tables)?.checked_add(readbacks)? as u64;
    Some((pinned, pinned.checked_add(total - active)?))
}

/// Pinned and total host workspace used by the widened prefill quantum. The input staging, expert route staging,
/// and n-gram gather loans can be live together.
fn prefill_host_workspace(config: &FlashConfig, rows: u64) -> Option<(u64, u64)> {
    let dims = DescriptorLayout::new(config.moe.num_experts, config.moe.experts_per_token, rows as u32).ok()?;
    let input = input_record_bytes(rows) as usize;
    let pinned = dims
        .staging_bytes()
        .into_iter()
        .chain([input])
        .try_fold(0usize, |total, bytes| {
            total.checked_add(PinnedPool::class_bytes(bytes)?)
        })?;
    let (gather_pinned, gather_host) = if ngram_layers(config).next().is_some() {
        let heads = config.ngram.heads() as usize;
        let row_bytes = NgramGeometry::of(config).ok()?.row_width as usize;
        NgramRows::fp8_gather_bytes((rows as usize).checked_mul(heads)?, row_bytes)?
    } else {
        (0, 0)
    };
    let pinned = pinned.checked_add(gather_pinned)?;
    let total = pinned
        .checked_add(gather_host)?
        .checked_add(dims.routing_bytes())?
        .checked_add(input)?
        .checked_add(rows as usize * size_of::<u32>())?;
    Some((pinned as u64, total as u64))
}

/// Refuses an expert cache the plan sized for records the layout does not have, and a read setting of zero: the store
/// takes its slots' sizes from the layout, so a plan that differs would load records into slots too small for them.
fn check_cache(
    plan: &FlashPlan,
    experts: &ExpertLayout,
    read_split: u32,
    concurrent_reads: u32,
) -> Result<(), EngineError> {
    let (device, staging) = (plan.expert_cache.slot_bytes, plan.expert_staging.slot_bytes);
    if device != experts.max_record_bytes() {
        return Err(EngineError::Runtime(format!(
            "the plan's expert cache slots hold {device} bytes and the largest expert record is {} bytes",
            experts.max_record_bytes()
        )));
    }
    if staging != experts.slot_bytes() as u64 {
        return Err(EngineError::Runtime(format!(
            "the plan's expert staging slots hold {staging} bytes and a staged record needs {} bytes",
            experts.slot_bytes()
        )));
    }
    if read_split == 0 {
        return Err(EngineError::Runtime(
            "memory.weight-streaming.read-split is 0: a record is read in at least 1 part".to_string(),
        ));
    }
    if concurrent_reads == 0 {
        return Err(EngineError::Runtime(
            "memory.weight-streaming.concurrent-reads is 0: the cache needs at least 1 read in flight".to_string(),
        ));
    }
    Ok(())
}

/// The n-gram tables' sizes, from the artifact's configuration.
#[derive(Clone, Copy, Debug)]
struct NgramGeometry {
    shard_rows: u64,
    total_rows: u64,
    row_width: u32,
    parts: u32,
    shared_scale: Option<f32>,
}

impl NgramGeometry {
    /// The sizes `config` gives. Refuses a row width that does not fit 32 bits and a table of more rows than 64 bits.
    fn of(config: &FlashConfig) -> Result<NgramGeometry, EngineError> {
        let (heads, parts) = (config.ngram.heads(), config.ngram.split_parts);
        let shard_rows = config.ngram.shard_rows.unsigned_abs();
        let row_width = u32::try_from(u64::from(config.text.hidden_size) / heads.max(1))
            .map_err(|_| EngineError::Runtime("the n-gram row width does not fit 32 bits".to_string()))?;
        let total_rows = shard_rows.checked_mul(u64::from(parts)).ok_or_else(|| {
            EngineError::Runtime(format!("{parts} n-gram shards of {shard_rows} rows overflow 64 bits"))
        })?;
        Ok(NgramGeometry {
            shard_rows,
            total_rows,
            row_width,
            parts,
            shared_scale: config
                .qwen4_moe
                .as_ref()
                .map(|storage| f32::from_bits(storage.ple_scale_bits)),
        })
    }

    /// The bytes shard `shard` takes and where its scale is in it.
    fn extent(&self, shard: u32) -> Result<(u64, Option<u64>), EngineError> {
        let shard = u64::from(shard);
        if self.shared_scale.is_some() {
            return NgramRows::fp8_shard_bytes(shard, self.shard_rows, self.total_rows, self.row_width)
                .map(|bytes| (bytes, None))
                .map_err(flash_failed);
        }
        NgramRows::shard_extent(shard, self.shard_rows, self.total_rows, self.row_width)
            .map(|(bytes, trailer)| (bytes, Some(trailer)))
            .map_err(flash_failed)
    }
}

/// The layers that have an n-gram table, in order.
fn ngram_layers(config: &FlashConfig) -> impl Iterator<Item = u32> + '_ {
    (0..config.text.num_layers).filter(|layer| config.has_ngram(*layer as usize))
}

/// Refuses an artifact whose n-gram shards are not all placed in the file, or are shorter than their rows: the tables
/// are built over them after the upload, and a refusal there would come after the memory was taken.
fn check_ngram(config: &FlashConfig, home: impl Fn(&str) -> Option<Home>) -> Result<(), EngineError> {
    let geometry = NgramGeometry::of(config)?;
    for layer in ngram_layers(config) {
        for shard in 0..geometry.parts {
            let name = ngram_shard(layer, shard);
            let Some(Home::File { bytes, .. }) = home(&name) else {
                return Err(EngineError::Runtime(format!("the artifact has no n-gram shard {name}")));
            };
            let (needed, _) = geometry.extent(shard)?;
            if bytes < needed {
                return Err(EngineError::Runtime(format!(
                    "the n-gram shard {name} holds {bytes} bytes, its rows take {needed}"
                )));
            }
        }
    }
    Ok(())
}

/// Where each shard's scale is in the file, in the order of [`ngram_layers`] and the shards.
fn scale_ranges(
    config: &FlashConfig,
    home: impl Fn(&str) -> Option<Home>,
) -> Result<Vec<(Range<u64>, &'static str)>, EngineError> {
    let geometry = NgramGeometry::of(config)?;
    let mut ranges = Vec::new();
    if geometry.shared_scale.is_some() {
        return Ok(ranges);
    }
    for layer in ngram_layers(config) {
        for shard in 0..geometry.parts {
            let name = ngram_shard(layer, shard);
            let Some(Home::File { offset, .. }) = home(&name) else {
                return Err(EngineError::Runtime(format!("the artifact has no n-gram shard {name}")));
            };
            let Some(trailer) = geometry.extent(shard)?.1 else {
                continue;
            };
            let at = offset
                .checked_add(trailer)
                .ok_or_else(|| EngineError::Runtime(format!("the scale of {name} is past 64 bits")))?;
            ranges.push((at..at + 4, "an n-gram scale"));
        }
    }
    Ok(ranges)
}

/// The name of shard `shard` of layer `layer`'s n-gram table.
fn ngram_shard(layer: u32, shard: u32) -> String {
    format!("{}ple/ngram/{}", layer_prefix(layer), shard_name(shard))
}

fn flash_failed(error: FlashError) -> EngineError {
    EngineError::Runtime(error.to_string())
}

/// What the allocations made, moved from the allocation to the load and on.
struct Memory {
    ring: Ring,
    loans: Vec<PooledPinned>,
    upload_claims: UploadClaims,
    arena: DeviceBuffer,
    host: Option<Arc<HostWeightsArena>>,
    expert_memory: Option<DeviceBuffer>,
    native: Option<Rest>,
}

/// Step 4: allocates, each after its claim: a claim larger than the plan's fails here, naming its consumer.
fn allocate(boot: Boot, planned: Planned) {
    boot.stage(
        planned,
        |boot, planned| {
            let core = Arc::clone(&boot.core);
            let compact = boot.compact_bank.is_some();
            let UploadRing { ring, claim } = boot
                .upload_ring
                .take()
                .ok_or_else(|| EngineError::Runtime("Flash upload ring was not admitted".into()))?;
            let reservation = boot.reservation()?;
            let Planned { plan, layout, .. } = planned;
            let mut upload_claims = UploadClaims {
                arena: reservation.claim(Consumer::Weights, layout.device_bytes())?,
                ring: claim,
                host: None,
            };
            let arena = DeviceBuffer::alloc(&core.library, sized(layout.device_bytes(), "the weight arena")?)?;
            let host = match layout.host_bytes() {
                0 => None,
                bytes => {
                    let claim = reservation.claim(Consumer::HostWeights, bytes)?;
                    upload_claims.host = Some(claim);
                    Some(Arc::new(HostWeightsArena::alloc(
                        &core.library,
                        sized(bytes, "the host arena")?,
                    )?))
                }
            };
            // Every pinned allocation of the startup happens here: the ring of the upload and the experts' staging.
            let loans = loader::acquire_loans(&core, &ring)?;
            let (expert_memory, native) = if compact {
                (None, None)
            } else {
                let staging_plan = plan.expert_staging;
                let staging_claim = reservation.claim(Consumer::ExpertStaging, staging_plan.bytes())?;
                let slot_bytes = sized(staging_plan.slot_bytes, "an expert staging slot")?;
                let pinned = PinnedBuffer::alloc(&core.library, sized(staging_plan.bytes(), "the expert staging")?)?;
                let staging = HostArena::over(staging_plan.slots, slot_bytes, pinned).map_err(expert_failed)?;
                let cache = plan.expert_cache;
                let memory = DeviceBuffer::alloc(&core.library, sized(cache.bytes(), "the expert cache")?)?;
                let count = u32::try_from(cache.slot_count).map_err(|_| {
                    EngineError::Runtime(format!("{} expert cache slots do not fit 32 bits", cache.slot_count))
                })?;
                let pool = core
                    .account
                    .expert_pool(reservation, memory.ptr().get(), cache.slot_bytes, count)?;
                (
                    Some(memory),
                    Some(Rest {
                        staging,
                        staging_claim,
                        pool,
                    }),
                )
            };
            Ok::<_, EngineError>(Memory {
                ring,
                loans,
                upload_claims,
                arena,
                host,
                expert_memory,
                native,
            })
        },
        |boot, planned, memory| {
            boot.then(move |boot| load(boot, planned, memory));
        },
    );
}

fn sized(bytes: u64, what: &str) -> Result<usize, EngineError> {
    usize::try_from(bytes).map_err(|_| EngineError::Runtime(format!("{what} of {bytes} bytes does not fit memory")))
}

/// Step 5: uploads the fixed objects.
fn load(mut boot: Boot, planned: Planned, memory: Memory) {
    let core = Arc::clone(&boot.core);
    let Memory {
        ring,
        loans,
        upload_claims,
        arena,
        host,
        expert_memory,
        native,
    } = memory;
    let (pieces, file_of) = match planned
        .layout
        .upload_pieces(ring.piece_bytes, boot.head_sidecar.as_ref())
    {
        Ok(pieces) => pieces,
        Err(error) => return boot.fail(flash_failed(error)),
    };
    let mut files = vec![Arc::clone(&planned.opened.file)];
    let mut names: Vec<_> = planned.layout.placements().iter().map(|p| p.name.clone()).collect();
    match (boot.head_sidecar.is_some(), boot.head_file.take()) {
        (true, Some(file)) => {
            files.push(Arc::new(file));
            names.push("text/int8_output_head".into());
        }
        (false, None) => {}
        _ => {
            return boot.fail(EngineError::Runtime(
                "the INT8 output head upload handle disagrees with preflight".into(),
            ));
        }
    }
    let files = Arc::from(files);
    let names = Arc::from(names);
    let file_of = Arc::from(file_of);
    let chains = ring.depth;
    let done = move |outcome: LoadOutcome| {
        // The last frame of the load lets go: the next step is a frame of its own.
        let kept = Kept { expert_memory, native };
        assemble(boot, planned, kept, outcome);
    };
    loader::start(
        &core,
        files,
        file_of,
        names,
        pieces,
        chains,
        arena,
        host,
        loans,
        Some(upload_claims),
        done,
    );
}

/// What the load leaves in place.
struct Kept {
    expert_memory: Option<DeviceBuffer>,
    native: Option<Rest>,
}

/// Step 6: resolves the fixed weights by address.
fn assemble(boot: Boot, planned: Planned, kept: Kept, outcome: LoadOutcome) {
    boot.stage(
        Some((planned, kept, outcome)),
        |boot, inputs| {
            let (planned, kept, outcome) = inputs
                .take()
                .ok_or_else(|| EngineError::Runtime("the Flash startup's uploaded weights are missing".to_string()))?;
            let LoadOutcome {
                arena,
                host,
                result,
                claims,
            } = outcome;
            result?;
            let UploadClaims {
                arena: weight_claim,
                ring,
                host: mapped,
            } = claims.ok_or_else(|| EngineError::Runtime("Flash upload claims were quarantined".into()))?;
            let mut claims = vec![weight_claim, ring];
            claims.extend(mapped);
            let arena =
                arena.ok_or_else(|| EngineError::Runtime("the weight upload arena was quarantined".to_string()))?;
            let host_base = match &host {
                // SAFETY: the arena is alive, and the model holds it until it is freed.
                Some(host) => Some(unsafe { host.device_address() }?),
                None => None,
            };
            let weights = planned.layout.resolve(arena.ptr(), host_base).map_err(flash_failed)?;
            let held = Held {
                static_bank: None,
                compact_bank: boot.compact_bank.take(),
                cache: None,
                expert_memory: kept.expert_memory,
                pad: None,
                _arena: arena,
                _host: host,
                claims,
            };
            let rest = kept.native;
            Ok((planned, weights, held, rest))
        },
        |boot, _, (planned, weights, held, rest)| boot.then(move |boot| pad(boot, planned, weights, held, rest)),
    );
}

/// What the cache is still to be built from.
struct Rest {
    staging: Arc<HostArena>,
    staging_claim: Claim,
    pool: Arc<TierPool>,
}

/// The multiple the shared down projection's width is widened to.
const PAD_MULTIPLE: u32 = 256;

/// Step 7: widens the shared down projections into a region of their own, and goes on when the lane has done it.
fn pad(mut boot: Boot, planned: Planned, weights: FixedWeights, mut held: Held, rest: Option<Rest>) {
    let core = Arc::clone(&boot.core);
    let widened = (|| {
        let config = planned.opened.artifact.config();
        let (hidden, layers) = (config.text.hidden_size, config.text.num_layers);
        let width = config.moe.shared_expert_intermediate_size;
        let padded = width.next_multiple_of(PAD_MULTIPLE);
        let (jobs, bytes) = padding(&weights, layers, hidden, width, padded);
        if jobs.is_empty() {
            return Ok((PaddedDown { jobs, base: None }, None));
        }
        let claim = boot.reservation()?.claim(Consumer::Scratch, bytes)?;
        let region = DeviceBuffer::alloc(&core.library, sized(bytes, "the widened down projections")?)?;
        let base = region.ptr();
        let launches = pad_launches(&jobs, base, hidden, width, padded).map_err(flash_failed)?;
        let mut launched = false;
        let submitted = core.lane_table().submit_ops(core.transfer_lane(0), false, |kernels| {
            for launch in launches {
                Op::Launch(launch).queue(kernels).map_err(|error| error.to_string())?;
                launched = true;
            }
            Ok::<_, String>(())
        });
        let marker = match submitted {
            Ok(((), marker)) => marker,
            Err(error) => {
                if launched {
                    held.claims.push(claim);
                    held.pad = Some(region);
                }
                return Err(EngineError::Runtime(format!(
                    "widening the shared down projections: {error}"
                )));
            }
        };
        held.claims.push(claim);
        Ok::<_, EngineError>((PaddedDown { jobs, base: Some(base) }, Some((region, marker))))
    })();
    match widened {
        Ok((padded_down, None)) => build_cache(boot, planned, weights, padded_down, held, rest),
        Ok((padded_down, Some((region, marker)))) => {
            held.pad = Some(region);
            // The frame may run on any worker: the cache is built, and memory freed on failure, in the engine's pool.
            let frame = transition(
                Kind::Startup,
                0,
                (boot, planned, weights, padded_down, held, rest),
                move |(boot, ..)| boot.core.tasks.confirmed(marker),
                move |(boot, planned, weights, padded_down, held, rest), ready| {
                    if ready == Some(true) {
                        boot.then(move |boot| build_cache(boot, planned, weights, padded_down, held, rest));
                    } else {
                        if ready.is_some() || !boot.core.tasks.confirmed(marker) {
                            mem::forget(held);
                        }
                        boot.fail(EngineError::Runtime(
                            "the shared projection padding did not retire".to_string(),
                        ));
                    }
                },
            );
            core.tasks.after(marker, frame);
        }
        Err(error) => {
            if held.pad.is_some() {
                mem::forget(held);
            }
            boot.fail(error);
        }
    }
}

/// Step 8a: reads the n-gram shards' scales (a few bytes each), then builds the tables and the cache.
fn build_cache(
    boot: Boot,
    planned: Planned,
    weights: FixedWeights,
    padded_down: PaddedDown,
    held: Held,
    rest: Option<Rest>,
) {
    let core = Arc::clone(&boot.core);
    let ranges = match scale_ranges(planned.opened.artifact.config(), |name| planned.layout.home(name)) {
        Ok(ranges) => ranges,
        Err(error) => {
            drop(held);
            return boot.fail(error);
        }
    };
    let (file, path) = (Arc::clone(&planned.opened.file), core.settings.model.artifact.clone());
    // A failed read ends the start with what was taken let go; the scales then go on in a task of the engine's pool.
    let scales: Reads = Box::new(move |read| {
        let scales = read.and_then(|read| {
            read.iter()
                .map(|bytes| bytes.as_slice().try_into().map(f32::from_le_bytes))
                .collect::<Result<Vec<f32>, _>>()
                .map_err(|_| EngineError::Runtime("an n-gram scale read came back short".to_string()))
        });
        match scales {
            Ok(scales) => boot.then(move |boot| build_tables(boot, planned, weights, padded_down, held, rest, scales)),
            Err(error) => {
                drop(held);
                boot.fail(error);
            }
        }
    });
    read_all(&core, file, path, ranges, Vec::new(), scales);
}

/// Step 8b: builds the n-gram tables over the artifact file, then the experts' cache, and delivers the model. The
/// tables come first: they can refuse, and the cache's workers are on the lattice from the moment it is built.
fn build_tables(
    mut boot: Boot,
    planned: Planned,
    weights: FixedWeights,
    padded_down: PaddedDown,
    mut held: Held,
    rest: Option<Rest>,
    scales: Vec<f32>,
) {
    let core = Arc::clone(&boot.core);
    let built = (|| {
        let tables = ngram_tables(&planned, &core.io, &scales)?;
        let Some(rest) = rest else {
            if held.compact_bank.is_some() {
                return Ok((None, tables));
            }
            return Err(EngineError::Runtime(
                "Flash startup has neither a cache nor a compact bank".to_owned(),
            ));
        };
        let plan = &planned.plan;
        let path = &core.settings.model.artifact;
        let layout = Arc::clone(&planned.experts);
        let file = startup::open_artifact(&core.guards, path)?;
        let piece = planned.piece;
        let port: Arc<dyn PartPort> = Arc::new(FilePartPort::new(Arc::clone(&core.io), Arc::new(file), piece));
        let split = core.settings.memory.weight_streaming.read_split as usize;
        let source = FileRecordSource::new(Arc::clone(&layout), port, split).map_err(expert_failed)?;
        let source = if planned.static_plan.is_some() {
            source.verify_records()
        } else {
            source
        };
        let (memory, shards) = match plan.expert_store {
            ExpertStoreMode::RamCached => {
                let claim = boot.reservation()?.claim_expert_ram(plan.host.expert_ram)?;
                let (memory, shards) = RamTier::demand(Arc::clone(&layout), plan.host.expert_ram_slots, claim)
                    .map_err(expert_failed)?
                    .into_parts();
                (Some(memory), shards)
            }
            _ => (None, Vec::new()),
        };
        let store = Arc::new(ExpertStore::new(source, memory, Arc::clone(&rest.staging)));
        let slots = DeviceSlots::lease(&rest.pool, core.account.holders(), plan.expert_cache.slot_count)
            .map_err(cache_failed)?;
        let free_list = SlotArena::new(
            0,
            plan.expert_staging.slot_bytes,
            plan.expert_staging.slots as u32,
            rest.staging_claim,
        );
        let lanes = Arc::new(RuntimeLanes::new(Arc::clone(&core), 0).map_err(EngineError::Runtime)?);
        let config = CacheConfig {
            store,
            tier: shards,
            device: slots,
            staging_slots: free_list,
            max_reads: core.settings.memory.weight_streaming.concurrent_reads as usize,
            frames: Arc::clone(&lanes) as Arc<dyn Frames>,
            copier: lanes as Arc<dyn CopyLane>,
        };
        let cache = ExpertCache::on_lattice(config, &core.lattice).map_err(cache_failed)?;
        Ok::<_, EngineError>((Some(cache), tables))
    })();
    match built {
        Ok((cache, tables)) => {
            held.cache = cache.map(Arc::new);
            let allocated = planned.layout.device_bytes()
                + planned.plan.expert_cache.bytes()
                + held.compact_bank.as_ref().map_or(0, |bank| bank.bytes());
            core.teardown.device_bytes.store(allocated, Ordering::Release);
            let Planned {
                opened,
                dimensions,
                plan,
                experts,
                static_plan,
                ..
            } = planned;
            let reservation = boot.reservation.take();
            let model = FlashModel {
                artifact: opened.artifact,
                dimensions,
                plan,
                weights,
                padded_down,
                tables,
                core: Arc::clone(&core),
                held: ManuallyDrop::new(held),
                reservation,
                admitted_pinned: boot.admitted_pinned,
                ple_lookahead: boot.ple_lookahead.take(),
                prompt_checkpoint: boot.prompt_checkpoint.take(),
            };
            if let Some(static_plan) = static_plan {
                populate_static_model(boot, model, experts, static_plan);
            } else {
                deliver_model(boot, model);
            }
        }
        Err(error) => {
            drop(held);
            boot.fail(error);
        }
    }
}

fn deliver_model(mut boot: Boot, model: FlashModel) {
    if let Some(ready) = boot.ready.take() {
        ready.deliver(Ok(model), release_abandoned);
    }
}

fn populate_static_model(boot: Boot, mut model: FlashModel, layout: Arc<ExpertLayout>, plan: StaticBankPlan) {
    let charge = plan.charge();
    let Some(cache) = model.held.cache.clone() else {
        boot.fail(EngineError::Runtime("static expert bank has no cache owner".into()));
        return;
    };
    let prepared = (|| -> Result<_, EngineError> {
        let reservation = model
            .reservation
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("static expert bank has no admitted reservation".into()))?;
        model
            .held
            .claims
            .push(reservation.claim(Consumer::Scratch, charge.device)?);
        model
            .held
            .claims
            .push(reservation.claim(Consumer::HostWeights, charge.pinned + charge.host)?);
        let table = DeviceBuffer::alloc(&boot.core.library, charge.device as usize)?;
        let staging = PinnedBuffer::alloc(&boot.core.library, UPLOAD_BYTES)?;
        Ok((table, staging))
    })();
    let (table, staging) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => {
            close_unstarted_static_model(model, move || boot.fail(error));
            return;
        }
    };
    let Some(expert_memory) = model.held.expert_memory.as_ref() else {
        close_unstarted_static_model(model, move || {
            boot.fail(EngineError::Runtime("missing native bank allocation".into()))
        });
        return;
    };
    let (arena, arena_bytes) = (expert_memory.ptr().get(), expert_memory.bytes() as u64);
    let ready = boot.ready.clone();
    let started = Instant::now();
    log::info!(
        "populating {} calibrated device expert records",
        super::static_bank::RECORDS
    );
    let start = populate::Start {
        core: Arc::clone(&boot.core),
        cache,
        layout,
        plan,
        arena,
        arena_bytes,
        table,
        staging,
        cancel: Arc::new(AtomicBool::new(false)),
        abandoned: Arc::new(move || ready.as_ref().is_none_or(|ready| ready.is_abandoned())),
    };
    populate::populate(
        start,
        Box::new(move |outcome| match outcome {
            Ok(bank) => {
                log::info!("Qwen4 device expert bank published in {:?}", started.elapsed());
                model.held.static_bank = Some(bank);
                model
                    .core
                    .teardown
                    .device_bytes
                    .fetch_add(charge.device, Ordering::AcqRel);
                deliver_model(boot, model);
            }
            Err(failure) => {
                let error = EngineError::Runtime(failure.error);
                if failure.uncertain {
                    log::error!("static bank startup could not establish device retirement");
                    mem::forget(model);
                    boot.fail(error);
                } else {
                    close_unstarted_static_model(model, move || boot.fail(error));
                }
            }
        }),
    );
}

/// An arrival nobody took: frees the model it carries.
fn release_abandoned(arrival: Result<FlashModel, EngineError>) {
    if let Ok(model) = arrival {
        if model.held.static_bank.is_some() || model.held.compact_bank.is_some() {
            close_unstarted_static_model(model, || ());
        } else {
            model.release();
        }
    }
}

fn close_unstarted_static_model(mut model: FlashModel, done: impl FnOnce() + Send + 'static) {
    let table = model.held.static_bank.take().map(|bank| bank.release_leases(None));
    let teardown = Arc::clone(&model.core.teardown);
    let Some(cache) = model.held.cache.clone() else {
        teardown.defer_failed_startup_release(move || {
            drop(table);
            model.release();
        });
        done();
        return;
    };
    cache.close_then(move |confirmed| {
        if confirmed && model.cache().is_some_and(ExpertCache::writes_retired) {
            teardown.defer_failed_startup_release(move || {
                drop(table);
                model.release();
            });
        } else {
            log::error!("the static startup cache did not confirm close; keeping its model allocations");
            mem::forget((table, model));
        }
        done();
    });
}

fn expert_failed(error: ExpertError) -> EngineError {
    EngineError::Runtime(format!("the expert store: {error}"))
}

fn cache_failed(error: CacheError) -> EngineError {
    EngineError::Runtime(format!("the expert cache: {error}"))
}

/// The n-gram table of each layer that has one, over the artifact file read in place; `scales` are the shards' scales
/// as [`scale_ranges`] placed them. Reads nothing: a table's rows are read as they are gathered.
fn ngram_tables(
    planned: &Planned,
    io: &Arc<AsyncIo>,
    scales: &[f32],
) -> Result<Vec<(u32, Arc<NgramRows>)>, EngineError> {
    let config = planned.opened.artifact.config();
    let geometry = NgramGeometry::of(config)?;
    let mut scales = scales.chunks_exact(geometry.parts as usize);
    let mut out = Vec::new();
    for layer in ngram_layers(config) {
        let mut shards: Vec<Arc<dyn ShardBytes>> = Vec::with_capacity(geometry.parts as usize);
        for shard in 0..geometry.parts {
            let name = ngram_shard(layer, shard);
            let Some(Home::File { offset, bytes }) = planned.layout.home(&name) else {
                return Err(EngineError::Runtime(format!("the artifact has no n-gram shard {name}")));
            };
            let part = FileShard::over(Arc::clone(io), Arc::clone(&planned.opened.file), offset, bytes)
                .map_err(|why| EngineError::Runtime(format!("sharing the artifact for {name}: {why}")))?;
            shards.push(Arc::new(part));
        }
        let rows = match geometry.shared_scale {
            Some(scale) => NgramRows::fp8(
                shards,
                geometry.shard_rows,
                geometry.total_rows,
                geometry.row_width,
                scale,
            ),
            None => {
                let own = scales.next().ok_or_else(|| {
                    EngineError::Runtime(format!("no scales were read for layer {layer}'s n-gram table"))
                })?;
                NgramRows::new(
                    shards,
                    geometry.shard_rows,
                    geometry.total_rows,
                    geometry.row_width,
                    own.to_vec(),
                )
            }
        }
        .map_err(flash_failed)?;
        out.push((layer, Arc::new(rows)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/startup_open.rs"]
mod startup_open_tests;
