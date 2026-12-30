//! The per-layer n-gram embedding (`Ple`, with the `PLEIDS`, `PLEGATHER` and `PLE` stages of `Stages`).
//!
//! Three kinds of stage make one quantum's embedding:
//!
//! - [`PleIdsStage`] (host) hashes the quantum's tokens into row ids, over the context the sequence carried;
//! - [`PleGatherStage`] (host, one per part, up to [`PARTS`]) reads its part's records from the mapped table into a
//!   pinned loan of its own and publishes it;
//! - [`PleApply`] (device) uploads the parts once all have arrived, expands the records, projects, gates and convolves
//!   them, and adds the result into the residual streams.
//!
//! What the host stages share with the device stage travels in the quantum ([`PleRows`]), which they reach through
//! [`FlashQuantum::ple`]; no stage holds a lock or waits for another: the graph's edges order them.

mod direct;
mod file_shard;
mod ngram;
pub(super) mod prepared;
pub(super) mod publication;

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use euhedral_graph::{Gate, GateRef, Stage, StageCx, StageError, Submitted};
use euhedral_inference_cuda::{DevicePtr, KernelOps, PinnedPool, PooledPinned};

pub use self::file_shard::FileShard;
use self::ngram::GatherReads;
pub(super) use self::ngram::gather_bounds;
pub use self::ngram::{
    GatherDone, MemoryShard, NgramEncoding, NgramIds, NgramRows, PARTS, PartSlots, PublishError, RowRead, ShardBytes,
    part_count, part_range,
};
use super::load::FixedLinear;
use super::prefix::retain_history;
use super::{FlashError, ops};
use crate::flash::quantum::FlashQuantum;
use crate::generation::CancelHandle;
use crate::stages::{Launch, fatal};
use euhedral_inference_model::flash::buffers::Weight;
use euhedral_inference_model::flash::buffers::{Carver, FlashRegions, ScratchSizes, StreamShape, bf16_bytes};
use euhedral_inference_model::flash::sequence::{Op, OpList, queue_all};
use euhedral_inference_model::flash_config::{LARGEST_PREFILL_CHUNK_TOKENS, PREFILL_CHUNK_TOKENS};
use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;
use euhedral_inference_runtime::Handoff;

/// The ids of a quantum's rows and the context after them.
#[derive(Debug)]
struct Hashed {
    ids: Vec<u64>,
    next_context: Box<[i32]>,
}

/// One part of the gather: the pinned records of its rows. The rows are those of [`part_range`].
#[derive(Debug)]
pub struct GatheredPart(GatheredLoan);

#[derive(Debug)]
enum GatheredLoan {
    Ordinary(PooledPinned),
    Prepared(prepared::Loan),
}

impl GatheredPart {
    fn loan(&self) -> &PooledPinned {
        match &self.0 {
            GatheredLoan::Ordinary(loan) => loan,
            GatheredLoan::Prepared(loan) => loan.pinned(),
        }
    }
}

impl From<PooledPinned> for GatheredPart {
    fn from(loan: PooledPinned) -> Self {
        Self(GatheredLoan::Ordinary(loan))
    }
}

impl From<prepared::Loan> for GatheredPart {
    fn from(loan: prepared::Loan) -> Self {
        Self(GatheredLoan::Prepared(loan))
    }
}

/// What the stages of one quantum's n-gram embedding hand to one another. Built with the context the sequence carried
/// into the quantum; the sequence takes [`PleRows::next_context`] once the quantum has committed, so an abandoned
/// quantum leaves the context as it was.
#[derive(Debug)]
pub struct PleRows {
    pub(super) first_scored_qwen4_prefill: bool,
    context: Box<[i32]>,
    hashed: OnceLock<Hashed>,
    first_context: OnceLock<Box<[i32]>>,
    parts: PartSlots<GatheredPart>,
    prepared: Option<Box<[Arc<prepared::PartGate>; PARTS]>>,
    prepared_seat: Option<Arc<prepared::Seat>>,
    pub(super) publication: OnceLock<Arc<publication::Publication>>,
}

impl PleRows {
    /// The hand-over for a quantum whose sequence carried `context`.
    pub fn new(context: Box<[i32]>) -> Self {
        Self {
            first_scored_qwen4_prefill: false,
            context,
            hashed: OnceLock::new(),
            first_context: OnceLock::new(),
            parts: PartSlots::new(PARTS),
            prepared: None,
            prepared_seat: None,
            publication: OnceLock::new(),
        }
    }

    /// The context after the quantum's tokens, once the ids stage has run.
    pub fn next_context(&self) -> Option<&[i32]> {
        self.hashed.get().map(|hashed| &*hashed.next_context)
    }

    pub fn first_context(&self) -> Option<&[i32]> {
        self.first_context.get().map(AsRef::as_ref)
    }

    fn ids(&self) -> Option<&[u64]> {
        self.hashed.get().map(|hashed| hashed.ids.as_slice())
    }
}

/// The ids stage: the row ids of the quantum's tokens.
#[derive(Clone, Debug)]
pub struct PleIdsStage {
    ids: Arc<NgramIds>,
}

impl PleIdsStage {
    pub fn new(ids: Arc<NgramIds>) -> Self {
        Self { ids }
    }

    /// Hashes `tokens`, the tokens of a quantum of `quantum_rows` rows, into `rows`. Refuses a token count that is not
    /// the rows and ids that were computed already.
    pub fn hash(&self, rows: &PleRows, tokens: &[u32], quantum_rows: usize) -> Result<(), StageError> {
        if tokens.len() != quantum_rows {
            return Err(fatal(format!(
                "a quantum of {quantum_rows} rows holds {} tokens",
                tokens.len()
            )));
        }
        let (ids, next_context) = self.ids.compute(&rows.context, tokens).map_err(fatal)?;
        rows.hashed
            .set(Hashed { ids, next_context })
            .map_err(|_| fatal("the n-gram ids of the quantum were computed twice"))
    }
}

impl Stage<FlashQuantum> for PleIdsStage {
    fn run(&self, quantum: &FlashQuantum, _cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        if quantum.ple.prepared.is_some() {
            if quantum.verifies() || !gather_in_frame(quantum.bank_prefill.is_some(), quantum.rows) {
                return Err(fatal("prepared PLE attached to an ineligible quantum"));
            }
            return Ok(Submitted::done());
        }
        self.hash(&quantum.ple, &quantum.tokens, quantum.rows)?;
        if quantum.verifies() {
            let (_, first_context) = self
                .ids
                .compute(&quantum.ple.context, &quantum.tokens[..1])
                .map_err(fatal)?;
            quantum
                .ple
                .first_context
                .set(first_context)
                .map_err(|_| fatal("the first-row context was computed twice"))?;
        }
        Ok(Submitted::done())
    }
}

/// One part of the gather.
#[derive(Clone, Debug)]
pub struct PleGatherStage {
    part: usize,
    table: Arc<NgramRows>,
    pool: Arc<PinnedPool>,
    split: bool,
}

impl PleGatherStage {
    /// Part `part` of the gather from `table`, into loans of `pool`. Refuses a part past [`PARTS`].
    pub fn new(part: usize, table: Arc<NgramRows>, pool: Arc<PinnedPool>) -> Result<Self, FlashError> {
        if part >= PARTS {
            return Err(FlashError::refused("ple gather", format!("part {part} of {PARTS}")));
        }
        let split = table.supports_split();
        Ok(Self {
            part,
            table,
            pool,
            split,
        })
    }
}

// The bank is published only for eligible resident prompt quanta. Use the actual row count for a short tail.
fn gather_in_frame(resident_prompt: bool, rows: usize) -> bool {
    resident_prompt && rows >= PREFILL_CHUNK_TOKENS as usize
}

impl Stage<FlashQuantum> for PleGatherStage {
    fn run(&self, quantum: &FlashQuantum, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        if let Some(prepared) = &quantum.ple.prepared {
            return run_prepared_part(cx, self.part, &quantum.ple.parts, &prepared[self.part]);
        }
        if !gather_in_frame(quantum.bank_prefill.is_some(), quantum.rows) {
            // The gate released after the part was published.
            return Ok(Submitted::done());
        }
        let rows = &quantum.ple;
        let reads = wide_prefill_reads(quantum.rows, self.table.encoding());
        run_part(cx, self.part, rows.ids(), &rows.parts, |end| {
            if self.split
                && (matches!(reads, GatherReads::Distinct)
                    || first_prefill_uses_owned_reads(
                        cfg!(target_os = "linux"),
                        rows.first_scored_qwen4_prefill,
                        quantum.rows,
                    ))
                && rows.ids().is_some_and(|ids| direct::fits(quantum.rows, ids.len()))
            {
                return self.start_split(Arc::clone(rows), end, quantum.cancel.clone(), reads);
            }
            self.start_reads(Arc::clone(rows), end, reads)
        })
    }

    fn pass_gate(&self, quantum: &FlashQuantum, gate: GateRef<'_>) -> bool {
        if quantum.ple.prepared.is_some() || gather_in_frame(quantum.bank_prefill.is_some(), quantum.rows) {
            // Let each part issue its reads on its own frame, outside the ID stage's fan-out.
            return true;
        }
        start_held(gate.hold(), |end| self.start(Arc::clone(&quantum.ple), end));
        false
    }
}

// Compare within the largest ordinary FP8 loan class. Each of eight parts has two 128-byte records per token.
fn first_prefill_uses_owned_reads(linux_burst: bool, first_scored_prefill: bool, rows: usize) -> bool {
    let largest = LARGEST_PREFILL_CHUNK_TOKENS as usize;
    linux_burst && first_scored_prefill && rows > largest / 2 && rows <= largest
}

fn wide_prefill_reads(rows: usize, encoding: NgramEncoding) -> GatherReads {
    match encoding {
        NgramEncoding::Fp8 { .. } if rows as u64 > LARGEST_PREFILL_CHUNK_TOKENS => GatherReads::Distinct,
        _ => GatherReads::Direct,
    }
}

fn run_prepared_part<T>(
    cx: &StageCx<'_>,
    part: usize,
    parts: &PartSlots<T>,
    gate: &prepared::PartGate,
) -> Result<Submitted, StageError> {
    if let Some(outcome) = gate.outcome() {
        return match outcome {
            Ok(()) if parts.get(part).is_some() => Ok(Submitted::done()),
            Ok(()) => Err(fatal("prepared PLE settled without published bytes")),
            Err(error) => Err(fatal(error)),
        };
    }
    start_held(cx.hold(), |end| gate.subscribe(end).map_err(fatal));
    Err(StageError::Held)
}

// A release offers this frame again. Publication precedes release, so only the first run starts a read.
fn run_part<T>(
    cx: &StageCx<'_>,
    part: usize,
    ids: Option<&[u64]>,
    parts: &PartSlots<T>,
    start: impl FnOnce(GatherEnd) -> Result<(), StageError>,
) -> Result<Submitted, StageError> {
    let ids = ids.ok_or_else(|| fatal(format!("part {part} ran before the n-gram ids")))?;
    if parts.get(part).is_some() || part_range(ids.len(), part).is_empty() {
        return Ok(Submitted::done());
    }
    start_held(cx.hold(), start);
    Err(StageError::Held)
}

fn start_held(gate: Gate, start: impl FnOnce(GatherEnd) -> Result<(), StageError>) {
    // A refused start drops the callback unrun. The caller then spends its gate.
    let held: Arc<Handoff<Gate>> = Handoff::new();
    held.send(gate);
    let ended = Arc::clone(&held);
    let end: GatherEnd = Box::new(move |result| {
        let Some(gate) = ended.take() else { return };
        match result {
            Ok(()) => gate.release(),
            Err(error) => gate.fail(error),
        }
    });
    if let Err(error) = start(end)
        && let Some(gate) = held.take()
    {
        gate.fail(error);
    }
}

/// What the end of a part's gather tells.
pub type GatherEnd = Box<dyn FnOnce(Result<(), StageError>) + Send>;

impl PleGatherStage {
    pub(super) fn supports_prepared(&self) -> bool {
        self.split
    }

    /// Starts reading this part's records of `rows`' ids and returns at once; `end` runs, as the work of a frame, when
    /// the part is published (a part of no rows ends at once, in this call), or with what failed. Refuses a start before
    /// the ids and a part published twice, starting nothing: `end` is then dropped unrun.
    pub fn start(&self, rows: Arc<PleRows>, end: GatherEnd) -> Result<(), StageError> {
        self.start_reads(rows, end, GatherReads::Direct)
    }

    fn start_split(
        &self,
        rows: Arc<PleRows>,
        end: GatherEnd,
        cancel: CancelHandle,
        reads: GatherReads,
    ) -> Result<(), StageError> {
        let ids = rows.ids().ok_or_else(|| fatal("missing n-gram ids"))?;
        let part = self.part;
        let range = part_range(ids.len(), part);
        let bytes = range.len() * direct::WIDTH;
        let loan = self.pool.acquire(bytes).map_err(fatal)?;
        self.start_split_with_loan(rows, end, cancel.into(), loan, reads)
    }

    fn start_split_with_loan<L: direct::GatherLoan + Into<GatheredPart> + 'static>(
        &self,
        rows: Arc<PleRows>,
        end: GatherEnd,
        cancel: direct::ReadCancel,
        loan: L,
        reads: GatherReads,
    ) -> Result<(), StageError> {
        let ids = rows.ids().ok_or_else(|| fatal("missing n-gram ids"))?;
        let part = self.part;
        let range = part_range(ids.len(), part);
        let plan = owned_plan(&self.table, ids, range, reads)?;
        let published = rows;
        // File handles must outlive every asynchronous read, including a discarded completion.
        let keep_files = Arc::clone(&self.table);
        let done = Box::new(move |result: Result<L, String>| {
            let publication = publish_owned(&published.parts, part, result.map(Into::into));
            finish_part(published, part, publication, end);
            drop(keep_files);
        });
        self.table.submit_split(plan, loan, cancel, done).map_err(fatal)
    }

    fn start_reads(&self, rows: Arc<PleRows>, end: GatherEnd, reads: GatherReads) -> Result<(), StageError> {
        let ids = rows
            .ids()
            .ok_or_else(|| fatal(format!("part {} ran before the n-gram ids", self.part)))?;
        let range = part_range(ids.len(), self.part);
        if range.is_empty() {
            super::release_handoff::after_release(rows, Ok(()), end);
            return Ok(());
        }
        let bytes = range.len() * self.table.record_bytes() as usize;
        let mut loan = self.pool.acquire(bytes).map_err(fatal)?;
        let part = self.part;
        let places = self.table.places(ids, range).map_err(fatal)?;
        let published = rows;
        let done: GatherDone = Box::new(move |records| {
            let result = records.map_err(fatal).and_then(|records| {
                let Some(slot) = loan.buffer_mut().as_mut_slice().get_mut(..records.len()) else {
                    return Err(fatal(format!(
                        "part {part}: {} bytes of records for a loan too small",
                        records.len()
                    )));
                };
                slot.copy_from_slice(&records);
                published
                    .parts
                    .publish(part, GatheredPart::from(loan))
                    .map_err(|(why, _)| fatal(format!("part {part} of the gather: {why:?}")))
            });
            finish_part(published, part, result, end);
        });
        self.table.gather_places(places, done, reads).map_err(fatal)
    }
}

fn owned_plan(
    table: &NgramRows,
    ids: &[u64],
    range: Range<usize>,
    reads: GatherReads,
) -> Result<ngram::SplitPlan, StageError> {
    match reads {
        GatherReads::Direct => table.split_plan_identity(ids, range),
        GatherReads::Distinct => table.split_plan(ids, range),
    }
    .map_err(fatal)
}

fn publish_owned<T>(parts: &PartSlots<T>, part: usize, result: Result<T, String>) -> Result<(), StageError> {
    parts
        .publish(part, result.map_err(fatal)?)
        .map_err(|(why, _)| fatal(format!("part {part}: {why:?}")))
}

// Ordinary and prepared gathers use the same successful publication edge.
fn finish_part(rows: Arc<PleRows>, part: usize, result: Result<(), StageError>, end: GatherEnd) {
    let publication = rows.publication.get().cloned();
    let context = publication.as_ref().and_then(|_| rows.next_context()?.try_into().ok());
    super::release_handoff::after_release(rows, result, |result| {
        if let (Ok(()), Some(publication)) = (&result, publication) {
            publication.part_published(part, context);
        }
        end(result);
    });
}

/// The sizes of the embedding, checked against the table and the streams.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PleShape {
    hidden: u32,
    streams: u32,
    heads: u32,
    row_width: u32,
    record_bytes: u32,
    encoding: NgramEncoding,
    taps: u32,
    dilation: u32,
    epsilon: f32,
}

impl PleShape {
    /// The embedding of the rows `ids` addresses in `table`, convolved over `taps` rows at `dilation`. The heads, the
    /// row width and the record size are those of the id function and the store, so the two cannot disagree. Refuses a width that is not the heads' rows
    /// concatenated.
    #[allow(clippy::too_many_arguments, reason = "the sizes of the id function and the store")]
    pub fn new(
        hidden: u32,
        streams: u32,
        embed_dim: u32,
        ids: &NgramIds,
        table: &NgramRows,
        taps: u32,
        dilation: u32,
        epsilon: f32,
    ) -> Result<Self, FlashError> {
        let heads =
            u32::try_from(ids.heads()).map_err(|_| FlashError::refused("ple", format!("{} heads", ids.heads())))?;
        let (row_width, record_bytes) = (table.row_width(), table.record_bytes());
        const OP: &str = "ple";
        if u64::from(heads) * u64::from(row_width) != u64::from(embed_dim) || heads == 0 {
            return Err(FlashError::refused(
                OP,
                format!("{heads} heads of {row_width} values do not concatenate to the embedding width {embed_dim}"),
            ));
        }
        let state_ok = hidden > 0 && streams > 0 && u64::from(hidden) * u64::from(streams) <= u64::from(u32::MAX);
        let history = u64::from(taps.saturating_sub(1)) * u64::from(dilation);
        if !state_ok
            || taps < 2
            || dilation == 0
            || history > 32
            || !row_width.is_multiple_of(16)
            || !epsilon.is_finite()
        {
            return Err(FlashError::refused(
                OP,
                format!(
                    "hidden {hidden}, streams {streams}, taps {taps}, dilation {dilation} (history {history} of at most 32), rows of {row_width} (a multiple of 16), epsilon {epsilon}"
                ),
            ));
        }
        Ok(Self {
            hidden,
            streams,
            heads,
            row_width,
            record_bytes,
            encoding: table.encoding(),
            taps,
            dilation,
            epsilon,
        })
    }

    fn state_width(&self) -> u32 {
        self.hidden * self.streams
    }

    fn embed_dim(&self) -> u32 {
        self.heads * self.row_width
    }

    /// The rows of convolution history a sequence keeps.
    pub fn history_rows(&self) -> u32 {
        (self.taps - 1) * self.dilation
    }

    fn carve(&self, carver: &mut Carver, rows: u32) -> PleScratch {
        let width = self.state_width();
        PleScratch {
            records: carver.take(u64::from(rows) * u64::from(self.heads) * u64::from(self.record_bytes)),
            embedding: carver.take(bf16_bytes(rows, self.embed_dim())),
            key: carver.take(bf16_bytes(rows, width)),
            key_normed: carver.take(bf16_bytes(rows, width)),
            value: carver.take(bf16_bytes(rows, self.hidden)),
            query: carver.take(bf16_bytes(rows, width)),
            gated: carver.take(bf16_bytes(rows, width)),
            gated_normed: carver.take(bf16_bytes(rows, width)),
        }
    }

    /// The expansion scratch the two projections take for `rows` rows on `device`: what [`PleApply::new`] asks of the
    /// regions.
    pub fn expansion_bytes(&self, weights: &PleWeights, device: &Nvfp4Device, rows: u32) -> u64 {
        let embed_dim = self.embed_dim();
        weights
            .key_proj
            .expansion_bytes(device, rows, embed_dim, self.state_width())
            .max(weights.value_proj.expansion_bytes(device, rows, embed_dim, self.hidden))
    }

    /// The bytes of the scratch of `rows` rows.
    pub fn scratch_bytes(&self, rows: u32) -> u64 {
        let mut carver = Carver::new(DevicePtr::NULL);
        self.carve(&mut carver, rows);
        carver.bytes()
    }
}

#[derive(Clone, Copy, Debug)]
struct PleScratch {
    records: DevicePtr,
    embedding: DevicePtr,
    key: DevicePtr,
    key_normed: DevicePtr,
    value: DevicePtr,
    query: DevicePtr,
    gated: DevicePtr,
    gated_normed: DevicePtr,
}

/// The weights of the embedding: the key and value projections, and the BF16 norms and convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleWeights {
    pub key_proj: FixedLinear,
    pub value_proj: FixedLinear,
    pub norm_key: Weight,
    pub norm_query: Weight,
    pub norm_conv: Weight,
    pub convolution: Weight,
}

/// The device stage: the upload of the gathered records and the embedding's arithmetic.
#[derive(Clone, Debug)]
pub struct PleApply {
    shape: PleShape,
    weights: PleWeights,
    /// The sequence's convolution history (`(taps - 1) * dilation` rows of the state width).
    history: DevicePtr,
    regions: FlashRegions,
    device: Nvfp4Device,
}

impl PleApply {
    /// Refuses regions of another stream shape or with less scratch than the embedding takes for their rows.
    pub fn new(
        shape: PleShape,
        weights: PleWeights,
        history: DevicePtr,
        regions: FlashRegions,
        device: Nvfp4Device,
    ) -> Result<Self, FlashError> {
        let rows = regions.capacity_rows();
        regions.require(
            "ple",
            StreamShape::new(shape.hidden, shape.streams)?,
            ScratchSizes {
                layer: shape.scratch_bytes(rows),
                expansion: shape.expansion_bytes(&weights, &device, rows),
                ..ScratchSizes::default()
            },
        )?;
        Ok(Self {
            shape,
            weights,
            history,
            regions,
            device,
        })
    }

    /// The operations after the records are on the device, ending with the add into the streams.
    pub fn ops(&self, rows: u32, exact: bool) -> Result<OpList<'static>, FlashError> {
        self.ops_with_prefix(rows, exact, ops::Bf16Rows::Ordinary, None)
    }

    fn ops_with_prefix(
        &self,
        rows: u32,
        exact: bool,
        geometry: ops::Bf16Rows,
        prefix: Option<DevicePtr>,
    ) -> Result<OpList<'static>, FlashError> {
        let shape = &self.shape;
        let weights = &self.weights;
        let scratch = shape.carve(&mut Carver::new(self.regions.layer_scratch), rows);
        let width = shape.state_width();
        let streams = self.regions.state;
        let expansion = self.regions.expansion_scratch();
        let linear = |weight: FixedLinear, output, n| {
            weight.project_for_rows(
                &self.device,
                scratch.embedding,
                output,
                rows,
                shape.embed_dim(),
                n,
                expansion,
                exact,
                geometry,
            )
        };
        let mut list = OpList::new();
        let expanded = match shape.encoding {
            NgramEncoding::Nvfp4 => ops::ngram_expand(
                scratch.records,
                scratch.embedding,
                rows * shape.heads,
                shape.row_width,
                shape.record_bytes,
            ),
            NgramEncoding::Fp8 { scale } => ops::ngram_expand_fp8(
                scratch.records,
                scratch.embedding,
                rows * shape.heads,
                shape.row_width,
                scale,
            ),
        };
        list.push(Op::Launch(expanded?));
        list.push(linear(weights.key_proj, scratch.key, width)?);
        list.push(Op::Launch(ops::grouped_rms_norm(
            scratch.key,
            weights.norm_key.address,
            scratch.key_normed,
            rows,
            shape.streams,
            shape.hidden,
            shape.epsilon,
        )?));
        list.push(linear(weights.value_proj, scratch.value, shape.hidden)?);
        list.push(Op::Launch(ops::grouped_rms_norm(
            streams,
            weights.norm_query.address,
            scratch.query,
            rows,
            shape.streams,
            shape.hidden,
            shape.epsilon,
        )?));
        list.push(Op::Launch(ops::ple_gate(
            scratch.key_normed,
            scratch.query,
            scratch.value,
            scratch.gated,
            rows,
            shape.streams,
            shape.hidden,
        )?));
        list.push(Op::Launch(ops::grouped_rms_norm(
            scratch.gated,
            weights.norm_conv.address,
            scratch.gated_normed,
            rows,
            shape.streams,
            shape.hidden,
            shape.epsilon,
        )?));
        list.push(Op::Launch(ops::ple_conv(
            scratch.gated_normed,
            scratch.gated,
            self.history,
            weights.convolution.address,
            self.regions.ple_output,
            rows,
            width,
            shape.taps,
            shape.dilation,
        )?));
        if let Some(prefix) = prefix {
            retain_history(
                &mut list,
                self.history,
                scratch.gated_normed,
                prefix,
                width,
                shape.history_rows(),
            );
        }
        list.push(Op::Launch(ops::conv_history(
            scratch.gated_normed,
            self.history,
            rows,
            width,
            shape.history_rows(),
        )?));
        list.push(Op::ResidualAdd {
            residual: streams,
            delta: self.regions.ple_output,
            output: streams,
            rows,
            width,
        });
        Ok(list)
    }

    /// The destination and the byte count of the upload of the records of `range` into the staged records of `rows`
    /// rows.
    fn upload_extent(&self, rows: u32, range: &Range<usize>) -> (DevicePtr, usize) {
        let records = shape_records(&self.shape, &self.regions, rows);
        let record = u64::from(self.shape.record_bytes);
        (
            records.offset(range.start as u64 * record),
            range.len() * self.shape.record_bytes as usize,
        )
    }

    /// The uploads of `parts` to their places in the records, in part order.
    fn uploads<'a>(&self, rows: u32, parts: &'a [(Range<usize>, &'a GatheredPart)]) -> OpList<'a> {
        parts
            .iter()
            .map(|(range, part)| {
                let (destination, bytes) = self.upload_extent(rows, range);
                Op::Upload {
                    destination,
                    source: part.loan().buffer(),
                    offset: 0,
                    bytes,
                }
            })
            .collect()
    }

    /// The gathered parts of a quantum of `rows` rows, in row order. Refuses rows past the regions' capacity, ids that
    /// are not there or not `rows` of the heads, and a part that never arrived.
    fn parts<'a>(
        &self,
        rows: u32,
        hand_over: &'a PleRows,
    ) -> Result<Vec<(Range<usize>, &'a GatheredPart)>, StageError> {
        if rows > self.regions.capacity_rows() {
            return Err(fatal(format!(
                "a quantum of {rows} rows exceeds the {} rows the flash regions hold",
                self.regions.capacity_rows()
            )));
        }
        let count = hand_over
            .ids()
            .ok_or_else(|| fatal("the n-gram embedding ran before the ids"))?
            .len();
        let expected = u64::from(rows) * u64::from(self.shape.heads);
        if count as u64 != expected {
            return Err(fatal(format!(
                "{count} n-gram row ids for {rows} rows of {} heads, expected {expected}",
                self.shape.heads
            )));
        }
        hand_over
            .parts
            .join(count)
            .map_err(|part| fatal(format!("part {part} of the n-gram gather never arrived")))
    }
}

/// Where the records of `rows` rows are staged on the device.
fn shape_records(shape: &PleShape, regions: &FlashRegions, rows: u32) -> DevicePtr {
    shape.carve(&mut Carver::new(regions.layer_scratch), rows).records
}

impl Launch<FlashQuantum> for PleApply {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let rows = quantum.rows_u32()?;
        let parts = self.parts(rows, &quantum.ple)?;
        queue_all(&self.uploads(rows, &parts), kernels).map_err(fatal)?;
        let prefix = quantum.checkpoint().map(|checkpoint| checkpoint.ple());
        let ops = self
            .ops_with_prefix(
                rows,
                kernels.exact_numerics(),
                quantum.prompt_arithmetic.for_lane(kernels).projection(),
                prefix,
            )
            .map_err(fatal)?;
        queue_all(&ops, kernels).map_err(fatal)
    }
}

eager!(PleApply);

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/ple/short_owned.rs"]
mod short_owned;
