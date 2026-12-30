//! The quantum of a Flash-Next sequence: the rows of one chunk, with what its stages hand to one another and where its
//! rows lie in the sequence.
//!
//! One quantum is one sequence's chunk on the sequence's workspace, so it has no segments and no cache views of its own:
//! the page tables its cache layers read come with its [`ChunkPlacement`]. Its fields are set once, by
//! [`FlashQuantum::new`].

use std::sync::Arc;

use euhedral_graph::{Marker, StageError};
use euhedral_inference_cuda::lanes::{LaneTable, Unmarked};
use euhedral_inference_cuda::{DevicePtr, KernelOps, PinnedPool, PooledPinned, SubmitMode};
use euhedral_inference_model::config::ModelConfig;
use euhedral_inference_model::flash::chunk::ChunkPlacement;
use euhedral_inference_model::workspace::Workspace;
use euhedral_inference_model::workspace_layout::{BufferSlot, WorkspaceRows};

use super::moe::block::MoeBlock;
use super::ple::PleRows;
use super::prefix::Checkpoint;
use super::replay::Run;
use crate::generation::CancelHandle;
use crate::quantum::{PrepareError, encode_input_record};
use crate::stages::sampling::{RowReadback, Selection};
use crate::stages::{QuantumError, StageQuantum, fatal, next_quantum_id};

/// How the quantum's last row is read.
#[derive(Debug)]
pub enum Scoring {
    /// No row is scored: a chunk of the prompt that is not the last.
    None,
    /// The row's argmax is selected on the device, into these words.
    Device(Arc<Selection>),
    /// Selects both verification rows in order after their serial head projections.
    Verification {
        selection: Arc<Selection>,
        checkpoint: Arc<Checkpoint>,
    },
    /// The row's logits are copied to the host, which selects.
    Host(Arc<RowReadback>),
}

impl Scoring {
    fn kind(&self) -> ScoringKind {
        match self {
            Scoring::None => ScoringKind::None,
            Scoring::Device(_) | Scoring::Verification { .. } => ScoringKind::Device,
            Scoring::Host(_) => ScoringKind::Host,
        }
    }
}

/// What a [`Scoring`] does, without what it carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScoringKind {
    None,
    Device,
    Host,
}

impl ScoringKind {
    /// The logits rows the scoring fills: none for a chunk that scores nothing, else the last row.
    pub(crate) fn logits_rows(self) -> usize {
        match self {
            ScoringKind::None => 0,
            ScoringKind::Device | ScoringKind::Host => 1,
        }
    }
}

/// The logits rows a quantum of `tokens` scored as `scoring` fills, or the refusal of what a workspace sized for
/// `capacity` rows and a model of `vocabulary` ids cannot take: more rows than the workspace holds, a token id at or
/// above `vocabulary`, or more scored rows than its logits hold.
pub(crate) fn admit(
    tokens: &[u32],
    scoring: ScoringKind,
    capacity: WorkspaceRows,
    vocabulary: usize,
) -> Result<usize, QuantumError> {
    capacity.check(tokens.len() as u64)?;
    if let Some((row, id)) = tokens.iter().enumerate().find(|(_, id)| **id as usize >= vocabulary) {
        return Err(QuantumError::TokenOutsideVocabulary {
            id: *id,
            row,
            vocabulary,
        });
    }
    let logits_rows = scoring.logits_rows();
    capacity.check_logits(logits_rows as u64)?;
    Ok(logits_rows)
}

/// Whether a quantum whose input record `uploaded` is ready to start: an upload needs the marker of its work, which
/// `recorded` says was kept.
pub(crate) fn check_upload(uploaded: bool, recorded: bool) -> Result<(), StageError> {
    if uploaded && !recorded {
        return Err(fatal(
            "the quantum's input record was queued for upload, but the marker of that work was never recorded \
             with `prepared_after`",
        ));
    }
    Ok(())
}

/// Arithmetic for Qwen4 prompt rows carried by a Flash quantum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PromptArithmetic {
    #[default]
    Ordinary,
    Singleton,
}

impl PromptArithmetic {
    pub(super) fn for_step(qwen4: bool, prefill: bool, rows: u32, verification: bool) -> Self {
        if qwen4 && prefill && rows == 1 && !verification {
            Self::Singleton
        } else {
            Self::Ordinary
        }
    }

    pub(super) fn for_lane(self, kernels: &dyn KernelOps) -> Self {
        if kernels.exact_numerics() || kernels.row_exact() {
            Self::Ordinary
        } else {
            self
        }
    }

    pub(super) fn projection(self) -> super::ops::Bf16Rows {
        match self {
            Self::Singleton => super::ops::Bf16Rows::PromptSingleton,
            Self::Ordinary => super::ops::Bf16Rows::Ordinary,
        }
    }
}

/// One chunk of a Flash-Next sequence, as its stages see it.
#[derive(Debug)]
pub struct FlashQuantum {
    pub(super) prompt_arithmetic: PromptArithmetic,
    pub(super) compact: Option<Arc<super::compact_route::Bank>>,
    pub(super) static_route: Option<super::static_bank::BankView>,
    pub(super) fused_weight_combine: bool,
    pub(super) bank_prefill: Option<super::static_bank::BankView>,
    id: u64,
    pub(crate) rows: usize,
    pub(super) replay: Option<Run>,
    pub(super) workspace: Arc<Workspace>,
    mode: SubmitMode,
    checkpoint: Option<Arc<Checkpoint>>,
    lanes: LaneTable,
    unmarked: Unmarked,
    pub(crate) tokens: Vec<u32>,
    /// The rows scored: 0 or 1.
    pub(crate) logits_rows: usize,
    selection: Option<Arc<Selection>>,
    row_readback: Option<Arc<RowReadback>>,
    /// The pinned input record, retained here until the owner takes it after preparation.
    staging: Option<PooledPinned>,
    uploaded: bool,
    /// The marker of the work that uploaded the input record: the quantum's first stage waits for it on the device.
    pub(crate) prepared: Option<Marker>,
    pub(crate) ple: Arc<PleRows>,
    pub(crate) moe: Arc<MoeBlock>,
    owns_moe: bool,
    pub(crate) placement: Arc<ChunkPlacement>,
    /// The cancel of the quantum's request: its MoE stages fetch and run no further expert once it is set.
    pub(crate) cancel: CancelHandle,
}

impl FlashQuantum {
    /// The quantum of the rows `tokens` at `placement`, over `workspace`, whose stages submit with `mode` on `lanes` and
    /// hand one another `ple` and `moe`. Refused when a token is outside the vocabulary of `config`, or when the
    /// workspace was sized for fewer rows, or cannot score a row. `cancel` is the request's: once it is cancelled the
    /// quantum's remaining experts are skipped.
    #[allow(
        clippy::too_many_arguments,
        reason = "the fields the sequence's owner fixes for a quantum; a builder would only rename them"
    )]
    pub fn new(
        tokens: Vec<u32>,
        scoring: Scoring,
        placement: Arc<ChunkPlacement>,
        ple: Arc<PleRows>,
        moe: Arc<MoeBlock>,
        workspace: Arc<Workspace>,
        mode: SubmitMode,
        config: &ModelConfig,
        lanes: LaneTable,
        cancel: CancelHandle,
    ) -> Result<Self, QuantumError> {
        let rows = tokens.len();
        let verification = matches!(&scoring, Scoring::Verification { .. });
        if let Scoring::Verification { selection, .. } = &scoring
            && (rows != 2 || selection.capacity() < 2)
        {
            return Err(QuantumError::FlashVerification {
                rows,
                selections: selection.capacity(),
            });
        }
        let mut mode = mode;
        if verification {
            mode.row_exact = true;
            mode.prompt = false;
            mode.pdl = false;
        }
        let logits_rows = admit(&tokens, scoring.kind(), workspace.rows(), config.vocab_size)?;
        let (selection, row_readback, checkpoint) = match scoring {
            Scoring::None => (None, None, None),
            Scoring::Device(selection) => (Some(selection), None, None),
            Scoring::Verification { selection, checkpoint } => (Some(selection), None, Some(checkpoint)),
            Scoring::Host(readback) => (None, Some(readback), None),
        };
        Ok(Self {
            prompt_arithmetic: PromptArithmetic::Ordinary,
            compact: None,
            static_route: None,
            replay: None,
            bank_prefill: None,
            fused_weight_combine: false,
            id: next_quantum_id(),
            rows,
            workspace,
            mode,
            checkpoint,
            unmarked: Unmarked::new(lanes.len()),
            lanes,
            tokens,
            logits_rows,
            selection,
            row_readback,
            staging: None,
            uploaded: false,
            prepared: None,
            ple,
            moe,
            owns_moe: false,
            placement,
            cancel,
        })
    }

    /// The quantum's own number.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The rows of the quantum.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whether the owner explicitly requested two-row verification.
    pub fn verifies(&self) -> bool {
        self.checkpoint.is_some()
    }

    pub fn checkpoint(&self) -> Option<&Checkpoint> {
        self.checkpoint.as_deref()
    }

    /// The words and readback the quantum's argmax fills, if it selects on the device.
    pub fn selection(&self) -> Option<&Arc<Selection>> {
        self.selection.as_ref()
    }

    /// The two greedy selections in input order, after a successful verifier retirement.
    pub fn verification_tokens(&self) -> Option<[Option<u32>; 2]> {
        if !self.verifies() {
            return None;
        }
        let keys = self.selection()?;
        Some([keys.token(0), keys.token(1)])
    }

    /// The readback the quantum's logits row is copied to, if the host selects.
    pub fn row_readback(&self) -> Option<&Arc<RowReadback>> {
        self.row_readback.as_ref()
    }

    /// The hand-over of the n-gram embedding.
    pub fn ple_rows(&self) -> &Arc<PleRows> {
        &self.ple
    }

    pub(super) fn claim_moe(&mut self) -> bool {
        if self.owns_moe || !self.moe.plan().claim_quantum() {
            return false;
        }
        self.owns_moe = true;
        true
    }

    pub(super) fn release_moe(&mut self) {
        if self.owns_moe {
            self.moe.plan().release_quantum();
            self.owns_moe = false;
        }
    }

    /// The hand-over of the mixture-of-experts stages.
    pub fn moe_block(&self) -> &Arc<MoeBlock> {
        &self.moe
    }

    /// Where the quantum's rows lie in their sequence, with the page tables of the layers that read the cache.
    pub fn chunk_placement(&self) -> &Arc<ChunkPlacement> {
        &self.placement
    }

    /// The device address of `slot`; for the input record, the workspace's first.
    pub(crate) fn slot(&self, slot: BufferSlot) -> DevicePtr {
        if slot == BufferSlot::TokenIds {
            return self.workspace.input_record(0);
        }
        self.workspace.buffer(slot).ptr()
    }

    /// Rows as the launches take them.
    pub(crate) fn rows_u32(&self) -> Result<u32, StageError> {
        u32::try_from(self.rows).map_err(|_| fatal(format!("{} rows exceed a launch", self.rows)))
    }

    /// Writes the quantum's input record (its token ids, then its start position) into pinned memory from `pool`, and
    /// queues its upload to the workspace's input slot through `kernels`. Keep the pinned copy through owner-lane
    /// retirement. Record the marker of the submission that carried it with [`FlashQuantum::prepared_after`]: the
    /// quantum's first stage waits for it on the device.
    pub fn prepare(&mut self, pool: &Arc<PinnedPool>, kernels: &mut dyn KernelOps) -> Result<(), PrepareError> {
        let record = encode_input_record(&self.tokens, u64::from(self.placement.start()));
        let mut loan = pool.acquire(record.len())?;
        loan.buffer_mut().as_mut_slice()[..record.len()].copy_from_slice(&record);
        let destination = self.slot(BufferSlot::TokenIds);
        // Keep the source even when the upload reports an error after enqueueing.
        let loan = self.staging.insert(loan);
        // SAFETY: the quantum retains the source through its preparation fence and nothing writes it again.
        unsafe { kernels.copy_upload_to_device(destination, loan.buffer(), 0, record.len()) }?;
        self.uploaded = true;
        self.prepared = None;
        Ok(())
    }

    /// Transfers the upload source to the owner that also retains the cache-table upload sources.
    pub(super) fn take_input_staging(&mut self) -> Option<PooledPinned> {
        self.staging.take()
    }

    /// The marker of the work that uploaded the input record ([`FlashQuantum::prepare`]).
    pub fn prepared_after(&mut self, marker: Marker) {
        self.prepared = Some(marker);
    }
}

impl Drop for FlashQuantum {
    fn drop(&mut self) {
        self.release_moe();
    }
}

impl StageQuantum for FlashQuantum {
    fn resident_decode(&self) -> bool {
        self.static_route.is_some()
    }

    fn lanes(&self) -> &LaneTable {
        &self.lanes
    }

    fn submit_mode(&self) -> SubmitMode {
        self.mode
    }

    fn failed_markers(&self) -> &Unmarked {
        &self.unmarked
    }

    fn check_prepared(&self) -> Result<(), StageError> {
        check_upload(self.uploaded, self.prepared.is_some())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/flash/quantum.rs"]
mod tests;
