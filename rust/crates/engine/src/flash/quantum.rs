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
use euhedral_inference_model::workspace_layout::BufferSlot;

use super::moe::block::MoeBlock;
use super::ple::PleRows;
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
    /// The row's logits are copied to the host, which selects.
    Host(Arc<RowReadback>),
}

/// One chunk of a Flash-Next sequence, as its stages see it.
#[derive(Debug)]
pub struct FlashQuantum {
    id: u64,
    pub(crate) rows: usize,
    workspace: Arc<Workspace>,
    mode: SubmitMode,
    lanes: LaneTable,
    unmarked: Unmarked,
    pub(crate) tokens: Vec<u32>,
    /// The rows scored: 0 or 1.
    pub(crate) logits_rows: usize,
    selection: Option<Arc<Selection>>,
    row_readback: Option<Arc<RowReadback>>,
    /// The pinned copy of the input record, held until the quantum is dropped: its upload reads it.
    staging: Option<PooledPinned>,
    uploaded: bool,
    /// The marker of the work that uploaded the input record: the quantum's first stage waits for it on the device.
    pub(crate) prepared: Option<Marker>,
    pub(crate) ple: Arc<PleRows>,
    pub(crate) moe: Arc<MoeBlock>,
    pub(crate) placement: Arc<ChunkPlacement>,
}

impl FlashQuantum {
    /// The quantum of the rows `tokens` at `placement`, over `workspace`, whose stages submit with `mode` on `lanes` and
    /// hand one another `ple` and `moe`. Refused when a token is outside the vocabulary of `config`, or when the
    /// workspace was sized for fewer rows, or cannot score a row.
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
    ) -> Result<Self, QuantumError> {
        let rows = tokens.len();
        workspace.view(rows as u64)?;
        if let Some((row, id)) = tokens
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= config.vocab_size)
        {
            return Err(QuantumError::TokenOutsideVocabulary {
                id: *id,
                row,
                vocabulary: config.vocab_size,
            });
        }
        let (logits_rows, selection, row_readback) = match scoring {
            Scoring::None => (0, None, None),
            Scoring::Device(selection) => (1, Some(selection), None),
            Scoring::Host(readback) => (1, None, Some(readback)),
        };
        workspace.rows().check_logits(logits_rows as u64)?;
        Ok(Self {
            id: next_quantum_id(),
            rows,
            workspace,
            mode,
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
            placement,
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

    /// The words and readback the quantum's argmax fills, if it selects on the device.
    pub fn selection(&self) -> Option<&Arc<Selection>> {
        self.selection.as_ref()
    }

    /// The readback the quantum's logits row is copied to, if the host selects.
    pub fn row_readback(&self) -> Option<&Arc<RowReadback>> {
        self.row_readback.as_ref()
    }

    /// The hand-over of the n-gram embedding.
    pub fn ple_rows(&self) -> &Arc<PleRows> {
        &self.ple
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
    /// queues its upload to the workspace's input slot through `kernels`. The pinned copy is held until the quantum is
    /// dropped. Record the marker of the submission that carried it with [`FlashQuantum::prepared_after`]: the
    /// quantum's first stage waits for it on the device.
    pub fn prepare(&mut self, pool: &Arc<PinnedPool>, kernels: &mut dyn KernelOps) -> Result<(), PrepareError> {
        let record = encode_input_record(&self.tokens, u64::from(self.placement.start()));
        let mut loan = pool.acquire(record.len())?;
        loan.buffer_mut().as_mut_slice()[..record.len()].copy_from_slice(&record);
        // SAFETY: the loan is held by the quantum, which is dropped only after its device work retired, and nothing
        // writes it again.
        unsafe { kernels.copy_upload_to_device(self.slot(BufferSlot::TokenIds), loan.buffer(), 0, record.len()) }?;
        self.staging = Some(loan);
        self.uploaded = true;
        self.prepared = None;
        Ok(())
    }

    /// The marker of the work that uploaded the input record ([`FlashQuantum::prepare`]).
    pub fn prepared_after(&mut self, marker: Marker) {
        self.prepared = Some(marker);
    }
}

impl StageQuantum for FlashQuantum {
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
        if self.uploaded && self.prepared.is_none() {
            Err(fatal(
                "the quantum's input record was queued for upload, but the marker of that work was never recorded \
                 with `prepared_after`",
            ))
        } else {
            Ok(())
        }
    }
}
