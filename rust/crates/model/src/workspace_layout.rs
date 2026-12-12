//! The slots of the workspace and their sizes: one buffer per slot of the execution plan, sized for a prefill chunk's
//! rows, and the input records a quantum reads its token ids and start positions from.

use euhedral_inference_cuda::launch::gdn::{CHUNK_ROWS, CONTROL_BLOCK_BYTES};
use thiserror::Error;

use crate::config::ModelConfig;

/// The element a slot holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Element {
    Bf16,
    Fp32,
}

impl Element {
    /// Bytes of one element.
    pub fn bytes(self) -> u64 {
        match self {
            Element::Bf16 => 2,
            Element::Fp32 => 4,
        }
    }
}

/// A named buffer of the execution plan the pilot's views use, and the input record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BufferSlot {
    HiddenState,
    MixerHidden,
    FinalHiddenState,
    InputNormalized,
    QkProjected,
    ValueZProjected,
    AProjected,
    BProjected,
    GdnAlpha,
    GdnBeta,
    GdnConvolved,
    GdnRecurrent,
    GdnNormalized,
    AttentionQkNormalized,
    AttentionContext,
    MixerDelta,
    PostMixerNormalized,
    GateUp,
    Swiglu,
    FfnDelta,
    FinalNormalized,
    Logits,
    /// MTP stem scratch: one normalized half.
    MtpNormed,
    /// MTP stem scratch: the packed `[embedding; hidden]` rows.
    MtpPacked,
    /// The chunked recurrence's control blocks: [`CONTROL_BLOCK_BYTES`] per 16-row chunk per value head, so a row
    /// holds 208 bytes per value head and the rows are counted on the 16-row grid ([`slot_rows`]).
    GdnChunkControl,
    /// The quantum's input record: its token ids (32-bit), then its start positions (64-bit, 8-byte aligned).
    TokenIds,
}

impl BufferSlot {
    /// Every slot, in allocation order.
    pub const ALL: [BufferSlot; 26] = [
        BufferSlot::HiddenState,
        BufferSlot::MixerHidden,
        BufferSlot::FinalHiddenState,
        BufferSlot::InputNormalized,
        BufferSlot::QkProjected,
        BufferSlot::ValueZProjected,
        BufferSlot::AProjected,
        BufferSlot::BProjected,
        BufferSlot::GdnAlpha,
        BufferSlot::GdnBeta,
        BufferSlot::GdnConvolved,
        BufferSlot::GdnRecurrent,
        BufferSlot::GdnNormalized,
        BufferSlot::AttentionQkNormalized,
        BufferSlot::AttentionContext,
        BufferSlot::MixerDelta,
        BufferSlot::PostMixerNormalized,
        BufferSlot::GateUp,
        BufferSlot::Swiglu,
        BufferSlot::FfnDelta,
        BufferSlot::FinalNormalized,
        BufferSlot::Logits,
        BufferSlot::MtpNormed,
        BufferSlot::MtpPacked,
        BufferSlot::GdnChunkControl,
        BufferSlot::TokenIds,
    ];

    /// The index of the slot in [`BufferSlot::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// The width in elements of one row of the slot, and the element, for `config`: the widest use any view makes
    /// of it. `None` for the input record, which is not rows of one width.
    pub fn row(self, config: &ModelConfig) -> Option<(u64, Element)> {
        let hidden = config.hidden_size as u64;
        let intermediate = config.intermediate_size as u64;
        let heads = config.linear_num_value_heads as u64;
        let attention_query = config.attention_query_width() as u64;
        let attention_key = (config.num_key_value_heads * config.attention_head_dim) as u64;
        let attention_qk = attention_query + attention_key;
        let gdn_value = config.gdn_value_width() as u64;
        Some(match self {
            BufferSlot::HiddenState
            | BufferSlot::MixerHidden
            | BufferSlot::FinalHiddenState
            | BufferSlot::InputNormalized
            | BufferSlot::MixerDelta
            | BufferSlot::PostMixerNormalized
            | BufferSlot::FfnDelta
            | BufferSlot::FinalNormalized
            | BufferSlot::MtpNormed => (hidden, Element::Bf16),
            // The GDN query and key rows, or the attention's: the wider.
            BufferSlot::QkProjected => ((config.gdn_query_key_width() as u64).max(attention_qk), Element::Bf16),
            // The GDN value and z rows, or the attention's gate and value rows: the wider.
            BufferSlot::ValueZProjected => ((2 * gdn_value).max(attention_query + attention_key), Element::Bf16),
            BufferSlot::AProjected | BufferSlot::BProjected | BufferSlot::GdnAlpha | BufferSlot::GdnBeta => {
                (heads, Element::Fp32)
            }
            BufferSlot::GdnConvolved => (config.gdn_convolution_channels() as u64, Element::Bf16),
            BufferSlot::GdnRecurrent | BufferSlot::GdnNormalized => (gdn_value, Element::Bf16),
            BufferSlot::AttentionQkNormalized => (attention_qk, Element::Bf16),
            BufferSlot::AttentionContext => (attention_query, Element::Bf16),
            BufferSlot::GateUp => (2 * intermediate, Element::Bf16),
            BufferSlot::Swiglu => (intermediate, Element::Bf16),
            BufferSlot::Logits => (config.vocab_size as u64, Element::Bf16),
            BufferSlot::MtpPacked => (2 * hidden, Element::Bf16),
            // One FP32 per 4 bytes of a control block's 3,328 per 16 rows.
            BufferSlot::GdnChunkControl => (heads * CONTROL_BLOCK_BYTES / u64::from(CHUNK_ROWS) / 4, Element::Fp32),
            BufferSlot::TokenIds => return None,
        })
    }
}

/// The rows a workspace holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspaceRows {
    /// Rows of every per-row slot: a prefill chunk's.
    pub rows: u64,
    /// Rows of the logits: the most any quantum scores (a verification's, never a whole chunk's).
    pub logits_rows: u64,
}

impl WorkspaceRows {
    /// Refuses a quantum of more rows than the workspace was sized for.
    pub fn check(&self, rows: u64) -> Result<(), WorkspaceError> {
        if rows > self.rows {
            return Err(WorkspaceError::TooManyRows {
                rows,
                capacity: self.rows,
            });
        }
        Ok(())
    }

    /// Refuses a quantum that scores more rows than the logits hold.
    pub fn check_logits(&self, rows: u64) -> Result<(), WorkspaceError> {
        if rows > self.logits_rows {
            return Err(WorkspaceError::TooManyLogitsRows {
                rows,
                capacity: self.logits_rows,
            });
        }
        Ok(())
    }
}

/// Bytes the input record of up to `rows` token ids and one start position holds: the ids, padded to 8 bytes, then
/// the position (`Workspace.inputByteSize`).
pub fn input_record_bytes(rows: u64) -> u64 {
    (rows * 4).div_ceil(8) * 8 + 8
}

/// Input records a workspace holds at least. A quantum admitted behind the one that runs uploads its record while that
/// one still reads its own, so consecutive quanta of a chain take the records in turn. A drafting sequence admits a
/// step's quanta together, one record each (`Workspace::allocate_with_records`).
pub const INPUT_RECORDS: u64 = 2;

/// The rows `slot` holds for a launch of `rows` rows (`logits_rows` for the logits): the control blocks are counted
/// on the 16-row grid, every other slot holds its rows as they are.
pub fn slot_rows(slot: BufferSlot, rows: u64, logits_rows: u64) -> u64 {
    match slot {
        BufferSlot::Logits => logits_rows,
        BufferSlot::GdnChunkControl => rows.div_ceil(u64::from(CHUNK_ROWS)) * u64::from(CHUNK_ROWS),
        _ => rows,
    }
}

/// Bytes of `slot` in a workspace of `rows`.
pub fn slot_bytes(config: &ModelConfig, slot: BufferSlot, rows: WorkspaceRows) -> u64 {
    match slot.row(config) {
        None => input_record_bytes(rows.rows),
        Some((width, element)) => slot_rows(slot, rows.rows, rows.logits_rows) * width * element.bytes(),
    }
}

/// The input records a workspace holds for a sequence that drafts `draft_depth` tokens a step (0: none): each quantum of
/// a step reads a record of its own, and at least [`INPUT_RECORDS`].
pub fn input_records(draft_depth: usize) -> u64 {
    (draft_depth as u64 + 1).max(INPUT_RECORDS)
}

/// The input records a workspace holds for `sequences` sequences that each draft `draft_depth` tokens a step: each
/// sequence has records of its own.
pub fn input_records_for(draft_depth: usize, sequences: usize) -> u64 {
    input_records(draft_depth) * sequences as u64
}

/// Bytes of the whole workspace for `rows` (without the expansion scratch): every slot once, and the input record
/// [`INPUT_RECORDS`] times.
pub fn workspace_bytes(config: &ModelConfig, rows: WorkspaceRows) -> u64 {
    workspace_bytes_with_records(config, rows, INPUT_RECORDS)
}

/// As [`workspace_bytes`] for a workspace of `records` input records ([`Workspace::allocate_with_records`](crate::workspace::Workspace::allocate_with_records)).
pub fn workspace_bytes_with_records(config: &ModelConfig, rows: WorkspaceRows, records: u64) -> u64 {
    let records = records.max(INPUT_RECORDS);
    BufferSlot::ALL
        .iter()
        .map(|slot| copies(*slot, records) * slot_bytes(config, *slot, rows))
        .sum()
}

/// How many times a workspace of `records` input records holds `slot`.
pub(crate) fn copies(slot: BufferSlot, records: u64) -> u64 {
    if slot == BufferSlot::TokenIds { records } else { 1 }
}

/// A quantum asked for more than the workspace was sized for.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum WorkspaceError {
    #[error("the quantum needs {rows} rows but the workspace was sized at load for {capacity}")]
    TooManyRows { rows: u64, capacity: u64 },
    #[error("the quantum needs {rows} logits rows but the workspace holds {capacity}")]
    TooManyLogitsRows { rows: u64, capacity: u64 },
}
