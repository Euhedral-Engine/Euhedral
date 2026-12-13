//! The key of a captured graph: everything its submissions bake in.
//!
//! A graph repeats the launches of one quantum, so it can serve another only when every launch parameter that is not
//! read from device memory is the same. The key holds the kind, rows, routes (row-exact and prompt), logits, selection, draft seed and token slots, the split counts of decode
//! attention, and a fingerprint of the workspace and the sequence's device allocations, each with its allocation's
//! identity, and the allocation serials of the page tables (a table the cache outgrew is
//! another allocation), the host pages the staging copies span, and the rows each GDN layer replays first.

use euhedral_hashing::hasher_api::hash_bytes_with_seed;
use euhedral_inference_cuda::AllocationId;
use euhedral_inference_cuda::launch::attention::{CacheFormat, decode_ctas, verify_splits};
use euhedral_inference_cuda::types::FUSED_ROWS;

use crate::plan::View;
use crate::stages::QuantumKind;
use crate::stages::sampling::SelectedRows;

/// Keys with the same value record and replay the same graph.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CaptureKey {
    pub view: View,
    pub kind: QuantumKind,
    pub rows: usize,
    /// The logits rows the quantum scores.
    pub logits: usize,
    /// Whether the quantum selects: its argmax and the copy of its keys are in the graph.
    pub selects: bool,
    /// Which logits rows the quantum copies to the host's readback (a sampling request's quantum, whose graph holds
    /// the copy and no argmax): the readback's allocation is among the `buffer_generations`.
    pub copies_rows: Option<SelectedRows>,
    pub seeds_draft: bool,
    /// The address of the rows that seed a draft quantum (a recursive draft's hidden).
    pub draft_seed: Option<u64>,
    /// The slot of the step's tokens the rows read their ids from.
    pub draft_read: Option<u8>,
    /// The slot a drafted token is passed on to, and the address of the head's row ids that map it.
    pub draft_write: Option<(u8, u64)>,
    pub writes_current_token: bool,
    /// The input record the quantum's ids and positions are read from: its launches bake the address.
    pub input_record: u8,
    /// The selection whose keys the quantum's token is read from, on the device: its launch bakes the address.
    pub token_from: Option<AllocationId>,
    /// Whether the quantum runs row-exact (a verification): the Linear stages take other routes.
    pub row_exact: bool,
    /// Whether the quantum's rows are prompt rows: attention, the linears, the norm and GDN take the routes that do
    /// not depend on the row count.
    pub prompt: bool,
    /// Whether the launches the catalog marks overlap their predecessors (programmatic dependent launch): a recording
    /// bakes the launch attribute.
    pub programmatic: bool,
    /// The split counts of decode attention and whether the fused verifier serves the rows ([`split_geometry`]).
    pub split_geometry: u64,
    /// Host pages the reserved rows of the base cache and the MTP cache reach: the sizes of the staging copies.
    pub reserved_host_pages: [u64; 2],
    /// The rows each GDN layer replays first, by layer, without the trailing layers that replay none.
    pub replay_rows: Vec<u32>,
    /// The allocation serial of every buffer the graph reads or writes: the workspace, the sequence's GDN state and
    /// attention scratch, the selection words, and the page tables.
    pub buffer_generations: Vec<AllocationId>,
}

impl CaptureKey {
    /// A 128-bit digest of every field of the key, for a cache that replays a hit without checking the body.
    ///
    /// The key is destructured without `..`, so a field added to it does not compile until it is hashed here. Each
    /// field is written at a fixed width, enums with a tag and options with a presence byte, and each variable-length
    /// part with its length first, so no two keys differ in their bytes without differing in the digest's input. The
    /// digest is built from two xxHash64 passes (`euhedral-hashing` has no 128-bit hash) over those bytes with two different
    /// fixed seeds, the first in the high half and the second in the low half. xxHash64 is fixed by value and does not depend on the
    /// process, the platform's endianness or the hasher's random state: it is stable across processes and runs. Equal
    /// keys give equal digests; distinct keys collide only by chance of a 128-bit hash.
    pub fn digest(&self) -> u128 {
        let CaptureKey {
            view,
            kind,
            rows,
            logits,
            selects,
            copies_rows,
            seeds_draft,
            draft_seed,
            draft_read,
            draft_write,
            writes_current_token,
            input_record,
            token_from,
            row_exact,
            prompt,
            programmatic,
            split_geometry,
            reserved_host_pages,
            replay_rows,
            buffer_generations,
        } = self;
        let mut bytes = Vec::with_capacity(160 + 4 * replay_rows.len() + 8 * buffer_generations.len());
        let (view_tag, view_rows) = match *view {
            View::PrefillChunk => (0u8, 0),
            View::Decode => (1, 0),
            View::Verify { rows } => (2, rows),
            View::Draft { rows } => (3, rows),
            View::CatchUp { rows } => (4, rows),
            View::Context { rows } => (5, rows),
            View::Block => (6, 0),
        };
        bytes.push(view_tag);
        bytes.extend_from_slice(&(view_rows as u64).to_le_bytes());
        bytes.push(match kind {
            QuantumKind::Prefill => 0,
            QuantumKind::Decode => 1,
            QuantumKind::Verify => 2,
            QuantumKind::Draft => 3,
            QuantumKind::Context => 4,
            QuantumKind::Block => 5,
        });
        bytes.extend_from_slice(&(*rows as u64).to_le_bytes());
        bytes.extend_from_slice(&(*logits as u64).to_le_bytes());
        bytes.push(u8::from(*selects));
        bytes.push(match copies_rows {
            None => 0,
            Some(SelectedRows::Last) => 1,
            Some(SelectedRows::Each) => 2,
        });
        bytes.push(u8::from(*seeds_draft));
        push_option(&mut bytes, draft_seed.map(u64::to_le_bytes));
        push_option(&mut bytes, draft_read.map(|slot| [slot]));
        match draft_write {
            Some((slot, address)) => {
                bytes.push(1);
                bytes.push(*slot);
                bytes.extend_from_slice(&address.to_le_bytes());
            }
            None => bytes.push(0),
        }
        bytes.push(u8::from(*writes_current_token));
        bytes.push(*input_record);
        push_option(&mut bytes, token_from.map(|id| id.0.to_le_bytes()));
        bytes.push(u8::from(*row_exact));
        bytes.push(u8::from(*prompt));
        bytes.push(u8::from(*programmatic));
        bytes.extend_from_slice(&split_geometry.to_le_bytes());
        for pages in reserved_host_pages {
            bytes.extend_from_slice(&pages.to_le_bytes());
        }
        bytes.extend_from_slice(&(replay_rows.len() as u64).to_le_bytes());
        for rows in replay_rows {
            bytes.extend_from_slice(&rows.to_le_bytes());
        }
        bytes.extend_from_slice(&(buffer_generations.len() as u64).to_le_bytes());
        for id in buffer_generations {
            bytes.extend_from_slice(&id.0.to_le_bytes());
        }
        let high = hash_bytes_with_seed(&bytes, HIGH_SEED);
        let low = hash_bytes_with_seed(&bytes, LOW_SEED);
        u128::from(high) << 64 | u128::from(low)
    }
}

/// The seeds of the two passes of [`CaptureKey::digest`].
const HIGH_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const LOW_SEED: u64 = 0xc2b2_ae3d_27d4_eb4f;

/// Writes an option as a presence byte and, when present, its bytes.
fn push_option<const N: usize>(bytes: &mut Vec<u8>, value: Option<[u8; N]>) {
    match value {
        Some(value) => {
            bytes.push(1);
            bytes.extend_from_slice(&value);
        }
        None => bytes.push(0),
    }
}

/// The fewest keys at which the fused verifier kernel serves `rows` rows under `table` (`kernels.fused-verify-from`);
/// `u32::MAX` is never.
fn fused_from(table: &[u32; FUSED_ROWS], rows: u64) -> u64 {
    match usize::try_from(rows).ok().and_then(|rows| table.get(rows)) {
        Some(&keys) if keys != u32::MAX => u64::from(keys),
        _ => u64::MAX,
    }
}

/// What the dispatch of decode attention bakes into its launches for a
/// quantum of `rows` rows at `start`, which attends over `start + 1` to `start + rows` keys, packed as
/// `fused << 16 | below << 8 | above`:
/// - the split counts: rows below 2048 keys split into 48-key spans, those from 2048 keys (query-head groups up to
///   8) into 32-key spans, at most 64 each and at most what one wave of `sm_count` multiprocessors holds over
///   `key_heads` ([`verify_splits`]);
/// - whether the fused verifier kernel runs for the rows from 2048 keys (two to eight rows whose mma tiles fit, and
///   whose last row reaches the keys from which the fused kernel is faster than the row twins), a different launch
///   from the row twin's.
///
/// `fused_from_keys` is the kernels' `fused-verify-from` table. Every other position-dependent value is read from the
/// input record.
pub fn split_geometry(
    start: u64,
    rows: u64,
    group: u64,
    key_heads: u64,
    format: CacheFormat,
    sm_count: u32,
    fused_from_keys: &[u32; FUSED_ROWS],
) -> u64 {
    let first = start + 1;
    let last = start + rows;
    let from: u64 = if group <= 8 { 2048 } else { u64::MAX };
    let below = if first < from {
        64.min(last.min(from - 1).div_ceil(48))
    } else {
        0
    };
    let tiles = (rows * group).div_ceil(8).max(2);
    let above = if last >= from {
        let keys = u32::try_from(last).unwrap_or(u32::MAX);
        let ctas = decode_ctas(format, sm_count);
        u64::from(verify_splits(keys, u32::try_from(key_heads).unwrap_or(u32::MAX), ctas))
    } else {
        0
    };
    let fused = rows > 1 && last >= from && tiles <= 6 && last >= fused_from(fused_from_keys, rows);
    u64::from(fused) << 16 | below << 8 | above
}

/// The split geometry a key names: [`split_geometry`] for a quantum whose attention reads keys of a cache, and 0 for one
/// with no such attention (the drafter's context and block, a model with no attention layers), whose launches bake no key
/// count, so its position must not re-key it.
pub fn keyed_split_geometry(
    format: Option<CacheFormat>,
    start: u64,
    rows: u64,
    group: u64,
    key_heads: u64,
    sm_count: u32,
    fused_from_keys: &[u32; FUSED_ROWS],
) -> u64 {
    if let Some(format) = format {
        split_geometry(start, rows, group, key_heads, format, sm_count, fused_from_keys)
    } else {
        0
    }
}

/// The rows each layer replays, without the trailing layers that replay none.
pub(crate) fn trimmed(replay: &[u32]) -> Vec<u32> {
    let keep = replay.iter().rposition(|rows| *rows > 0).map_or(0, |last| last + 1);
    replay[..keep].to_vec()
}

#[cfg(test)]
#[path = "../../tests/unit/quantum/capture_key.rs"]
mod tests;
