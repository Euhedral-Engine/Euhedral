//! The geometry of a sequence's device state that no model dimension enters: the KV page, the rows a verification and
//! a draft quantum run, and the split-KV decode scratch.

use euhedral_inference_settings::KvFormat;

/// Tokens in one KV page.
pub const PAGE_TOKENS: u64 = 256;

/// Rows `GdnState.speculative` allocates at least, however few are verified.
pub const MINIMUM_VERIFY_ROWS: u64 = 8;

/// Most rows of a draft quantum (MTP catch-up) that run on the decode row twins.
pub const DRAFT_TWIN_ROWS: u64 = 8;

/// Slots of the draft token buffer: the step's current token and up to 16 drafts.
pub const DRAFT_TOKEN_SLOTS: u64 = 17;

/// Bytes of the draft token buffer of a drafting sequence: one int32 per slot.
pub const DRAFT_TOKENS_BYTES: u64 = 4 * DRAFT_TOKEN_SLOTS;

/// Split areas of one decode row's attention scratch, and the floats of each (`AttentionStates`).
const DECODE_SPLITS: u64 = 64;
const DECODE_SPLIT_FLOATS: u64 = 258;

/// Bytes of one 256-value head row: NVFP4 packs 128 code bytes and 16 scale bytes, FP8 holds 256 code bytes and 16
/// scale bytes (one per 16 values), BF16 the 256 values as computed.
pub fn head_row_bytes(format: KvFormat) -> u64 {
    match format {
        KvFormat::Nvfp4 => 144,
        KvFormat::Fp8 => 272,
        KvFormat::Bf16 => 512,
    }
}

/// Bytes of one plane (K or V) of one page of `kv_width`-wide rows.
pub fn plane_page_bytes(kv_width: u64, format: KvFormat) -> u64 {
    PAGE_TOKENS * head_row_bytes(format) * (kv_width / 256)
}

/// Pages that hold `tokens` positions.
pub fn pages_for(tokens: u64) -> u64 {
    tokens.div_ceil(PAGE_TOKENS)
}

/// The peak Flash device KV bytes, including the page tables a retired reader may still own.
/// Tables grow in powers of two. Counting one of each size covers every simultaneously held generation.
pub fn flash_kv_device_bytes(layers: u64, width: u64, tokens: u64, format: KvFormat) -> Option<u64> {
    let pages = pages_for(tokens);
    if pages == 0 || layers == 0 {
        return Some(0);
    }
    let plane = PAGE_TOKENS
        .checked_mul(head_row_bytes(format))?
        .checked_mul(width / 256)?;
    let payload = pages.checked_mul(plane)?.checked_mul(2)?;
    let table_slots = pages.checked_next_power_of_two()?.checked_mul(2)?.checked_sub(1)?;
    let tables = table_slots.checked_mul(2 * size_of::<u64>() as u64)?;
    layers.checked_mul(payload.checked_add(tables)?)
}

/// Bytes of the split-KV decode scratch for `rows` rows of `query_heads` heads.
pub fn decode_scratch_bytes(query_heads: u64, rows: u64) -> u64 {
    query_heads * rows * DECODE_SPLITS * DECODE_SPLIT_FLOATS * 4
}

#[cfg(test)]
#[path = "../../tests/unit/residency/layout.rs"]
mod tests;
