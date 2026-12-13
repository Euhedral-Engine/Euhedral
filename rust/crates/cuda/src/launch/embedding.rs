//! The embedding launches: plain functions from a shape to the launch that runs it. They refuse a tensor of the wrong
//! geometry and a grid past the limit.

use crate::DevicePtr;
use crate::kernel;
use crate::launch::catalog::{Arguments, KernelId, Launch};
use crate::types::PlanError;

const EMBEDDING: KernelId = kernel!("euhedral_q3_embedding");
const EMBEDDING_P2E2: KernelId = kernel!("euhedral_q3_p2e2_embedding");
const EMBEDDING_BF16: KernelId = kernel!("euhedral_bf16_embedding");

/// The grid limit of the Q3 and P2E2 embedding launches.
const MAX_GRID: u64 = 2_147_483_647;

/// The shape of `embed_q3` and `embed_q3_p2e2`.
#[derive(Clone, Copy, Debug)]
pub struct EmbedShape {
    pub token_ids: DevicePtr,
    pub embedding: DevicePtr,
    pub hidden: DevicePtr,
    pub token_count: u32,
    pub vocabulary_size: u32,
    pub hidden_size: u32,
    /// The byte size of the embedding tensor, checked against the size its geometry implies.
    pub embedding_bytes: u64,
}

/// The offset of the scale plane and the expected byte size, or
/// `None` when a product overflows 64 bits.
fn q3_geometry(vocabulary_size: u32, hidden_size: u32) -> Option<(u64, u64)> {
    let padded_hidden = u64::from(hidden_size).div_ceil(128) * 128;
    let groups_per_row = padded_hidden / 64;
    let group_count = u64::from(vocabulary_size).checked_mul(groups_per_row)?;
    let base_byte_size = group_count.checked_mul(24)?;
    let scale_byte_size = group_count.checked_mul(2)?;
    if base_byte_size > u64::MAX - 255 {
        return None;
    }
    let scale_offset = (base_byte_size + 255) & !255u64;
    if scale_offset > u64::MAX - scale_byte_size {
        return None;
    }
    Some((scale_offset, scale_offset + scale_byte_size))
}

/// One launch of `tokens * ceil(hidden / 64 / 4)` blocks of 128.
pub fn plan_embed_q3(shape: &EmbedShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    if s.token_ids.is_null()
        || s.embedding.is_null()
        || s.hidden.is_null()
        || s.token_count == 0
        || s.vocabulary_size == 0
        || s.hidden_size == 0
        || !s.hidden_size.is_multiple_of(64)
    {
        return Err(PlanError::InvalidArgument);
    }
    let Some((scale_offset, expected_bytes)) = q3_geometry(s.vocabulary_size, s.hidden_size) else {
        return Err(PlanError::SizeOverflow);
    };
    if s.embedding_bytes != expected_bytes {
        return Err(PlanError::FormatMismatch);
    }
    let groups_per_token = u64::from(s.hidden_size) / 64;
    let groups_per_block = groups_per_token.div_ceil(4);
    let grid_size = u64::from(s.token_count) * groups_per_block;
    if grid_size == 0 || grid_size > MAX_GRID {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.token_ids)
        .pointer(s.embedding)
        .pointer(s.hidden)
        .u32(s.token_count)
        .u32(s.vocabulary_size)
        .u32(s.hidden_size)
        .u64(scale_offset);
    sink(Launch::new(EMBEDDING, [grid_size as u32, 1, 1], [128, 1, 1], 0, args));
    Ok(())
}

/// The P2E2 tensor slice.
const P2E2_SLICE: u32 = 1024;
/// The padding words behind a P2E2 payload.
const P2E2_PAD_WORDS: u64 = 80;

pub(crate) const fn align256(value: u64) -> u64 {
    (value + 255) & !255u64
}

/// A byte size is valid between an empty and a full payload.
pub(crate) fn p2e2_geometry(rows: u32, in_features: u32, byte_size: u64) -> Result<(), PlanError> {
    if rows == 0 || in_features == 0 {
        return Err(PlanError::InvalidArgument);
    }
    if !in_features.is_multiple_of(P2E2_SLICE) {
        return Err(PlanError::FormatMismatch);
    }
    let codes = u64::from(rows) * u64::from(in_features);
    let base = align256(codes / 4);
    let scale = align256(base + 4 * u64::from(rows));
    let payload = align256(scale + codes / 32);
    let pad = 4 * P2E2_PAD_WORDS;
    let full = payload + 4 * codes.div_ceil(16) + pad;
    if byte_size < payload + pad || byte_size > full || !(byte_size - payload).is_multiple_of(4) {
        return Err(PlanError::FormatMismatch);
    }
    Ok(())
}

/// One launch of `ceil(tokens / 4)` blocks of 128.
pub fn plan_embed_q3_p2e2(shape: &EmbedShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    if s.token_ids.is_null()
        || s.embedding.is_null()
        || s.hidden.is_null()
        || s.token_count == 0
        || s.vocabulary_size == 0
        || s.hidden_size == 0
        || s.hidden.get() & 15 != 0
        || s.embedding.get() & 15 != 0
    {
        return Err(PlanError::InvalidArgument);
    }
    p2e2_geometry(s.vocabulary_size, s.hidden_size, s.embedding_bytes)?;
    let grid_size = u64::from(s.token_count).div_ceil(4);
    if grid_size > MAX_GRID {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.token_ids)
        .pointer(s.embedding)
        .pointer(s.hidden)
        .u32(s.token_count)
        .u32(s.vocabulary_size)
        .u32(s.hidden_size);
    sink(Launch::new(
        EMBEDDING_P2E2,
        [grid_size as u32, 1, 1],
        [128, 1, 1],
        0,
        args,
    ));
    Ok(())
}

/// One launch of one block of 128 a token, copying 16 bytes a thread and
/// step. The table and the output are 16-byte aligned and the width a multiple of 8.
pub fn plan_embed_bf16(shape: &EmbedShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    if s.token_ids.is_null()
        || s.embedding.is_null()
        || s.hidden.is_null()
        || s.token_count == 0
        || s.vocabulary_size == 0
        || s.hidden_size == 0
        || !s.hidden_size.is_multiple_of(8)
        || s.embedding.get() & 15 != 0
        || s.hidden.get() & 15 != 0
    {
        return Err(PlanError::InvalidArgument);
    }
    // Two bytes a value: at most 2^32 * 2^32 * 2, which fits 64 bits.
    let expected_bytes = u64::from(s.vocabulary_size) * 2 * u64::from(s.hidden_size);
    if s.embedding_bytes != expected_bytes {
        return Err(PlanError::FormatMismatch);
    }
    let args = Arguments::new()
        .pointer(s.token_ids)
        .pointer(s.embedding)
        .pointer(s.hidden)
        .u32(s.token_count)
        .u32(s.vocabulary_size)
        .u32(s.hidden_size);
    sink(Launch::new(EMBEDDING_BF16, [s.token_count, 1, 1], [128, 1, 1], 0, args));
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/launch/embedding.rs"]
mod tests;
