//! The row-split NVFP4 geometry: rows of K values, K padded to a multiple of 128; the code plane,
//! the scale plane at the next 256 bytes, the trailer at the next 256 bytes after it.

use euhedral_inference_edrl::WeightLayout;

const PLANE_ALIGNMENT: u64 = 256;
const K_ALIGNMENT: u64 = 128;
/// Values per block scale.
pub const BLOCK: u64 = 16;
/// Entries of an SD4 tensor's scale table.
pub const TABLE: u64 = 16;

fn align(value: u64) -> u64 {
    value.div_ceil(PLANE_ALIGNMENT) * PLANE_ALIGNMENT
}

/// `k` padded to a multiple of 128.
pub fn padded_k(k: u64) -> u64 {
    k.div_ceil(K_ALIGNMENT) * K_ALIGNMENT
}

fn sd4(layout: WeightLayout) -> Option<bool> {
    match layout {
        WeightLayout::RowSplitK128V1 => Some(false),
        WeightLayout::RowSplitK128Sd4V1 => Some(true),
        _ => None,
    }
}

/// Bytes of the code plane per row.
pub fn row_code_bytes(k: u64) -> u64 {
    padded_k(k) / 2
}

/// Bytes of the scale plane per row: one per block, or (SD4) one per two blocks.
pub fn row_scale_bytes(k: u64, layout: WeightLayout) -> Option<u64> {
    Some(padded_k(k) / if sd4(layout)? { 2 * BLOCK } else { BLOCK })
}

/// Where the scale plane starts.
pub fn scale_offset(rows: u64, k: u64) -> u64 {
    align(rows * padded_k(k) / 2)
}

/// Where the trailer starts: the global scale, or (SD4) the scale table followed by the global scale.
pub fn trailer_offset(rows: u64, k: u64, layout: WeightLayout) -> Option<u64> {
    Some(align(scale_offset(rows, k) + rows * row_scale_bytes(k, layout)?))
}

/// Bytes of the trailer.
pub fn trailer_bytes(layout: WeightLayout) -> Option<u64> {
    Some(if sd4(layout)? { TABLE } else { 0 } + 4)
}

/// Bytes of a tensor of `rows` rows of `k` values.
pub fn byte_size(rows: u64, k: u64, layout: WeightLayout) -> Option<u64> {
    Some(trailer_offset(rows, k, layout)? + trailer_bytes(layout)?)
}
