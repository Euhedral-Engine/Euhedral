//! A quantum's input record: what its rows need on the device that is not in the workspace's other slots.
//!
//! The record is one upload ahead of the quantum's first launch: its token ids as 32-bit values, padded to 8 bytes,
//! then its start position as a 64-bit value (`Workspace.inputByteSize`, `Workspace.writeInput`). RoPE, the KV append
//! and every decode attention kernel read the position from the record, so a decode quantum's launch parameters do
//! not change with its position and its graph can be replayed.

use euhedral_inference_model::workspace_layout::input_record_bytes;

/// The bytes of the record of `ids` and `start_position`, in the device's (native) byte order.
pub fn encode(ids: &[u32], start_position: u64) -> Vec<u8> {
    let mut bytes = vec![0u8; input_record_bytes(ids.len() as u64) as usize];
    for (index, id) in ids.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&id.to_ne_bytes());
    }
    let position = bytes.len() - 8;
    bytes[position..].copy_from_slice(&start_position.to_ne_bytes());
    bytes
}

/// The bytes of the record of `ids` with one start position per segment of a batch: the ids, padded to 8 bytes, then
/// the positions in segment order. One position is the record of [`encode`].
pub fn encode_positions(ids: &[u32], positions: &[u64]) -> Vec<u8> {
    let ids_bytes = (ids.len() * 4).div_ceil(8) * 8;
    let mut bytes = vec![0u8; ids_bytes + 8 * positions.len()];
    for (index, id) in ids.iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&id.to_ne_bytes());
    }
    for (index, position) in positions.iter().enumerate() {
        let at = ids_bytes + 8 * index;
        bytes[at..at + 8].copy_from_slice(&position.to_ne_bytes());
    }
    bytes
}

/// Writes the record into `out`, which must be at least [`input_record_bytes`] long; the padding is zero.
pub fn encode_into(ids: &[u32], start_position: u64, out: &mut [u8]) {
    let record = encode(ids, start_position);
    out[..record.len()].copy_from_slice(&record);
}

#[cfg(test)]
#[path = "../../tests/unit/quantum/input_record.rs"]
mod tests;
