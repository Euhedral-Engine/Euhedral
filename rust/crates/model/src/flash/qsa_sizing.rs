//! The bytes the indexer of a sparse-attention layer keeps of a sequence.

/// The bytes a layer's indexer keeps of a sequence of `tokens` positions with blocks of `ratio` tokens and keys of
/// `key_bytes` bytes: one key per complete block (at least one), and the two raw tails of up to `ratio - 1` keys.
/// `None` when the size overflows 64 bits. `ratio` must be at least 1.
pub fn indexer_layer_bytes(tokens: u64, ratio: u64, key_bytes: u64) -> Option<u64> {
    let blocks = (tokens / ratio).max(1);
    let tails = 2 * (ratio - 1);
    blocks.checked_add(tails)?.checked_mul(key_bytes)
}

#[cfg(test)]
#[path = "../../tests/unit/flash/qsa_sizing.rs"]
mod tests;
