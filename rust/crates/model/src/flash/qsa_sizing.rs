//! The bytes the indexer of a sparse-attention layer keeps of a sequence.

/// The bytes a layer's indexer keeps of a sequence of `tokens` positions with blocks of `ratio` tokens and keys of
/// `key_bytes` bytes: one key per complete block (at least one), and the two raw tails of up to `ratio - 1` keys.
/// `None` when `ratio` is 0 or the size overflows 64 bits.
pub fn indexer_layer_bytes(tokens: u64, ratio: u64, key_bytes: u64) -> Option<u64> {
    let blocks = tokens.checked_div(ratio)?.max(1);
    let tails = 2u64.checked_mul(ratio - 1)?;
    blocks.checked_add(tails)?.checked_mul(key_bytes)
}

#[cfg(test)]
#[path = "../../tests/unit/flash/qsa_sizing.rs"]
mod tests;
