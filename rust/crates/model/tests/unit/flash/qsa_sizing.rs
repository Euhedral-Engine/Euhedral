use super::*;

#[test]
fn the_indexer_keeps_one_key_per_complete_block_at_least_one_and_two_tails() {
    // Blocks of 4 tokens, keys of 256 bytes: 10 tokens complete 2 blocks, the tails hold 2 x 3 keys.
    assert_eq!(indexer_layer_bytes(10, 4, 256), Some((2 + 6) * 256));
    assert_eq!(indexer_layer_bytes(1, 4, 256), Some((1 + 6) * 256));
    assert_eq!(indexer_layer_bytes(2048, 4, 256), Some((512 + 6) * 256));
}

#[test]
fn a_zero_ratio_is_refused_not_a_division_by_zero() {
    assert_eq!(indexer_layer_bytes(10, 0, 256), None);
}

#[test]
fn a_size_that_overflows_is_none() {
    assert_eq!(indexer_layer_bytes(u64::MAX, 1, u64::MAX), None);
}
