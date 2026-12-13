use super::seed_offset;

#[test]
fn the_seed_row_of_a_checkpoint_is_the_last_row_of_its_chunk() {
    // A chunk of 512 rows of 5120-byte hidden rows ends at row 511 of the seed rows, not at row 0.
    assert_eq!(seed_offset(511, 5120, 0), 511 * 5120);
    assert_eq!(seed_offset(0, 5120, 0), 0);
    // A copy that starts inside the row stays inside it.
    assert_eq!(seed_offset(3, 5120, 16), 3 * 5120 + 16);
}
