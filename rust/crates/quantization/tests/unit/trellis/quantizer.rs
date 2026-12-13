use super::*;

#[test]
fn a_shape_off_the_tile_multiple_is_refused() {
    let rate = Rate::new(3.0).unwrap();
    for (n, k) in [(0, 128), (128, 0), (130, 128), (128, 136)] {
        assert!(matches!(
            Shape::new(n, k, rate, TrellisSettings::default()),
            Err(QuantizeError::Request(_))
        ));
    }
}

#[test]
fn the_candidate_rounds_fit_the_buffers_sized_for_them() {
    let shape = Shape::new(256, 384, Rate::new(2.5).unwrap(), TrellisSettings::default()).unwrap();
    let per = |stride: usize| shape.samples.div_ceil(stride);
    assert!(COARSE * per(COARSE_STRIDE as usize) <= shape.candidate_tiles);
    assert!(FINE * per(1) <= shape.candidate_tiles);
}

#[test]
fn a_smaller_scratch_changes_the_chunking_not_the_buffer_a_chunk_needs() {
    let rate = Rate::new(2.0).unwrap();
    let small = TrellisSettings {
        viterbi_scratch_bytes: rate.scratch_bytes(3),
    };
    let shape = Shape::new(256, 256, rate, small).unwrap();
    assert_eq!(shape.scratch_tiles, 3);
    assert_eq!(Sizes::of(&shape, true).viterbi, rate.scratch_bytes(3));
}
