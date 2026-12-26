//! The ordinals of the format enums read back as their variants.

use super::{TensorDataType, WeightFormat, WeightLayout, trellis_logical};

#[test]
fn every_ordinal_reads_back_as_its_variant() {
    for ordinal in 0..7 {
        assert_eq!(TensorDataType::from_ordinal(ordinal).unwrap().ordinal(), ordinal);
    }
    for (ordinal, format) in [
        (0, WeightFormat::Bf16),
        (1, WeightFormat::Fp16),
        (2, WeightFormat::Fp32),
        (3, WeightFormat::I32),
        (4, WeightFormat::Q3G64Fp16),
        (5, WeightFormat::Q4G64Fp16),
        (6, WeightFormat::Q5G64Fp16),
        (7, WeightFormat::Nvfp4),
        (8, WeightFormat::Trellis),
        (9, WeightFormat::Fp8E4m3),
    ] {
        assert_eq!(WeightFormat::from_ordinal(ordinal).unwrap(), format);
        assert_eq!(format.ordinal(), ordinal);
    }
    for (ordinal, layout) in [
        (0, WeightLayout::ContiguousLeV1),
        (1, WeightLayout::RowSplitK128V1),
        (2, WeightLayout::RowSplitP2e2V1),
        (3, WeightLayout::RowSplitK128Sd4V1),
        (4, WeightLayout::RowInterleavedNvfp4V1),
        (5, WeightLayout::TrellisTile16V1),
        (6, WeightLayout::Fp8SharedScaleV1),
    ] {
        assert_eq!(WeightLayout::from_ordinal(ordinal).unwrap(), layout);
        assert_eq!(layout.ordinal(), ordinal);
    }
    assert!(TensorDataType::from_ordinal(7).is_err());
    assert!(WeightFormat::from_ordinal(10).is_err());
    assert!(WeightLayout::from_ordinal(7).is_err());
}

#[test]
fn a_trellis_shape_reads_as_its_logical_n_and_k() {
    assert_eq!(trellis_logical(&[8, 4, 48]), Some((64, 128)));
}

#[test]
fn a_trellis_shape_with_a_zero_dimension_or_the_wrong_rank_has_no_logical_shape() {
    assert_eq!(trellis_logical(&[0, 4, 48]), None);
    assert_eq!(trellis_logical(&[8, 0, 48]), None);
    assert_eq!(trellis_logical(&[8, 4, 0]), None);
    assert_eq!(trellis_logical(&[8, 4]), None);
}

#[test]
fn a_trellis_shape_whose_logical_size_overflows_has_no_logical_shape() {
    assert_eq!(trellis_logical(&[u64::MAX, 4, 48]), None);
    assert_eq!(trellis_logical(&[8, u64::MAX, 48]), None);
}
