//! The ordinals of the format enums read back as their variants.

use super::{TensorDataType, WeightFormat, WeightLayout, trellis_logical};

#[test]
fn every_ordinal_reads_back_as_its_variant() {
    for ordinal in 0..7 {
        assert_eq!(TensorDataType::from_ordinal(ordinal).unwrap().ordinal(), ordinal);
    }
    for ordinal in 0..9 {
        assert_eq!(WeightFormat::from_ordinal(ordinal).unwrap().ordinal(), ordinal);
    }
    for ordinal in 0..6 {
        assert_eq!(WeightLayout::from_ordinal(ordinal).unwrap().ordinal(), ordinal);
    }
    assert!(TensorDataType::from_ordinal(7).is_err());
    assert!(WeightFormat::from_ordinal(9).is_err());
    assert!(WeightLayout::from_ordinal(6).is_err());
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
