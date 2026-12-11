//! The ordinals of the format enums read back as their variants.

use super::{TensorDataType, WeightFormat, WeightLayout};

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
