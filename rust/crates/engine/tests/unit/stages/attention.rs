use super::*;

#[test]
fn the_rotary_dimension_rounds_like_java() {
    assert_eq!(rotary_dim(256, 0.25), 64);
    assert_eq!(rotary_dim(256, 0.5), 128);
    assert_eq!(rotary_dim(10, 0.25), 3);
    assert_eq!(rotary_dim(6, 0.25), 2);
}

#[test]
fn decode_scratch_serves_decode_verification_and_small_drafts() {
    assert!(takes_decode_scratch(QuantumKind::Decode, 1));
    assert!(takes_decode_scratch(QuantumKind::Prefill, 1));
    assert!(takes_decode_scratch(QuantumKind::Verify, 5));
    assert!(takes_decode_scratch(QuantumKind::Draft, 8));
    assert!(!takes_decode_scratch(QuantumKind::Draft, 9));
    assert!(!takes_decode_scratch(QuantumKind::Prefill, 8));
    assert!(!takes_decode_scratch(QuantumKind::Decode, 2));
}
