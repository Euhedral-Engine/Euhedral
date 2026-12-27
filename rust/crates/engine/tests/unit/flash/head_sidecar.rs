use std::slice::from_ref;

use super::*;
use crate::residency::loader::{Check, check_piece};

fn planar() -> Vec<u8> {
    let mut data = vec![0; HEAD_PIECE_BYTES];
    data.extend_from_slice(&1.0_f32.to_le_bytes());
    data
}

#[test]
fn every_upload_piece_must_match_the_bytes_that_passed_preflight() {
    let mut bytes = planar();
    let Scan { hashes, .. } = scan(&bytes[..], HEAD_PIECE_BYTES as u64, bytes.len() as u64).unwrap();
    assert_eq!(hashes.len(), 2);
    check_piece(Check::HeadSha256(hashes[0]), &bytes[..HEAD_PIECE_BYTES]).unwrap();
    check_piece(Check::HeadSha256(hashes[1]), &bytes[HEAD_PIECE_BYTES..]).unwrap();
    bytes[5] = 3;
    assert!(check_piece(Check::HeadSha256(hashes[0]), &bytes[..HEAD_PIECE_BYTES]).is_err());
    bytes[HEAD_PIECE_BYTES..].copy_from_slice(&2.0_f32.to_le_bytes());
    assert!(check_piece(Check::HeadSha256(hashes[1]), &bytes[HEAD_PIECE_BYTES..]).is_err());
}

#[test]
fn malformed_codes_scales_and_extents_are_refused_before_admission() {
    let good = planar();
    let end = good.len() as u64;
    assert!(scan(&good[..good.len() - 1], HEAD_PIECE_BYTES as u64, end).is_err());
    assert!(scan(&good[..], HEAD_PIECE_BYTES as u64, end - 4).is_err());
    assert!(scan(&good[..], HEAD_PIECE_BYTES as u64 - 1, end).is_err());
    let mut bad = good;
    bad[42] = 128;
    assert!(scan(&bad[..], HEAD_PIECE_BYTES as u64, end).is_err());
    bad[42] = 0;
    for scale in [f32::NAN, f32::INFINITY, 0.0, -1.0] {
        bad[HEAD_PIECE_BYTES..].copy_from_slice(&scale.to_le_bytes());
        assert!(scan(&bad[..], HEAD_PIECE_BYTES as u64, end).is_err());
    }
}

#[test]
fn the_reopened_upload_file_must_hold_exactly_the_planar_head() {
    assert!(verify_extent(INT8_HEAD_BYTES).is_ok());
    assert!(verify_extent(INT8_HEAD_BYTES - 1).is_err());
    assert!(verify_extent(INT8_HEAD_BYTES + 1).is_err());
}

#[test]
fn a_pack_is_bound_to_the_exact_bf16_source_descriptor() {
    let binding = HeadSidecar {
        path: PathBuf::from("test-head.int8"),
        hashes: Box::new([]),
    };
    let mut head = FlashTensor {
        name: "text/output_head".into(),
        shape: vec![248_320, 2048],
        dtype: TensorDataType::Bf16,
        format: WeightFormat::Bf16,
        layout: WeightLayout::ContiguousLeV1,
        group: ComponentGroup::OutputHead,
        offset: 0,
        bytes: CODE_BYTES * 2,
        crc32: 2_238_813_732,
    };
    binding.check_source(from_ref(&head)).unwrap();
    assert!(binding.check_source(&[head.clone(), head.clone()]).is_err());
    head.crc32 ^= 1;
    assert!(binding.check_source(&[head]).is_err());
}
