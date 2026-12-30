use crate::{ExpertProjection, ExpertRecord};

use super::*;

fn write_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn fixture() -> (Vec<u8>, u64, u64, Vec<ExpertBank>) {
    let mut index = vec![0; CompactExpertIndex::INDEX_BYTES];
    let gate = 68_000;
    let down = 34_000;
    let projected = projected_bytes(gate, down).unwrap();
    let stride = STRIDES[0];
    assert!(projected <= stride);
    let body_bytes = stride * RECORDS as u64;
    let file_bytes = CompactExpertIndex::INDEX_BYTES as u64 + body_bytes;
    let source_bytes = 4096 + NATIVE_BYTES * RECORDS as u64;
    index[..MAGIC.len()].copy_from_slice(MAGIC);
    write_u64(&mut index, 8, file_bytes);
    write_u64(&mut index, 16, CompactExpertIndex::INDEX_BYTES as u64);
    write_u64(&mut index, 24, body_bytes);
    write_u64(&mut index, 32, source_bytes);
    let mut banks = Vec::with_capacity(BANKS);
    for layer in 0..BANKS {
        let mut records = Vec::with_capacity(EXPERTS);
        for expert in 0..EXPERTS {
            let key = layer * EXPERTS + expert;
            let offset = 4096 + key as u64 * NATIVE_BYTES;
            let crc32 = key as u32 + 1;
            records.push(ExpertRecord {
                offset,
                bytes: NATIVE_BYTES,
                crc32,
            });
            let directory = HEADER_BYTES + key * DIRECTORY_BYTES;
            let descriptor = HEADER_BYTES + RECORDS * DIRECTORY_BYTES + key * DESCRIPTOR_BYTES;
            write_u64(&mut index, directory, key as u64 * stride);
            write_u32(&mut index, directory + 8, projected as u32);
            write_u32(&mut index, directory + 12, key as u32);
            write_u32(&mut index, descriptor, gate);
            write_u32(&mut index, descriptor + 4, down);
            write_u32(&mut index, descriptor + 8, crc32);
            write_u32(&mut index, descriptor + 12, stride as u32);
            write_u64(&mut index, descriptor + 16, offset);
            write_u64(&mut index, descriptor + 24, NATIVE_BYTES);
        }
        let projections = [
            ("gate_up", [1024, 2048], 0, 1_179_652),
            ("down", [2048, 512], 1_179_904, 589_828),
        ]
        .map(|(name, shape, record_offset, bytes)| ExpertProjection {
            name: name.to_owned(),
            shape: shape.to_vec(),
            dtype: TensorDataType::Bf16,
            format: WeightFormat::Nvfp4,
            layout: WeightLayout::RowSplitK128V1,
            record_offset,
            bytes,
        })
        .to_vec();
        banks.push(
            ExpertBank::new(
                format!("text/layers/{layer}/moe/experts"),
                ComponentGroup::RoutedExpert,
                layer as i32,
                projections,
                records,
            )
            .unwrap(),
        );
    }
    (index, file_bytes, source_bytes, banks)
}

#[test]
fn the_companion_maps_every_source_expert_to_one_body_extent() {
    let (index, file_bytes, source_bytes, mut banks) = fixture();
    banks.reverse();
    let admitted = CompactExpertIndex::parse_banks(&index, file_bytes, source_bytes, &banks).unwrap();
    assert_eq!(admitted.records().len(), RECORDS);
    assert_eq!(admitted.pool_bytes(), [RECORDS as u64 * STRIDES[0], 0]);
    assert_eq!(admitted.records()[EXPERTS].offset, EXPERTS as u64 * STRIDES[0]);
}

#[test]
fn a_companion_cannot_name_a_different_source_record() {
    let (mut index, file_bytes, source_bytes, banks) = fixture();
    let descriptor = HEADER_BYTES + RECORDS * DIRECTORY_BYTES;
    write_u64(&mut index, descriptor + 16, 8192);
    let error = CompactExpertIndex::parse_banks(&index, file_bytes, source_bytes, &banks).unwrap_err();
    assert!(error.to_string().contains("record 0 does not match its source expert"));
}

#[test]
fn a_companion_cannot_overlap_two_experts_or_extend_beyond_the_file() {
    let (mut index, file_bytes, source_bytes, banks) = fixture();
    write_u64(&mut index, HEADER_BYTES + DIRECTORY_BYTES, 0);
    let error = CompactExpertIndex::parse_banks(&index, file_bytes, source_bytes, &banks).unwrap_err();
    assert!(error.to_string().contains("record 1 has a gap, overlap"));
    let error = CompactExpertIndex::parse_banks(&index, file_bytes - 1, source_bytes, &banks).unwrap_err();
    assert!(error.to_string().contains("header does not match"));
}

#[test]
fn unrepresentable_body_and_extent_fields_are_refused() {
    let (index, file_bytes, source_bytes, banks) = fixture();
    let descriptor = HEADER_BYTES + RECORDS * DIRECTORY_BYTES;
    let mut huge_body = index.clone();
    write_u64(&mut huge_body, 24, u64::MAX);
    assert!(CompactExpertIndex::parse_banks(&huge_body, file_bytes, source_bytes, &banks).is_err());

    let mut huge_offset = index.clone();
    write_u64(&mut huge_offset, HEADER_BYTES, u64::MAX & !(ALIGNMENT - 1));
    let refusal = CompactExpertIndex::parse_banks(&huge_offset, file_bytes, source_bytes, &banks).unwrap_err();
    assert!(refusal.to_string().contains("record 0 has a gap, overlap"));

    let mut huge_plane = index;
    write_u32(&mut huge_plane, descriptor, u32::MAX);
    let refusal = CompactExpertIndex::parse_banks(&huge_plane, file_bytes, source_bytes, &banks).unwrap_err();
    assert!(
        refusal
            .to_string()
            .contains("record 0 has an invalid scale plane length")
    );
}
