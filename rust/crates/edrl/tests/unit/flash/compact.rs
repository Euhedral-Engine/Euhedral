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

#[test]
fn public_encoding_round_trips_interleaved_short_and_long_expert_records() {
    use crate::flash::header::{ARCHITECTURE_QWEN4_MOE, FlashHeader};
    use crate::flash::tables::encode_flash_tables;
    use crate::tiny_flash::{TOKENIZER, TinyFlash, tiny_config};
    use crate::{FlashLayerType, Qwen4MoeStorage, TokenizerSection};

    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.text.num_layers = BANKS as u32;
    config.text.layer_types = (0..BANKS)
        .map(|layer| {
            if layer & 3 == 3 {
                FlashLayerType::SparseAttention
            } else {
                FlashLayerType::GatedDeltaNet
            }
        })
        .collect();
    config.attention.full_attention_interval = 4;
    config.moe.num_experts = EXPERTS as u32;
    config.moe.experts_per_token = 8;
    config.moe.intermediate_size = 512;
    config.mtp.layer_types = vec![FlashLayerType::SparseAttention];
    config.qwen4_moe = Some(Qwen4MoeStorage {
        source_revision: "0123456789abcdef0123456789abcdef01234567".into(),
        draft_bf16: true,
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; BANKS],
        ple_scale_bits: 1.0f32.to_bits(),
    });

    // Only the real format's header, metadata, table and tokenizer are needed for index admission.
    let mut fixture = TinyFlash::new(config);
    let mut offset = fixture.banks[0].records()[0].offset.next_multiple_of(ALIGNMENT);
    for bank in &mut fixture.banks {
        let records = bank
            .records()
            .iter()
            .map(|record| {
                let result = ExpertRecord {
                    offset,
                    bytes: NATIVE_BYTES,
                    crc32: record.crc32,
                };
                offset += NATIVE_BYTES;
                result
            })
            .collect();
        *bank = ExpertBank::new(
            bank.name(),
            bank.group(),
            bank.layer(),
            bank.projections().to_vec(),
            records,
        )
        .unwrap();
    }
    fixture.content_end = offset;
    let metadata = fixture.metadata.encode().unwrap();
    let tables = encode_flash_tables(&fixture.tensors, &fixture.banks).unwrap();
    let mut header = FlashHeader::new(
        metadata.len() as u64,
        tables.len() as u64,
        fixture.data_offset,
        fixture.content_end,
    )
    .unwrap()
    .encode();
    header[8..12].copy_from_slice(&ARCHITECTURE_QWEN4_MOE.to_be_bytes());
    let artifact = FlashArtifact::parse(
        FlashHeader::parse(&header).unwrap(),
        &metadata,
        &tables,
        Some(TokenizerSection::from_texts(&TOKENIZER).unwrap()),
    )
    .unwrap();

    let lengths: Vec<_> = (0..RECORDS)
        .map(|key| {
            if key & 1 == 0 {
                [68_000, 34_000]
            } else {
                [90_000, 36_000]
            }
        })
        .collect();
    let (mut bytes, encoded) = CompactExpertIndex::encode(&artifact, &lengths).unwrap();
    let pools = STRIDES.map(|stride| stride * (RECORDS as u64 / 2));
    let total = CompactExpertIndex::INDEX_BYTES as u64 + pools.iter().sum::<u64>();
    let reparsed = CompactExpertIndex::parse(&bytes, total, &artifact).unwrap();
    assert_eq!(reparsed.records(), encoded.records());
    assert_eq!(reparsed.pool_bytes(), pools);
    for (key, record) in reparsed.records().iter().enumerate() {
        let pool = key & 1;
        let local = (key / 2) as u64 * STRIDES[pool];
        assert_eq!(record.offset, local + if pool == 1 { pools[0] } else { 0 });
        assert_eq!([record.gate_up_scale_bytes, record.down_scale_bytes], lengths[key]);
    }

    write_u64(&mut bytes, HEADER_BYTES + DIRECTORY_BYTES, pools[0] - ALIGNMENT);
    assert!(
        CompactExpertIndex::parse(&bytes, total, &artifact)
            .unwrap_err()
            .to_string()
            .contains("record 1 has a gap, overlap")
    );
}
