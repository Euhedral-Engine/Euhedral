use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use euhedral_inference_edrl::{EdrlError, FlashArtifact};
use euhedral_inference_model::flash_config::FlashModelConfig;
use euhedral_inference_model::residency::flash::{FlashPlanInputs, plan_flash};
use euhedral_inference_settings::{Auto, ByteSize, MemorySettings};

use super::*;

const BASE: u64 = 0x1_0000_0000;
const EXTENT: u64 = RECORDS as u64 * RECORD_BYTES;

#[test]
fn bank_encodes_the_logical_address_and_the_inverse_of_permuted_slots_only_when_complete() {
    let mut map = StaticSlotMap::new(BASE, EXTENT).unwrap();
    let mut bytes = vec![0; UPLOAD_BYTES];
    assert!(map.encode(&mut bytes).is_err());
    for key in 0..RECORDS {
        let slot = RECORDS - 1 - key;
        map.record(key, BASE + slot as u64 * RECORD_BYTES, RECORD_BYTES)
            .unwrap();
    }
    map.encode(&mut bytes).unwrap();
    for key in 0..RECORDS {
        let slot = RECORDS - 1 - key;
        let address = u64::from_le_bytes(bytes[key * 8..key * 8 + 8].try_into().unwrap());
        let inverse = u32::from_le_bytes(
            bytes[ADDRESS_BYTES + slot * 4..ADDRESS_BYTES + slot * 4 + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(address, BASE + slot as u64 * RECORD_BYTES);
        assert_eq!(inverse, key as u32);
    }
}

#[test]
fn bank_refuses_aliases_empty_extents_unaligned_slots_and_wrapping_arenas() {
    assert!(StaticSlotMap::new(u64::MAX - 255, EXTENT).is_err());
    let mut map = StaticSlotMap::new(BASE, EXTENT).unwrap();
    assert!(map.record(0, BASE, 0).is_err());
    assert!(map.record(0, BASE + 256, RECORD_BYTES).is_err());
    assert!(map.record(0, BASE + EXTENT, RECORD_BYTES).is_err());
    map.record(0, BASE, RECORD_BYTES).unwrap();
    assert!(map.record(0, BASE + RECORD_BYTES, RECORD_BYTES).is_err());
    assert!(map.record(1, BASE, RECORD_BYTES).is_err());
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "a host fixture reads only the artifact metadata ranges"
)]
fn real_qwen4_static_admission_preserves_the_same_full_target_and_refuses_a_byte_short() {
    let Some(path) = test_support::require_property("euhedral.qwen4-moe.artifact") else {
        return;
    };
    let mut file = File::open(path).unwrap();
    let artifact = FlashArtifact::open(file.metadata().unwrap().len(), |range| {
        let mut bytes = vec![0; (range.end - range.start) as usize];
        file.seek(SeekFrom::Start(range.start))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(|error| EdrlError::Invalid {
                what: error.to_string(),
            })?;
        Ok(bytes)
    })
    .unwrap();
    let config = artifact.config();
    let dimensions = FlashModelConfig::from_flash(config).unwrap();
    let tables = artifact.tables();
    let mut memory = MemorySettings {
        gpu_limit: Auto::Value(ByteSize::gib(25)),
        host_limit: Auto::Value(ByteSize::gib(12)),
        gpu_reserve: ByteSize::mib(700),
        ..MemorySettings::default()
    };
    let inputs = FlashPlanInputs {
        device_free: 32 << 30,
        host: HostBudget::stated(12 << 30),
        max_context_tokens: 32768,
        kv_format: KvFormat::Fp8,
        mode: FlashMode::TEXT,
    };
    let target = plan_flash(&dimensions, tables.tensors(), tables.banks(), &memory, inputs).unwrap();
    let choose = |graph, target: &FlashPlan| {
        StaticBankPlan::choose(
            Qwen4ExpertRouting::DeviceIfResident,
            graph,
            config,
            tables.banks(),
            target,
            &inputs.host,
            8,
        )
    };
    assert_eq!(choose(false, &target), StaticChoice::Host(HostReason::GraphUnavailable));
    let StaticChoice::Device(qualified) = choose(true, &target) else {
        panic!("25 GiB holds the full bank")
    };
    assert_eq!(qualified.expert(0).unwrap().expert, 0);
    let mut boundary = target.clone();
    boundary.device.slack = qualified.charge().device;
    assert!(matches!(choose(true, &boundary), StaticChoice::Device(_)));
    boundary.device.slack -= 1;
    assert_eq!(choose(true, &boundary), StaticChoice::Host(HostReason::Budget));
    memory.gpu_limit = Auto::Value(ByteSize::gib(20));
    let partial = plan_flash(&dimensions, tables.tensors(), tables.banks(), &memory, inputs).unwrap();
    assert_eq!(choose(true, &partial), StaticChoice::Host(HostReason::PartialBank));
}
