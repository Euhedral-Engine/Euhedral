use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use euhedral_inference_edrl::tiny_flash::{TinyFlash, tiny_config};
use euhedral_inference_edrl::{EdrlError, FlashArtifact, FlashLayerType, Qwen4MoeStorage};
use euhedral_inference_model::residency::budget::HostBudget;
use euhedral_inference_settings::{Auto, ByteSize};

use super::*;
use crate::flash::load::FixedLayout;

const GIB: u64 = 1 << 30;

fn fixture() -> TinyFlash {
    let mut config = tiny_config();
    config.qwen4_moe = Some(Qwen4MoeStorage {
        source_revision: "synthetic-fixture".into(),
        draft_bf16: true,
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; 2],
        ple_scale_bits: 1.0f32.to_bits(),
    });
    config.text.max_position_embeddings = 32768;
    config.attention.head_dim = 256;
    config.qsa.indexer_budget = 2048;
    config.qsa.compress_ratio = 4;
    config.qsa.head_dim = 128;
    config.qsa.num_heads = 4;
    config.gdn.key_head_dim = 128;
    config.gdn.value_head_dim = 128;
    config.hyper_connection.lowrank = 8;
    config.mtp.layer_types = vec![FlashLayerType::SparseAttention];
    TinyFlash::new(config)
}

fn inputs() -> (MemorySettings, FlashPlanInputs) {
    (
        MemorySettings {
            gpu_limit: Auto::Value(ByteSize::gib(20)),
            host_limit: Auto::Value(ByteSize::gib(12)),
            gpu_reserve: ByteSize::mib(700),
            ..MemorySettings::default()
        },
        FlashPlanInputs {
            device_free: 32 * GIB,
            host: HostBudget::stated(12 * GIB),
            max_context_tokens: 32768,
            kv_format: KvFormat::Fp8,
            mode: FlashMode::TEXT,
        },
    )
}

fn address(value: u64) -> DevicePtr {
    // SAFETY: The binding tests only inspect the address.
    unsafe { DevicePtr::from_raw(value) }
}

#[test]
fn admission_preserves_an_existing_target_and_refuses_one_byte_less() {
    let fixture = fixture();
    let (memory, inputs) = inputs();
    let config = FlashModelConfig::from_flash(&fixture.config).unwrap();
    let target = plan_flash(&config, &fixture.tensors, &fixture.banks, &memory, inputs).unwrap();
    let draft = DraftRequirements::new(&fixture.config, &fixture.tensors, MAX_DRAFT_KEYS).unwrap();
    let exact = draft.required_device_capacity(&target).unwrap();
    assert_eq!(exact, target.device.planned() + draft.device.total());
    assert!(
        draft
            .clone()
            .admit(target.clone(), exact - 1, draft.host_readback)
            .is_err()
    );
    assert!(
        draft
            .clone()
            .admit(target.clone(), exact, draft.host_readback - 1)
            .is_err()
    );
    let admitted = draft.clone().admit(target.clone(), exact, draft.host_readback).unwrap();
    assert_eq!(admitted.target, target);
    let mut wrong_kv = target.clone();
    wrong_kv.kv_format = KvFormat::Nvfp4;
    assert!(draft.required_device_capacity(&wrong_kv).is_err());
    assert!(
        draft
            .clone()
            .plan_with_target(
                &fixture.tensors,
                &fixture.banks,
                &memory,
                FlashPlanInputs {
                    device_free: draft.device.total() - 1,
                    ..inputs
                }
            )
            .is_err()
    );
    assert_eq!(admitted.device_bytes(), exact);
    assert_eq!(
        admitted
            .consumers()
            .iter()
            .filter(|item| !item.host)
            .map(|item| item.bytes)
            .sum::<u64>(),
        exact
    );
    assert_eq!(
        admitted
            .consumers()
            .iter()
            .filter(|item| item.host)
            .map(|item| item.bytes)
            .sum::<u64>()
            - target
                .consumers()
                .iter()
                .filter(|item| item.host)
                .map(|item| item.bytes)
                .sum::<u64>(),
        draft.host_readback,
    );
}

#[test]
fn draft_admission_refuses_missing_weights_unowned_geometry_and_unavailable_shared_handles() {
    let mut fixture = fixture();
    let (memory, inputs) = inputs();
    let config = FlashModelConfig::from_flash(&fixture.config).unwrap();
    assert!(DraftRequirements::new(&fixture.config, &fixture.tensors, 1).is_err());
    assert!(DraftRequirements::new(&fixture.config, &fixture.tensors, MAX_DRAFT_KEYS + 1).is_err());
    let draft = DraftRequirements::new(&fixture.config, &fixture.tensors, 2048).unwrap();
    let mut target = plan_flash(&config, &fixture.tensors, &fixture.banks, &memory, inputs).unwrap();
    let draft_object = target
        .objects
        .iter_mut()
        .find(|object| object.name == "mtp/fc_hidden")
        .unwrap();
    draft_object.storage = StorageClass::DeviceResident;
    assert!(
        draft
            .required_device_capacity(&target)
            .unwrap_err()
            .to_string()
            .contains("leave mtp/fc_hidden deferred")
    );
    target.objects.retain(|object| object.name != "mtp/fc_hidden");
    assert!(draft.required_device_capacity(&target).is_err());

    let mut missing = fixture.tensors.clone();
    missing.retain(|tensor| tensor.name != "mtp/fc_hidden");
    assert!(
        DraftRequirements::new(&fixture.config, &missing, 2048)
            .unwrap_err()
            .to_string()
            .contains("missing draft weight")
    );
    fixture.config.qwen4_moe.as_mut().unwrap().draft_bf16 = false;
    assert!(
        DraftRequirements::new(&fixture.config, &fixture.tensors, 2048)
            .unwrap_err()
            .to_string()
            .contains("no imported")
    );
}

#[test]
fn draft_binds_a_separate_bf16_arena_and_reuses_the_target_embedding_and_head() {
    let fixture = fixture();
    let draft = DraftRequirements::new(&fixture.config, &fixture.tensors, 2048).unwrap();
    let (memory, inputs) = inputs();
    let config = FlashModelConfig::from_flash(&fixture.config).unwrap();
    let tensors: Vec<_> = fixture
        .tensors
        .iter()
        .filter(|tensor| tensor.group != ComponentGroup::Ngram)
        .cloned()
        .collect();
    let target = plan_flash(&config, &tensors, &fixture.banks, &memory, inputs).unwrap();
    let layout = FixedLayout::of(&target, &tensors).unwrap();
    let target = layout.resolve(address(0x100_0000), Some(address(0x200_0000))).unwrap();
    let base = address(0x300_0000);
    let bytes = draft.device.weights;
    assert!(draft.bind_addresses(base, bytes - 1, &target).is_err());
    assert!(draft.bind_addresses(base.offset(1), bytes, &target).is_err());
    assert!(draft.bind_addresses(base, bytes, &FixedWeights::empty()).is_err());
    let bound = draft.bind_addresses(base, bytes, &target).unwrap();
    assert_eq!(bound.target_embedding, target.weight("text/token_embedding").unwrap());
    assert_eq!(bound.target_head, target.weight("text/output_head").unwrap());
    let gate_up = draft
        .weights
        .iter()
        .find(|weight| weight.name == "mtp/layers/0/moe/experts/gate_up")
        .unwrap();
    assert_eq!(
        bound.moe.experts.gate_up,
        Weight {
            address: base.offset(gate_up.offset),
            bytes: gate_up.bytes
        }
    );
    assert_eq!(bound.moe.experts.count, fixture.config.moe.num_experts);
    assert_eq!(bound.moe.experts.hidden, fixture.config.text.hidden_size);
    // An oversized allocation must not permit a span outside the admitted reservation.
    for (offset, extent) in [
        (bytes, 2),
        (bytes - ARENA_ALIGNMENT, ARENA_ALIGNMENT + 1),
        (u64::MAX - ARENA_ALIGNMENT + 1, gate_up.bytes),
        (gate_up.offset, 0),
    ] {
        let mut invalid = draft.clone();
        let placement = invalid
            .weights
            .iter_mut()
            .find(|weight| weight.name == gate_up.name)
            .unwrap();
        placement.offset = offset;
        placement.bytes = extent;
        assert!(
            invalid
                .bind_addresses(base, bytes + ARENA_ALIGNMENT, &target)
                .unwrap_err()
                .to_string()
                .contains("mtp/layers/0/moe/experts/gate_up does not fit")
        );
    }
}

#[test]
#[allow(
    clippy::disallowed_methods,
    clippy::print_stdout,
    reason = "the optional host test reads only artifact metadata and prints its measured plan"
)]
fn real_qwen4_32k_admission_preserves_slots_or_replans_from_the_remaining_cap() {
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
    let mut incoming = artifact.config().clone();
    // Size the authenticated inventory without exporting a second copy of the full artifact.
    incoming.qwen4_moe.as_mut().unwrap().draft_bf16 = true;
    let config = FlashModelConfig::from_flash(&incoming).unwrap();
    let inventory = ExpectedInventory::from_config(&incoming).unwrap();
    let mut tensors = artifact.tables().tensors().to_vec();
    let mut offset = artifact.header().file_size();
    for (name, want) in inventory
        .tensors()
        .iter()
        .filter(|(_, want)| want.group == ComponentGroup::Mtp)
    {
        let bytes = 2 * want.shape.iter().product::<u64>();
        tensors.push(FlashTensor {
            name: name.clone(),
            shape: want.shape.clone(),
            dtype: want.dtype,
            format: want.format,
            layout: want.layout,
            group: want.group,
            offset,
            bytes,
            crc32: 0,
        });
        offset += bytes;
    }
    let (memory, inputs) = inputs();
    let target = plan_flash(&config, &tensors, artifact.tables().banks(), &memory, inputs).unwrap();
    let draft = DraftRequirements::new(&incoming, &tensors, 2048).unwrap();
    assert_eq!(
        draft.weights.iter().map(|weight| weight.bytes).sum::<u64>(),
        1_717_249_536
    );
    let same_slots = draft.required_device_capacity(&target).unwrap();
    assert!(same_slots > 20 * GIB);
    let reduced = draft
        .clone()
        .plan_with_target(&tensors, artifact.tables().banks(), &memory, inputs)
        .unwrap();
    assert!(reduced.device_bytes() <= 20 * GIB);
    assert_eq!(reduced.target.device.runtime_reserve, target.device.runtime_reserve);
    assert_eq!(reduced.target.expert_cache.slot_bytes, target.expert_cache.slot_bytes);
    assert!(reduced.target.expert_cache.slot_count < target.expert_cache.slot_count);
    assert_eq!(reduced.target.kv_format, target.kv_format);
    FixedLayout::of(&target, &tensors).unwrap();
    FixedLayout::of(&reduced.target, &tensors).unwrap();
    println!(
        "32K TEXT slots={} each={} reserve={} same_slot_cap={} 20GiB_draft_slots={} reduced_total={} draft={:?} pinned={}",
        target.expert_cache.slot_count,
        target.expert_cache.slot_bytes,
        target.device.runtime_reserve,
        same_slots,
        reduced.target.expert_cache.slot_count,
        reduced.device_bytes(),
        draft.device,
        draft.host_readback,
    );
}
