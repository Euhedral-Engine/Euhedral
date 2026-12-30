//! The plan's contract on synthetic objects: sizes the documented rules give, and the refusals at their edges.

use euhedral_inference_edrl::{
    ComponentGroup, ExpertBank, ExpertProjection, ExpertRecord, FlashTensor, TensorDataType, WeightFormat, WeightLayout,
};
use euhedral_inference_settings::{Auto, ByteSize, KvFormat, MemorySettings, WeightStreamingSettings};

use super::*;
use crate::flash_config::fixtures::flash_config;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn tensor(name: &str, group: ComponentGroup, mib: u64) -> FlashTensor {
    FlashTensor {
        name: name.to_owned(),
        shape: vec![1],
        dtype: TensorDataType::Bf16,
        format: WeightFormat::Bf16,
        layout: WeightLayout::ContiguousLeV1,
        group,
        offset: 0,
        bytes: mib * MIB,
        crc32: 0,
    }
}

fn bank(name: &str, group: ComponentGroup, experts: usize, record_bytes: u64) -> ExpertBank {
    let projection = ExpertProjection {
        name: "gate".to_owned(),
        shape: vec![1],
        dtype: TensorDataType::Bf16,
        format: WeightFormat::Nvfp4,
        layout: WeightLayout::RowSplitK128V1,
        record_offset: 0,
        bytes: 1,
    };
    let record = ExpertRecord {
        offset: 0,
        bytes: record_bytes,
        crc32: 0,
    };
    ExpertBank::new(name, group, 0, vec![projection], vec![record; experts]).unwrap()
}

/// 64 routed experts per layer, 2 serving a token (so 4 minimum slots), two text layers.
fn config() -> FlashModelConfig {
    let mut config = FlashModelConfig::from_flash(&flash_config()).unwrap();
    config.num_experts = 64;
    config
}

/// Two banks of 100 one-MiB experts (200 slots at most), an MTP bank of 10 experts.
fn banks() -> Vec<ExpertBank> {
    vec![
        bank("text/layers/0/experts", ComponentGroup::RoutedExpert, 100, MIB),
        bank("text/layers/1/experts", ComponentGroup::RoutedExpert, 100, MIB),
        bank("mtp/layers/0/experts", ComponentGroup::Mtp, 10, MIB),
    ]
}

/// Objects none of which may leave the device: everything of at most 4 MiB, plus the groups no rank names.
fn immovable() -> Vec<FlashTensor> {
    vec![
        tensor("text/token_embedding", ComponentGroup::TokenEmbedding, 10),
        tensor("text/layers/0/router", ComponentGroup::Router, 1),
        tensor("text/layers/0/norm", ComponentGroup::NormSmallState, 1),
        tensor("ngram/shard", ComponentGroup::Ngram, 50),
        tensor("mtp/proj", ComponentGroup::Mtp, 30),
        tensor("vision/proj", ComponentGroup::Vision, 20),
    ]
}

/// The immovable objects and the ones that may leave: the output head, two shared experts, two GDN projections.
fn movable_world() -> Vec<FlashTensor> {
    let mut tensors = immovable();
    tensors.push(tensor("text/output_head", ComponentGroup::OutputHead, 100));
    for layer in 0..2 {
        tensors.push(tensor(
            &format!("text/layers/{layer}/shared"),
            ComponentGroup::SharedExpert,
            20,
        ));
        tensors.push(tensor(
            &format!("text/layers/{layer}/gdn/proj"),
            ComponentGroup::Gdn,
            40,
        ));
    }
    tensors
}

/// Settings with the smallest staging (4 reads in flight, the two tokens' experts) unless a test says otherwise.
fn memory(gpu_reserve_mib: u64) -> MemorySettings {
    MemorySettings {
        gpu_reserve: ByteSize::mib(gpu_reserve_mib),
        weight_streaming: WeightStreamingSettings {
            concurrent_reads: 4,
            ..WeightStreamingSettings::default()
        },
        ..MemorySettings::default()
    }
}

fn inputs(device_free: u64, context: usize) -> FlashPlanInputs {
    FlashPlanInputs {
        kv_format: KvFormat::Nvfp4,
        device_free,
        host: HostBudget::stated(64 * GIB),
        max_context_tokens: context,
        mode: FlashMode::TEXT,
    }
}

/// The device bytes the plan keeps beside the model and the cache for `context` tokens at the 512-token chunk.
fn reserved(config: &FlashModelConfig, gpu_reserve_mib: u64, context: usize) -> u64 {
    let sizes = SequenceState::new(config);
    DEFAULT_RUNTIME_RESERVE_BYTES
        + gpu_reserve_mib * MIB
        + sizes.context_bytes(context, KvFormat::Nvfp4).unwrap()
        + sizes.workspace_bytes(512).unwrap()
        + sizes.shared_down_padding_bytes(4096).unwrap()
}

fn plan(tensors: &[FlashTensor], memory: &MemorySettings, inputs: FlashPlanInputs) -> Result<FlashPlan, PlanError> {
    plan_flash(&config(), tensors, &banks(), memory, inputs)
}

#[test]
fn everything_stays_on_the_device_and_the_cache_takes_the_rest_in_whole_slots() {
    let tensors = immovable();
    // Fixed resident: the embedding is mapped, so 2 MiB; the cache budget is 50.5 slots.
    let free = reserved(&config(), 700, 256) + 2 * MIB + 50 * MIB + MIB / 2;
    let plan = plan(&tensors, &memory(700), inputs(free, 256)).unwrap();
    assert_eq!(plan.expert_cache.slot_count, 50);
    assert_eq!(plan.expert_cache.slot_bytes, MIB);
    assert_eq!(
        (plan.expert_cache.total_experts, plan.expert_cache.minimum_slots),
        (200, 4)
    );
    assert_eq!(plan.device.slack, MIB / 2);
    assert_eq!(plan.device.fixed_resident, 2 * MIB);
    assert_eq!(plan.device.staging_ring, 0);
    assert_eq!(plan.staging, None);
    assert_eq!(plan.device.planned() + plan.device.slack, free);
    assert_eq!(plan.prefill_chunk_tokens, 512);
    for name in ["text/layers/0/router", "text/layers/0/norm"] {
        assert_eq!(storage_of(&plan, name), Some(StorageClass::DeviceResident));
    }
    assert_eq!(
        storage_of(&plan, "text/token_embedding"),
        Some(StorageClass::HostMapped)
    );
    assert_eq!(
        (plan.ngram, storage_of(&plan, "ngram/shard")),
        (NgramMode::PinnedArena, Some(StorageClass::HostStaged))
    );
    assert_eq!(storage_of(&plan, "mtp/proj"), Some(StorageClass::Deferred));
    assert_eq!(storage_of(&plan, "vision/proj"), Some(StorageClass::Deferred));
    assert_eq!(
        storage_of(&plan, "text/layers/1/experts"),
        Some(StorageClass::DeviceCached)
    );
    assert_eq!(storage_of(&plan, "mtp/layers/0/experts"), Some(StorageClass::Deferred));
    assert_eq!(storage_of(&plan, "no/such/object"), None);
}

/// The storage class of the object or bank named `name`.
fn storage_of(plan: &FlashPlan, name: &str) -> Option<StorageClass> {
    plan.objects
        .iter()
        .find(|object| object.name == name)
        .map(|object| object.storage)
        .or_else(|| {
            plan.banks
                .iter()
                .find(|bank| bank.name == name)
                .map(|bank| bank.storage)
        })
}

#[test]
fn the_cache_never_holds_more_than_one_slot_per_expert() {
    let free = reserved(&config(), 700, 256) + GIB;
    let plan = plan(&immovable(), &memory(700), inputs(free, 256)).unwrap();
    assert_eq!(plan.expert_cache.slot_count, 200);
    assert_eq!(plan.device.slack, GIB - 2 * MIB - 200 * MIB);
}

#[test]
fn gpu_reserve_is_kept_free_beside_the_runtime_reserve() {
    let free = reserved(&config(), 0, 256) + 2 * MIB + 90 * MIB;
    let small = plan(&immovable(), &memory(0), inputs(free, 256)).unwrap();
    let large = plan(&immovable(), &memory(64), inputs(free, 256)).unwrap();
    assert_eq!(small.device.runtime_reserve, DEFAULT_RUNTIME_RESERVE_BYTES);
    assert_eq!(large.device.runtime_reserve, DEFAULT_RUNTIME_RESERVE_BYTES + 64 * MIB);
    assert_eq!(small.expert_cache.slot_count, 90);
    assert_eq!(large.expert_cache.slot_count, 26);
}

#[test]
fn the_expert_staging_slots_follow_the_reads_in_flight_within_a_layer_and_two_tokens() {
    let config = config();
    // 64 experts per layer, 2 per token: never fewer than 4, never more than 64.
    assert_eq!(file_staging_slots(&config, 1), 4);
    assert_eq!(file_staging_slots(&config, 4), 4);
    assert_eq!(file_staging_slots(&config, 6), 6);
    assert_eq!(file_staging_slots(&config, 1000), 64);

    let free = reserved(&config, 700, 256) + GIB;
    let mut settings = memory(700);
    settings.weight_streaming.concurrent_reads = 6;
    let plan = plan(&immovable(), &settings, inputs(free, 256)).unwrap();
    assert_eq!(plan.expert_staging.slots, 6);
    assert_eq!(plan.expert_staging.slot_bytes, MIB);
    assert_eq!(plan.host.expert_staging_pinned, 6 * MIB);
    // The embedding, the staging slots and the n-gram tables, which the roomy host pins.
    assert_eq!(plan.host.pinned(), 10 * MIB + 6 * MIB + 50 * MIB);
}

#[test]
fn the_lane_count_is_the_gpu_streams_setting() {
    let free = reserved(&config(), 700, 256) + GIB;
    let mut settings = memory(700);
    settings.weight_streaming.gpu_streams = 5;
    assert_eq!(plan(&immovable(), &settings, inputs(free, 256)).unwrap().lanes, 5);
}

#[test]
fn a_zero_or_too_long_context_is_refused_naming_the_setting() {
    let free = reserved(&config(), 700, 256) + GIB;
    let refusal = |settings: MemorySettings, context: usize| match plan(&immovable(), &settings, inputs(free, context))
    {
        Err(PlanError::Setting(why)) => why,
        other => panic!("expected a refused setting, got {other:?}"),
    };
    assert!(refusal(memory(700), 0).contains("context.max-tokens is 0"));
    let why = refusal(memory(700), 4097);
    assert!(why.contains("4097") && why.contains("4096"), "{why}");
}

#[test]
fn a_reserve_that_takes_the_whole_budget_is_refused_with_both_figures() {
    let free = DEFAULT_RUNTIME_RESERVE_BYTES + 700 * MIB;
    let Err(PlanError::FlashReserveTooLarge {
        gpu_reserve,
        runtime_reserve,
        free: reported,
    }) = plan(&immovable(), &memory(700), inputs(free, 256))
    else {
        panic!("a reserve as large as the free memory leaves nothing");
    };
    assert_eq!(
        (gpu_reserve, runtime_reserve, reported),
        (700 * MIB, DEFAULT_RUNTIME_RESERVE_BYTES, free)
    );
    assert!(
        plan(&immovable(), &memory(700), inputs(free + 1, 256)).is_err(),
        "a byte over still leaves no cache"
    );
}

#[test]
fn the_smallest_cache_fits_exactly_and_one_byte_less_is_refused_with_the_bytes_needed() {
    let exact = reserved(&config(), 700, 256) + 2 * MIB + 4 * MIB;
    let fits = plan(&immovable(), &memory(700), inputs(exact, 256)).unwrap();
    assert_eq!(fits.expert_cache.slot_count, 4);
    assert_eq!(fits.device.slack, 0);

    let Err(PlanError::FlashDeviceTooSmall {
        context_tokens,
        free,
        minimum_slots,
        minimum_cache_bytes,
        needed_bytes,
        fixed_after_move_bytes,
        ring_bytes,
        runtime_reserve,
        ..
    }) = plan(&immovable(), &memory(700), inputs(exact - 1, 256))
    else {
        panic!("a cache one byte short of its minimum is refused");
    };
    assert_eq!((context_tokens, free), (256, exact - 1));
    assert_eq!((minimum_slots, minimum_cache_bytes), (4, 4 * MIB));
    assert_eq!((fixed_after_move_bytes, ring_bytes), (2 * MIB, 0));
    assert_eq!(runtime_reserve, DEFAULT_RUNTIME_RESERVE_BYTES + 700 * MIB);
    assert_eq!(needed_bytes, exact);
}

#[test]
fn each_fixed_object_is_counted_at_the_size_the_arena_places_it() {
    let mut tensors = immovable();
    tensors[1].bytes = MIB + 1;
    // The arena starts every object at a multiple of ARENA_ALIGNMENT, so the one-byte excess takes a whole step.
    let resident = 2 * MIB + ARENA_ALIGNMENT;
    let exact = reserved(&config(), 700, 256) + resident + 4 * MIB;
    let fits = plan(&tensors, &memory(700), inputs(exact, 256)).unwrap();
    assert_eq!((fits.device.fixed_resident, fits.device.slack), (resident, 0));
    assert!(matches!(
        plan(&tensors, &memory(700), inputs(exact - 1, 256)),
        Err(PlanError::FlashDeviceTooSmall { .. })
    ));
}

#[test]
fn the_refusal_message_names_the_needed_and_the_free_bytes() {
    let exact = reserved(&config(), 700, 256) + 2 * MIB + 4 * MIB;
    let message = plan(&immovable(), &memory(700), inputs(exact - 1, 256))
        .unwrap_err()
        .to_string();
    assert!(message.contains(&(exact - 1).to_string()), "{message}");
    assert!(message.contains(&exact.to_string()), "{message}");
    assert!(message.contains("4 slots"), "{message}");
}

#[test]
fn the_output_head_leaves_first_and_is_read_in_place() {
    let tensors = movable_world();
    // Everything resident needs 2 + 100 + 2 x 20 + 2 x 40 = 222 MiB and the smallest cache 4 more; the head's move
    // frees 100 MiB, which is enough.
    let free = reserved(&config(), 700, 256) + 200 * MIB;
    let plan = plan(&tensors, &memory(700), inputs(free, 256)).unwrap();
    assert_eq!(storage_of(&plan, "text/output_head"), Some(StorageClass::HostMapped));
    assert_eq!(
        storage_of(&plan, "text/layers/0/shared"),
        Some(StorageClass::DeviceResident)
    );
    assert_eq!(plan.staging, None);
    assert_eq!(plan.host.mapped, 10 * MIB + 100 * MIB);
    assert_eq!(plan.device.fixed_resident, 122 * MIB);
    assert_eq!(plan.expert_cache.slot_count, 78);
}

#[test]
fn staged_objects_pass_through_a_ring_of_the_largest_one_and_spread_across_the_layers() {
    let mut tensors = immovable();
    for layer in 0..16 {
        tensors.push(tensor(
            &format!("text/layers/{layer}/gdn/proj"),
            ComponentGroup::Gdn,
            40,
        ));
    }
    // 2 + 640 MiB resident. Staging n layers costs a ring of 4 x 40 MiB and saves n x 40, and the device may hold 481
    // MiB of them. The target grows by 64 MiB: 320 MiB (8 layers) leaves 482, 384 MiB takes 10 layers and leaves 402.
    let free = reserved(&config(), 700, 256) + 4 * MIB + 2 * MIB + 479 * MIB;
    let plan = plan(&tensors, &memory(700), inputs(free, 256)).unwrap();
    let staged: Vec<usize> = (0..16)
        .filter(|layer| storage_of(&plan, &format!("text/layers/{layer}/gdn/proj")) == Some(StorageClass::HostStaged))
        .collect();
    assert_eq!(staged, [0, 1, 3, 4, 6, 8, 9, 11, 12, 14]);
    assert_eq!(
        plan.staging,
        Some(StagingGeometry {
            slots: 4,
            slot_bytes: 40 * MIB
        })
    );
    assert_eq!(plan.device.staging_ring, 160 * MIB);
    assert_eq!(plan.host.staged, 400 * MIB);
    assert_eq!(plan.device.fixed_resident, 2 * MIB + 240 * MIB);
    assert_eq!(plan.expert_cache.slot_count, 83);
}

#[test]
fn a_context_that_cannot_fit_even_with_everything_moved_is_refused_with_the_figures_after_the_move() {
    let tensors = movable_world();
    let none_left = reserved(&config(), 700, 256) + 2 * MIB + 4 * MIB;
    let Err(PlanError::FlashDeviceTooSmall {
        fixed_stay_bytes,
        fixed_after_move_bytes,
        ring_bytes,
        ..
    }) = plan(&tensors, &memory(700), inputs(none_left, 256))
    else {
        panic!("the staged ring of the projections is more than they save here");
    };
    assert_eq!(fixed_stay_bytes, 2 * MIB);
    assert_eq!(ring_bytes, 4 * 40 * MIB);
    assert_eq!(fixed_after_move_bytes, 2 * MIB + 4 * 40 * MIB);
}

#[test]
fn a_longer_prefill_chunk_takes_at_most_a_tenth_of_the_cache_budget() {
    let config = config();
    let sizes = SequenceState::new(&config);
    let extra = |chunk: u64| sizes.workspace_bytes(chunk).unwrap() - sizes.workspace_bytes(512).unwrap();
    let base = reserved(&config, 700, 4096) + 2 * MIB;
    let chunk_for = |budget: u64| {
        plan(&immovable(), &memory(700), inputs(base + budget, 4096))
            .unwrap()
            .prefill_chunk_tokens
    };
    // A budget whose tenth is below the first step's extra keeps 512; one that covers 1024 but not 2048 stops there.
    assert_eq!(chunk_for(extra(1024) * 10 - 1), 512);
    assert_eq!(chunk_for(extra(1024) * 10), 1024);
    assert_eq!(chunk_for(extra(2048) * 10 - 1), 1024);
    assert_eq!(chunk_for(extra(4096) * 10), 4096);
    // A short context never gets a chunk longer than twice its length.
    let short = plan(&immovable(), &memory(700), inputs(base + GIB, 512)).unwrap();
    assert_eq!(short.prefill_chunk_tokens, 512);
    let plan = plan(&immovable(), &memory(700), inputs(base + GIB, 4096)).unwrap();
    assert_eq!(
        plan.device.workspace,
        sizes.workspace_bytes(4096).unwrap() + sizes.shared_down_padding_bytes(4096).unwrap()
    );
}

#[test]
fn a_stated_prefill_width_sizes_the_workspace_and_expert_cache() {
    let mut config = config();
    config.max_position_embeddings = 8192;
    let tensors = immovable();
    let banks = [bank(
        "text/layers/0/experts",
        ComponentGroup::RoutedExpert,
        1500,
        8 * MIB,
    )];
    let settings = memory(700);
    let inputs = inputs(4 * GIB, 8192);
    let automatic = plan_flash(&config, &tensors, &banks, &settings, inputs).unwrap();
    let stated = plan_flash_with_prefill(&config, &tensors, &banks, &settings, inputs, Some(2048)).unwrap();

    assert_eq!(automatic.prefill_chunk_tokens, 4096);
    assert_eq!(stated.prefill_chunk_tokens, 2048);
    let sizes = SequenceState::new(&config);
    assert_eq!(
        stated.device.workspace,
        sizes.workspace_bytes(2048).unwrap() + sizes.shared_down_padding_bytes(2048).unwrap()
    );
    assert!(stated.expert_cache.slot_count > automatic.expert_cache.slot_count);
    assert_eq!(stated.device.planned() + stated.device.slack, inputs.device_free);
}

#[test]
fn prefill_grows_to_the_largest_page_that_fits_after_auxiliary_allocations() {
    let mut config = config();
    config.max_position_embeddings = 8192;
    let tensors = immovable();
    let banks = [bank(
        "text/layers/0/experts",
        ComponentGroup::RoutedExpert,
        200,
        8 * MIB,
    )];
    let settings = memory(700);
    let plan_at = |free| plan_flash(&config, &tensors, &banks, &settings, inputs(free, 8192)).unwrap();
    let base = plan_at(4 * GIB);
    assert_eq!(base.prefill_chunk_tokens, 4096);
    assert_eq!(base.expert_cache.slot_count, 200);

    let sizes = SequenceState::new(&config);
    let workspace = |rows| sizes.workspace_bytes(rows).unwrap() + sizes.shared_down_padding_bytes(rows).unwrap();
    let auxiliary = 123_136;
    let threshold = base.device.planned() + workspace(7680) - workspace(4096) + auxiliary;
    for (free, rows) in [(threshold - 1, 7424), (threshold, 7680), (4 * GIB, 7936)] {
        let original = plan_at(free);
        let mut grown = original.clone();
        assert_eq!(grown.grow_prefill(&config, 7936, auxiliary, |_| Some(42)), 42);

        assert_eq!(grown.prefill_chunk_tokens, rows);
        assert_eq!(grown.device.workspace, workspace(rows));
        assert_eq!(grown.expert_cache, original.expert_cache);
        assert_eq!(grown.objects, original.objects);
        assert_eq!(grown.host, original.host);
        assert_eq!(grown.device.runtime_reserve, original.device.runtime_reserve);
        assert_eq!(grown.device.planned() + grown.device.slack, free);
        assert!(grown.device.slack >= auxiliary);
    }
}

#[test]
fn prefill_candidates_include_held_bytes_in_remaining_slack() {
    let mut config = config();
    config.max_position_embeddings = 8192;
    let tensors = immovable();
    let banks = [bank(
        "text/layers/0/experts",
        ComponentGroup::RoutedExpert,
        200,
        8 * MIB,
    )];
    let mut base = plan_flash(&config, &tensors, &banks, &memory(700), inputs(4 * GIB, 8192)).unwrap();
    let sizes = SequenceState::new(&config);
    let workspace = sizes.workspace_bytes(4352).unwrap() + sizes.shared_down_padding_bytes(4352).unwrap();
    let held = 123_136;
    base.device.slack = workspace - base.device.workspace + held;

    let mut native = base.clone();
    let mut alternate = base.clone();
    let fit = |rows, device| {
        assert_eq!((rows, device), (4352, held));
        Some("fits")
    };
    assert_eq!(native.grow_prefill_with(&config, 4352, held, fit), Some("fits"));
    assert_eq!(
        alternate.grow_resident_prefill_with(&config, 4352, held, fit),
        Some("fits")
    );
    assert_eq!(native.device.slack, held);
    assert_eq!(alternate, native);

    alternate = base.clone();
    assert_eq!(
        alternate.grow_resident_prefill_with::<()>(&config, 4352, held, |_, _| None),
        None
    );
    assert_eq!(alternate, base);
    assert_eq!(
        alternate.grow_prefill_with::<()>(&config, 4352, held, |_, _| None),
        None
    );
    assert_eq!(alternate, base);
    for (slots, rows) in [(199, 4096), (200, 3840)] {
        alternate.expert_cache.slot_count = slots;
        alternate.prefill_chunk_tokens = rows;
        let before = alternate.clone();
        assert_eq!(
            alternate.grow_prefill_with(&config, 4352, held, |_, _| panic!("ineligible plan reached callback")),
            None::<()>
        );
        assert_eq!(alternate, before);
    }
}

#[test]
fn extra_prefill_space_respects_the_context_and_keeps_partial_cache_placement() {
    let mut config = config();
    config.max_position_embeddings = 8192;
    let tensors = immovable();
    let banks = [bank(
        "text/layers/0/experts",
        ComponentGroup::RoutedExpert,
        200,
        8 * MIB,
    )];
    let settings = memory(700);
    let plan_at = |free, context| plan_flash(&config, &tensors, &banks, &settings, inputs(free, context)).unwrap();

    let mut short = plan_at(4 * GIB, 5500);
    short.grow_prefill(&config, 7936, 0, |_| Some(42));
    assert_eq!(short.prefill_chunk_tokens, 5376);

    let base = plan_at(4 * GIB, 8192);
    let mut partial = plan_at(base.device.planned() - base.expert_cache.slot_bytes, 8192);
    assert!(partial.expert_cache.slot_count < base.expert_cache.slot_count);
    let original = partial.clone();
    assert_eq!(partial.grow_prefill(&config, 7936, 0, |_| Some(42)), 0);
    assert_eq!(partial, original);
}

#[test]
fn wide_prefill_fits_the_host_workspace_before_taking_device_slack() {
    let mut config = config();
    config.max_position_embeddings = 8192;
    let mut baseline = plan_flash(&config, &immovable(), &banks(), &memory(700), inputs(4 * GIB, 8192)).unwrap();
    let original = baseline.clone();
    assert_eq!(baseline.grow_prefill(&config, 7936, 0, |_| None), 0);
    assert_eq!(baseline, original);
    assert_eq!(
        baseline.grow_prefill(&config, 7936, 0, |rows| (rows <= 6144).then_some(256 * MIB)),
        256 * MIB,
    );
    assert_eq!(baseline.prefill_chunk_tokens, 6144);
}

#[test]
fn selecting_the_mtp_layer_loads_it_and_its_bank_and_leaves_vision_deferred() {
    let free = reserved(&config(), 700, 256) + GIB;
    let text = plan(&immovable(), &memory(700), inputs(free, 256)).unwrap();
    assert_eq!(
        (text.host.deferred_mtp, text.host.deferred_vision),
        (40 * MIB, 20 * MIB)
    );
    let mut mtp = inputs(free, 256);
    mtp.mode = FlashMode {
        mtp: true,
        vision: false,
    };
    let plan = plan(&immovable(), &memory(700), mtp).unwrap();
    assert_eq!(storage_of(&plan, "mtp/proj"), Some(StorageClass::DeviceResident));
    assert_eq!(
        storage_of(&plan, "mtp/layers/0/experts"),
        Some(StorageClass::DeviceCached)
    );
    assert_eq!((plan.host.deferred_mtp, plan.host.deferred_vision), (0, 20 * MIB));
    assert_eq!(plan.expert_cache.total_experts, 210);
    assert_eq!(plan.device.fixed_resident, 2 * MIB + 30 * MIB);
}

#[test]
fn the_host_must_pin_what_the_plan_holds_there_and_a_byte_short_is_refused() {
    let free = reserved(&config(), 700, 256) + GIB;
    // The embedding (10 MiB) and 4 expert staging slots (4 MiB).
    let pinned = 14 * MIB;
    let at = |pinnable: u64| {
        let mut inputs = inputs(free, 256);
        inputs.host = HostBudget::stated(pinnable);
        plan(&immovable(), &memory(700), inputs)
    };
    assert!(at(pinned).is_ok());
    let Err(PlanError::FlashHostTooSmall {
        needed_bytes,
        expert_staging_bytes,
        pinnable_bytes,
    }) = at(pinned - 1)
    else {
        panic!("the host cannot pin the staging slots and the embedding");
    };
    assert_eq!(
        (needed_bytes, expert_staging_bytes, pinnable_bytes),
        (pinned, 4 * MIB, pinned - 1)
    );
}

#[test]
fn an_embedding_the_host_cannot_pin_stays_on_the_device() {
    let free = reserved(&config(), 700, 256) + GIB;
    let mut inputs = inputs(free, 256);
    inputs.host = HostBudget::stated(8 * MIB);
    let plan = plan(&immovable(), &memory(700), inputs).unwrap();
    assert_eq!(
        storage_of(&plan, "text/token_embedding"),
        Some(StorageClass::DeviceResident)
    );
    assert_eq!(plan.device.fixed_resident, 12 * MIB);
    assert_eq!(plan.host.mapped, 0);
}

#[test]
fn a_host_that_reports_no_figure_refuses_what_it_would_have_to_pin() {
    let free = reserved(&config(), 700, 256) + GIB;
    let mut inputs = inputs(free, 256);
    inputs.host = HostBudget::unknown();
    assert_eq!(
        plan(&immovable(), &memory(700), inputs).unwrap_err(),
        PlanError::HostBudgetUnknown { needed: 4 * MIB }
    );
}

#[test]
fn the_expert_records_are_held_in_ram_cached_or_read_from_the_file_by_what_the_host_has_left() {
    let free = reserved(&config(), 700, 256) + 50 * MIB + 2 * MIB;
    let with_resident = |resident: u64| {
        let mut inputs = inputs(free, 256);
        inputs.host = HostBudget {
            pinnable_bytes: GIB,
            resident_bytes: resident,
            source: BudgetSource::Explicit,
        };
        plan(&immovable(), &memory(700), inputs).unwrap()
    };
    // Pinned: the embedding and 4 staging slots, 14 MiB. The device cache holds 50 slots; records are 1 MiB.
    let all = with_resident(14 * MIB + 200 * MIB + 50 * MIB);
    assert_eq!(all.expert_store, ExpertStoreMode::RamResident);
    assert_eq!((all.host.expert_ram_slots, all.host.expert_ram), (200, 200 * MIB));
    assert_eq!(
        (all.ngram, all.host.ngram_pinned, all.host.ngram_file),
        (NgramMode::PinnedArena, 50 * MIB, 0)
    );
    let tight = with_resident(14 * MIB + 200 * MIB + 50 * MIB - 1);
    assert_eq!(tight.expert_store, ExpertStoreMode::RamResident);
    assert_eq!((tight.ngram, tight.host.ngram_file), (NgramMode::MappedFile, 50 * MIB));
    assert_eq!(storage_of(&tight, "ngram/shard"), Some(StorageClass::FileMapped));
    let cached = with_resident(14 * MIB + 120 * MIB);
    assert_eq!(
        (cached.expert_store, cached.host.expert_ram_slots),
        (ExpertStoreMode::RamCached, 120)
    );
    let file = with_resident(14 * MIB + 50 * MIB);
    assert_eq!(
        (file.expert_store, file.host.expert_ram_slots, file.host.expert_ram),
        (ExpertStoreMode::FileBacked, 0, 0)
    );
}

#[test]
fn the_consumers_are_what_the_plan_holds_on_each_side() {
    let free = reserved(&config(), 700, 256) + 150 * MIB;
    let plan = plan(&movable_world(), &memory(700), inputs(free, 256)).unwrap();
    let (mut device, mut host) = (0, 0);
    for asked in plan.consumers() {
        if asked.host {
            host += asked.bytes;
        } else {
            device += asked.bytes;
        }
    }
    assert_eq!(device, plan.device.planned());
    assert!(plan.host.expert_ram > 0);
    assert_eq!(host, plan.host.resident());
}

#[test]
fn an_artifact_with_fewer_experts_than_the_smallest_cache_is_refused() {
    let few = vec![bank("text/layers/0/experts", ComponentGroup::RoutedExpert, 3, MIB)];
    let error = plan_flash(&config(), &immovable(), &few, &memory(700), inputs(8 * GIB, 256)).unwrap_err();
    assert!(
        matches!(error, PlanError::Unsupported(why) if why.contains("3 routed experts") && why.contains("4 slots"))
    );
    let none = plan_flash(&config(), &immovable(), &[], &memory(700), inputs(8 * GIB, 256)).unwrap_err();
    assert!(matches!(none, PlanError::Unsupported(why) if why.contains("0 routed experts")));
}

#[test]
fn an_explicit_runtime_reserve_replaces_the_default_and_the_cache_gives_up_the_difference() {
    let free = reserved(&config(), 700, 256) + 2 * MIB + 150 * MIB;
    let default = plan(&immovable(), &memory(700), inputs(free, 256)).unwrap();
    let mut settings = memory(700);
    settings.runtime_reserve = Auto::Value(ByteSize::mib(1124));
    let raised = plan(&immovable(), &settings, inputs(free, 256)).unwrap();
    assert_eq!(default.device.runtime_reserve, (1024 + 700) * MIB);
    assert_eq!(raised.device.runtime_reserve, (1124 + 700) * MIB);
    assert_eq!(
        (default.expert_cache.slot_count, raised.expert_cache.slot_count),
        (150, 50)
    );
}

#[test]
fn a_runtime_reserve_that_takes_the_whole_budget_is_refused_naming_it_and_the_free_bytes() {
    let mut settings = memory(0);
    settings.runtime_reserve = Auto::Value(ByteSize::mib(2048));
    let Err(error) = plan(&immovable(), &settings, inputs(2048 * MIB, 256)) else {
        panic!("a reserve as large as the free memory leaves nothing");
    };
    assert!(matches!(
        error,
        PlanError::FlashReserveTooLarge { gpu_reserve: 0, runtime_reserve, free }
            if runtime_reserve == 2048 * MIB && free == 2048 * MIB
    ));
    let message = error.to_string();
    assert!(
        message.contains(&(2048 * MIB).to_string()) && message.contains("memory.runtime-reserve"),
        "{message}"
    );
    assert!(message.contains("already 0"), "{message}");
}

#[test]
fn the_advice_to_lower_the_gpu_reserve_is_given_only_while_it_is_above_zero() {
    let free = DEFAULT_RUNTIME_RESERVE_BYTES + 700 * MIB;
    let message = plan(&immovable(), &memory(700), inputs(free, 256))
        .unwrap_err()
        .to_string();
    assert!(
        message.contains("lower memory.gpu-reserve") && !message.contains("already 0"),
        "{message}"
    );
}

#[test]
fn the_gpu_limit_caps_the_free_memory_the_plan_may_use() {
    let free = reserved(&config(), 700, 256) + 2 * MIB + 50 * MIB;
    let mut settings = memory(700);
    settings.gpu_limit = Auto::Value(ByteSize(free - 20 * MIB));
    let plan = plan(&immovable(), &settings, inputs(free + GIB, 256)).unwrap();
    assert_eq!((plan.device.free, plan.expert_cache.slot_count), (free - 20 * MIB, 30));
    // A limit above what is free changes nothing.
    settings.gpu_limit = Auto::Value(ByteSize(free + 4 * GIB));
    assert_eq!(
        self::plan(&immovable(), &settings, inputs(free, 256))
            .unwrap()
            .device
            .free,
        free
    );
    // A limit that leaves less than the smallest cache is refused with the limit as the free figure.
    settings.gpu_limit = Auto::Value(ByteSize(free - 49 * MIB));
    let Err(PlanError::FlashDeviceTooSmall { free: reported, .. }) =
        self::plan(&immovable(), &settings, inputs(free, 256))
    else {
        panic!("a limit below the smallest cache is refused");
    };
    assert_eq!(reported, free - 49 * MIB);
}

#[test]
fn the_staging_slots_setting_sets_the_slots_of_the_ring_staged_objects_pass_through() {
    let mut tensors = immovable();
    for layer in 0..16 {
        tensors.push(tensor(
            &format!("text/layers/{layer}/gdn/proj"),
            ComponentGroup::Gdn,
            40,
        ));
    }
    let free = reserved(&config(), 700, 256) + 500 * MIB;
    let ring = |slots: Auto<u32>| {
        let settings = MemorySettings {
            staging_slots: slots,
            ..memory(700)
        };
        plan(&tensors, &settings, inputs(free, 256)).unwrap().staging
    };
    assert_eq!(
        ring(Auto::Auto),
        Some(StagingGeometry {
            slots: 4,
            slot_bytes: 40 * MIB
        })
    );
    assert_eq!(
        ring(Auto::Value(2)),
        Some(StagingGeometry {
            slots: 2,
            slot_bytes: 40 * MIB
        })
    );
}

#[test]
fn the_ngram_tables_are_staged_only_when_every_expert_is_resident_in_ram_and_the_host_can_pin_them() {
    let free = reserved(&config(), 700, 256) + 50 * MIB + 2 * MIB;
    let small_ngram = |bytes: u64| {
        let mut tensors = immovable();
        tensors.retain(|tensor| tensor.group != ComponentGroup::Ngram);
        let mut ngram = tensor("ngram/shard", ComponentGroup::Ngram, 0);
        ngram.bytes = bytes;
        tensors.push(ngram);
        tensors
    };
    let with = |resident: u64| {
        let mut inputs = inputs(free, 256);
        inputs.host = HostBudget {
            pinnable_bytes: GIB,
            resident_bytes: resident,
            source: BudgetSource::Explicit,
        };
        plan(&small_ngram(MIB / 2), &memory(700), inputs).unwrap()
    };
    // 14 MiB pinned; 200 MiB of records leave room for the tables.
    let resident = with(14 * MIB + 200 * MIB + MIB);
    assert_eq!(
        (resident.expert_store, resident.ngram),
        (ExpertStoreMode::RamResident, NgramMode::PinnedArena)
    );
    assert_eq!(storage_of(&resident, "ngram/shard"), Some(StorageClass::HostStaged));
    // Records cached in RAM leave 0.75 MiB over, enough for the tables, but they are not all resident.
    let cached = with(14 * MIB + 120 * MIB + MIB * 3 / 4);
    assert_eq!(
        (cached.expert_store, cached.ngram),
        (ExpertStoreMode::RamCached, NgramMode::MappedFile)
    );
    assert_eq!(storage_of(&cached, "ngram/shard"), Some(StorageClass::FileMapped));
}

#[test]
fn fp8_reserves_whole_pages_at_the_fp8_row_width() {
    let config = config();
    for (context, pages, table_slots) in [(256, 1, 1), (257, 2, 1 + 2), (512, 2, 1 + 2), (513, 3, 1 + 2 + 4)] {
        let mut inputs = inputs(8 * GIB, context);
        inputs.kv_format = KvFormat::Fp8;
        let plan = plan(&immovable(), &memory(700), inputs).unwrap();
        assert_eq!(plan.kv_format, KvFormat::Fp8);

        // Physical pages keep all 256 rows, including the tail. Each row holds 256 FP8 codes and 16 scale bytes.
        let payload = pages * 256 * 2 * (256 + 16) * config.kv_heads;
        // The current and previous table generations can coexist, with one 64-bit address per plane per slot.
        let tables = table_slots * 2 * 8;
        assert_eq!(plan.device.kv, (payload + tables) * config.sparse_attention_layers);
        assert_eq!(plan.device.staging_ring, 0);
    }
}

#[test]
fn bf16_draft_experts_stay_deferred_with_the_same_target_expert_geometry_in_text_mode() {
    let mut tensors = immovable();
    let free = reserved(&config(), 700, 256) + 2 * MIB + 50 * MIB;
    let inputs = inputs(free, 256);
    let baseline = plan(&tensors, &memory(700), inputs).unwrap();
    tensors.push(tensor("mtp/layers/0/moe/experts/gate_up", ComponentGroup::Mtp, 1024));
    tensors.push(tensor("mtp/layers/0/moe/experts/down", ComponentGroup::Mtp, 512));
    let loaded = plan(&tensors, &memory(700), inputs).unwrap();
    assert_eq!(loaded.device, baseline.device);
    assert_eq!(loaded.expert_cache, baseline.expert_cache);
    assert_eq!(loaded.host.deferred_mtp - baseline.host.deferred_mtp, 1536 * MIB);
    for name in ["mtp/layers/0/moe/experts/gate_up", "mtp/layers/0/moe/experts/down"] {
        assert_eq!(storage_of(&loaded, name), Some(StorageClass::Deferred));
    }
}

#[test]
fn the_compact_placement_only_uses_host_memory_for_fixed_weights() {
    let tensors = immovable();
    let settings = memory(0);
    let mut bounds = inputs(8 * GIB, 4096);
    let compact_bytes = 150 * MIB;
    bounds.host = HostBudget::stated(10 * MIB);
    assert!(plan_flash(&config(), &tensors, &banks(), &settings, bounds).is_err());
    for host in [10 * MIB, 64 * GIB] {
        bounds.host = HostBudget::stated(host);
        let plan = plan_flash_with_compact(
            &config(),
            &tensors,
            &banks(),
            &settings,
            bounds,
            4096,
            false,
            compact_bytes,
        )
        .unwrap();
        assert_eq!(plan.device.expert_cache, compact_bytes);
        assert_eq!(plan.expert_cache.slot_count, 0);
        assert_eq!(plan.expert_store, ExpertStoreMode::FileBacked);
        assert_eq!(plan.expert_staging.bytes(), 0);
        assert_eq!(plan.host.expert_ram, 0);
        assert_eq!(plan.host.expert_file, 0);
        assert_eq!(plan.ngram, NgramMode::MappedFile);
    }
}

#[test]
fn the_expert_records_are_held_on_demand_only_for_partial_calibrated_banks() {
    let mut calibrated = config();
    calibrated.calibrated_experts = true;
    let free = reserved(&calibrated, 700, 256) + 202 * MIB;
    for (device, slots, ram, store) in [
        (free, 200, 0, ExpertStoreMode::FileBacked),
        (free - 1, 199, 200, ExpertStoreMode::RamCached),
    ] {
        let plan = plan_flash(&calibrated, &immovable(), &banks(), &memory(700), inputs(device, 256)).unwrap();
        assert_eq!(plan.expert_cache.slot_count, slots);
        assert_eq!(plan.expert_store, store);
        assert_eq!(plan.host.expert_ram_slots, ram);
        assert_eq!(plan.ngram, NgramMode::MappedFile);
        assert_eq!(storage_of(&plan, "ngram/shard"), Some(StorageClass::FileMapped));
    }
}

#[test]
fn a_plan_that_holds_every_fixed_projection_can_map_just_the_calibrated_bf16_head() {
    let mut model = config();
    model.calibrated_experts = true;
    let mut tensors = immovable();
    tensors.push(tensor("text/output_head", ComponentGroup::OutputHead, 100));
    tensors.push(tensor("text/layers/1/ple/value_proj", ComponentGroup::FixedText, 8));
    tensors.push(tensor("text/layers/1/ple/key_proj", ComponentGroup::FixedText, 32));
    let minimum = reserved(&model, 700, 256) + (2 + 8 + 32 + 4) * MIB;
    let place = |free, host| {
        let mut budget = inputs(free, 256);
        budget.host = HostBudget::stated(host);
        plan_flash(&model, &tensors, &banks(), &memory(700), budget)
    };
    let mapped = place(minimum, 114 * MIB).unwrap();
    assert_eq!(storage_of(&mapped, "text/output_head"), Some(StorageClass::HostMapped));
    assert_eq!(mapped.host.mapped, 110 * MIB);
    assert_eq!(mapped.expert_cache.slot_count, 4);
    assert_eq!(mapped.device.fixed_resident, 42 * MIB);
    assert_eq!(mapped.staging, None);
    assert!(matches!(
        place(minimum, 114 * MIB - 1),
        Err(PlanError::FlashHostTooSmall { .. })
    ));
    assert!(matches!(
        place(minimum - 1, 114 * MIB),
        Err(PlanError::FlashDeviceTooSmall { .. })
    ));
    let resident = place(minimum + 100 * MIB, 114 * MIB).unwrap();
    assert_eq!(
        storage_of(&resident, "text/output_head"),
        Some(StorageClass::DeviceResident)
    );
}

#[test]
fn the_compact_bank_can_fit_with_only_the_bf16_head_and_embedding_mapped() {
    let mut model = config();
    model.calibrated_experts = true;
    model.max_position_embeddings = 131_072;
    let mut tensors = immovable();
    let mut head = tensor("text/output_head", ComponentGroup::OutputHead, 970);
    head.shape = vec![248_320, 2048];
    head.crc32 = 2_238_813_732;
    let head_bytes = head.bytes;
    tensors.push(head);
    let key = "text/layers/1/ple/key_proj";
    let value = "text/layers/1/ple/value_proj";
    tensors.push(tensor(key, ComponentGroup::FixedText, 32));
    tensors.push(tensor(value, ComponentGroup::FixedText, 8));
    let settings = memory(700);
    let banks = banks();
    let compact_bytes = 150 * MIB;
    let place = |device, host, int8| {
        let mut budget = inputs(device, 131_072);
        budget.kv_format = KvFormat::Fp8;
        budget.host = HostBudget::stated(host);
        plan_flash_with_compact(&model, &tensors, &banks, &settings, budget, 4096, int8, compact_bytes)
    };
    let host = head_bytes + 10 * MIB;
    let minimum_resident = place(32 * GIB, host, false).unwrap().device.planned();
    let resident = place(minimum_resident, host, false).unwrap();
    assert_eq!(
        storage_of(&resident, "text/output_head"),
        Some(StorageClass::DeviceResident)
    );
    let minimum_mapped = minimum_resident - head_bytes;
    for device in [minimum_resident - 1, minimum_mapped] {
        let mapped = place(device, host, false).unwrap();
        assert_eq!(storage_of(&mapped, "text/output_head"), Some(StorageClass::HostMapped));
        assert_eq!(storage_of(&mapped, key), Some(StorageClass::DeviceResident));
        assert_eq!(storage_of(&mapped, value), Some(StorageClass::DeviceResident));
        assert_eq!(mapped.staging, None);
        assert_eq!(mapped.host.pinned(), host);
        assert_eq!(mapped.device.expert_cache, compact_bytes);
        assert_eq!(mapped.prefill_chunk_tokens, 4096);
    }
    assert!(matches!(
        place(minimum_mapped, host - 1, false),
        Err(PlanError::FlashHostTooSmall { .. })
    ));
    assert!(matches!(
        place(minimum_mapped - 1, host, false),
        Err(PlanError::FlashDeviceTooSmall { .. })
    ));
    let minimum_int8 = place(32 * GIB, host, true).unwrap().device.planned();
    let int8 = place(minimum_int8, host, true).unwrap();
    assert_eq!(
        storage_of(&int8, "text/output_head"),
        Some(StorageClass::DeviceResident)
    );
    assert_eq!(
        int8.device.fixed_resident + head_bytes - resident.device.fixed_resident,
        INT8_HEAD_BYTES
    );
    assert!(place(minimum_int8 - 1, host, true).is_err());
}
