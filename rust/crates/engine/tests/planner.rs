//! The residency planner on the tensor table of the RCO artifact (`tests/fixtures/rco_table.tsv`: names, shapes and
//! formats, no payload), with fake device sizes.
//!
//! The expected numbers are worked by hand from the inputs:
//! - the resident weights are the sum of the uploaded objects' byte sizes;
//! - the cache is 16 attention layers x pages x (K plane + V plane), the
//!   NVFP4 plane of one page being 256 rows x 144 bytes x 4 KV heads;
//! - the reserve is 1280 MiB;
//! - the trellis scratch is taken at 512 rows with the default trellis settings;
//! - the spill is: device pages = min(pages, ceil(kvDeviceMinimumTokens / 256)),
//!   host pages = the rest, one device region of the host pages beside the device pages.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]

use std::path::Path;

use euhedral_inference_cuda::launch::gdn::control_bytes;
use euhedral_inference_cuda::launch::nvfp4::nvfp4_native_scratch_bytes;
use euhedral_inference_cuda::types::skinny_target_ctas;
use euhedral_inference_edrl::{TensorTable, WeightFormat};
use euhedral_inference_engine::error::PlanError;
use euhedral_inference_engine::model::{ArtifactProfile, ModelConfig, Quantization, Speculation};
use euhedral_inference_engine::residency::footprint;
use euhedral_inference_engine::residency::planner::{
    ARENA_ALIGNMENT, DEFAULT_RUNTIME_HEADROOM_BYTES, DEFAULT_RUNTIME_RESERVE_BYTES, PlacementSource, PlanInputs,
    ResidencyPlan, auto_runtime_headroom, plan, plan_closest, plan_with, resolve_prefill_chunk, sequences_for,
};
use euhedral_inference_engine::runtime::{resolve_sequences, sized_settings};
use euhedral_inference_engine::workspace::{
    BufferSlot, WorkspaceError, WorkspaceRows, input_records, slot_bytes, workspace_bytes, workspace_bytes_with_records,
};
use euhedral_inference_settings::{Auto, ByteSize, GdnPromptRecurrence, KvFormat, Settings, SpeculationMode};

mod common;

use common::{config, dflash2_config, dflash2_table_without, rco_table, rco_table_without, settings};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// The expected numbers for the RCO artifact (see the module comment).
const RCO_WEIGHTS_BYTES: u64 = 12_012_811_100;
const RCO_KV_131072: u64 = 2_415_919_104;
const RCO_KV_32768: u64 = 603_979_776;
const RCO_PAGE_BYTES: u64 = 294_912;
const RCO_TRELLIS_SCRATCH_512: u64 = 160_669_696;
/// The workspace at 512 rows, which holds one input record; this engine holds two (`INPUT_RECORDS`).
const WORKSPACE_512: u64 = 172_140_552 + (512 * 4 + 8) + 512 * 48 * 208;
/// The same for a sequence that drafts 4 tokens a step: each quantum of a step reads a record, 5 in all.
const WORKSPACE_512_MTP4: u64 = WORKSPACE_512 + 3 * (512 * 4 + 8);

fn inputs(device_free: u64) -> PlanInputs {
    PlanInputs {
        device_free,
        multiprocessors: Some(70),
        exact_numerics: false,
        host_pinned_bytes: Some(u64::MAX),
        sequences: 1,
    }
}

#[test]
fn the_fixture_is_the_rco_table() {
    let table = rco_table();
    assert_eq!(table.len(), 1745);
    let sum: u64 = table.entries().iter().map(|entry| entry.bytes()).sum();
    assert_eq!(sum, RCO_WEIGHTS_BYTES);
    let config = config();
    let profile = ArtifactProfile::of(&table, &config).unwrap();
    assert_eq!(profile.quantization, Quantization::Trellis);
    assert_eq!(profile.speculation, Speculation::Mtp);
    assert_eq!(profile.speculative_depth().unwrap(), 4);
}

#[test]
fn rco_fits_resident_at_131072_on_16_gib() {
    let plan = plan_with(&config(), &rco_table(), &settings(131_072), inputs(16 * GIB)).unwrap();
    // Every object the load places is resident; the packed MTP projection became its two halves.
    assert_eq!(
        plan.weights_bytes,
        RCO_WEIGHTS_BYTES + 4,
        "the halves carry one more trailer than the pack"
    );
    assert_eq!(plan.kv_device_tokens, 131_072);
    assert_eq!(plan.kv_host_tokens, 0);
    assert_eq!(plan.kv_device_bytes, RCO_KV_131072);
    assert_eq!(plan.kv_host_bytes, 0);
    assert_eq!(plan.scratch_bytes, RCO_TRELLIS_SCRATCH_512);
    assert_eq!(plan.workspace_bytes, WORKSPACE_512_MTP4);
    assert_eq!(plan.kv_format, KvFormat::Nvfp4);
    assert_eq!(plan.draft_depth, 4);
    // The device need is the weights, the cache, the reserve and the scratch; the arena aligns each object.
    assert_eq!(
        plan.device_bytes - plan.arena_bytes,
        RCO_KV_131072 + 1280 * MIB + RCO_TRELLIS_SCRATCH_512
    );
    assert_eq!(DEFAULT_RUNTIME_RESERVE_BYTES, 1280 * MIB);
    assert_eq!(
        plan.budget_bytes,
        16 * GIB,
        "the dense plan's budget is what is free; memory.gpu-reserve is not used"
    );
    assert!(plan.device_bytes <= plan.budget_bytes);
}

#[test]
fn the_arena_holds_every_object_aligned_and_apart() {
    let table = rco_table();
    let plan = plan(&config(), &table, &settings(32_768), 16 * GIB).unwrap();
    let mut ends = 0;
    let mut last_end = 0;
    for placement in &plan.device {
        assert_eq!(placement.offset % ARENA_ALIGNMENT, 0, "{}", placement.name);
        assert!(
            placement.offset >= last_end,
            "{} overlaps its predecessor",
            placement.name
        );
        last_end = placement.offset + placement.bytes;
        ends = ends.max(last_end);
    }
    assert!(ends <= plan.arena_bytes && plan.arena_bytes - ends < ARENA_ALIGNMENT);
    // 1745 objects, with the pack replaced by two halves.
    assert_eq!(plan.device.len(), 1746);
    let pack = "mtp/layer/attention/query_key_gate_value";
    assert!(plan.placement(pack).is_none());
    let (first, second) = (
        plan.placement("mtp/layer/attention/query_key").unwrap(),
        plan.placement("mtp/layer/attention/gate_value").unwrap(),
    );
    assert_eq!(first.shape, [7168, 5120]);
    assert_eq!(first.bytes, second.bytes);
    // The NVFP4 layout of 7168 by 5120: codes 18350080, scales 2293760, trailer at the next 256, 4 bytes.
    assert_eq!(first.bytes, 20_643_844);
    let source = table.get(pack).unwrap();
    assert_eq!(first.file_offset, source.offset());
    assert_eq!(
        first.source,
        PlacementSource::Rows {
            object: pack.to_string(),
            first_row: 0,
            object_rows: 14_336
        }
    );
    assert_eq!(
        second.source,
        PlacementSource::Rows {
            object: pack.to_string(),
            first_row: 7168,
            object_rows: 14_336
        }
    );
}

#[test]
fn planner_refuses_when_weights_do_not_fit() {
    // 8 GiB now offloads what leaves it room; a device that cannot hold what stays is refused.
    let error = plan_with(&config(), &rco_table(), &settings(32_768), inputs(GIB)).unwrap_err();
    let PlanError::DeviceTooSmallWithOffload {
        weights_needed,
        state_needed,
        available,
        free,
        sequences,
        context_tokens,
        host,
    } = error
    else {
        panic!("expected DeviceTooSmallWithOffload, got {error:?}");
    };
    assert_eq!(free, GIB);
    assert_eq!(available, GIB);
    assert_eq!(sequences, 1);
    assert_eq!(context_tokens, 32_768);
    let arena = plan_with(&config(), &rco_table(), &settings(32_768), inputs(16 * GIB))
        .unwrap()
        .arena_bytes;
    // What stays on the device is the arena the closest plan keeps and its staging ring, exactly.
    let (closest, _) = plan_closest(&config(), &rco_table(), &settings(32_768), inputs(GIB)).unwrap();
    assert!(closest.arena_bytes < arena);
    assert_eq!(weights_needed, closest.arena_bytes + closest.offload.staging_bytes());
    assert_eq!(state_needed, RCO_KV_32768 + 1280 * MIB + RCO_TRELLIS_SCRATCH_512);
    let message = PlanError::DeviceTooSmallWithOffload {
        weights_needed,
        state_needed,
        available,
        free,
        sequences,
        context_tokens,
        host,
    }
    .to_string();
    assert!(
        !message.contains("sequences"),
        "a plan of one sequence blames none: {message}"
    );
    assert!(message.contains(&weights_needed.to_string()), "{message}");
    assert!(message.contains(&available.to_string()), "{message}");
    assert!(message.contains("1024 MiB free on this GPU"), "{message}");
}

#[test]
fn a_device_that_is_not_known_gets_the_widest_trellis_split() {
    // `plan` does not know the device's multiprocessors, so it sizes the K split's partials for the widest split the
    // shapes allow: never less than a device's own.
    let config = config();
    let table = rco_table();
    let known = plan_with(&config, &table, &settings(32_768), inputs(16 * GIB)).unwrap();
    let unknown = plan(&config, &table, &settings(32_768), 16 * GIB).unwrap();
    assert!(unknown.scratch_bytes >= known.scratch_bytes);
}

#[test]
fn kv_spills_beyond_kv_cache_on_gpu_tokens_when_short() {
    let table = rco_table();
    let config = config();
    let mut settings = settings(131_072);
    settings.context.kv_cache_on_gpu_tokens = 32_768;
    let whole = plan_with(&config, &table, &settings, inputs(16 * GIB)).unwrap();
    let arena = whole.arena_bytes;
    // 512 pages, 128 on the device, 384 in host memory; the host pages are copied through one device region.
    let region = 384 * RCO_PAGE_BYTES;
    let spilled = region * 16;
    assert_eq!(spilled, 1_811_939_328);
    let kept = RCO_KV_32768 + region;
    let need_spilled = arena + kept + 1280 * MIB + RCO_TRELLIS_SCRATCH_512;
    let need_whole = arena + RCO_KV_131072 + 1280 * MIB + RCO_TRELLIS_SCRATCH_512;
    assert!(need_spilled < need_whole);

    // Room for the whole cache: nothing spills.
    let roomy = plan_with(&config, &table, &settings, inputs(need_whole)).unwrap();
    assert!(roomy.offload.is_empty());
    assert_eq!((roomy.kv_device_tokens, roomy.kv_host_tokens), (131_072, 0));

    // One byte short of that: the cache past 32768 tokens moves to the host.
    let short = plan_with(&config, &table, &settings, inputs(need_whole - 1)).unwrap();
    assert_eq!((short.kv_device_tokens, short.kv_host_tokens), (32_768, 98_304));
    assert_eq!(short.kv_device_bytes, kept);
    assert_eq!(short.kv_host_bytes, spilled);
    assert_eq!(short.device_bytes, need_spilled);

    // The boundary of the spilled plan.
    assert!(
        plan_with(&config, &table, &settings, inputs(need_spilled))
            .unwrap()
            .offload
            .is_empty()
    );
    // One byte short of that: the weights leave the device too, the embedding first, and the pages stay on the host.
    let deeper = plan_with(&config, &table, &settings, inputs(need_spilled - 1)).unwrap();
    assert_eq!(deeper.offload.host, ["text/token_embedding"]);
    assert_eq!(deeper.kv_host_bytes, spilled);

    // Host memory that cannot hold the pages leaves the weights to make room instead: the pages stay on the device.
    let mut host_short = inputs(need_whole - 1);
    host_short.host_pinned_bytes = Some(spilled - 1);
    let moved = plan_with(&config, &table, &settings, host_short).unwrap();
    assert_eq!((moved.kv_device_tokens, moved.kv_host_tokens), (131_072, 0));
    assert!(!moved.offload.is_empty());
    host_short.host_pinned_bytes = Some(spilled);
    let spilling = plan_with(&config, &table, &settings, host_short).unwrap();
    assert_eq!(spilling.kv_host_bytes, spilled);
    assert!(spilling.offload.is_empty());

    // A context that already fits in kv-cache-on-gpu-tokens has nothing to spill.
    settings.context.max_tokens = 32_768;
    settings.context.kv_cache_on_gpu_tokens = 65_536;
    let small_short = arena + RCO_KV_32768 + 1280 * MIB + RCO_TRELLIS_SCRATCH_512 - 1;
    let moved = plan_with(&config, &table, &settings, inputs(small_short)).unwrap();
    assert_eq!(moved.kv_host_tokens, 0);
    assert_eq!(moved.offload.host, ["text/token_embedding"]);
}

#[test]
fn the_chunk_control_slot_holds_whole_chunks_of_16_rows() {
    let config = config();
    let bytes = |rows| {
        let rows = WorkspaceRows { rows, logits_rows: 1 };
        slot_bytes(&config, BufferSlot::GdnChunkControl, rows)
    };
    // One 3,328-byte block per chunk per value head (48): a launch of 17 rows needs two chunks, not 17 * 208 bytes.
    assert_eq!(bytes(1), 48 * 3328);
    assert_eq!(bytes(16), 48 * 3328);
    assert_eq!(bytes(17), 2 * 48 * 3328);
    assert_eq!(bytes(2048), 128 * 48 * 3328);
    for rows in [1, 16, 17, 2048] {
        assert_eq!(bytes(rows), control_bytes(rows as u32, 48).unwrap());
    }
}

#[test]
fn workspace_sized_for_prefill_chunk() {
    let config = config();
    // The buffers at 512 rows, the logits at a verification's rows (8), and the input record
    // (the ids padded to 8 bytes, then one position).
    let rows = WorkspaceRows {
        rows: 512,
        logits_rows: 8,
    };
    assert_eq!(workspace_bytes(&config, rows), WORKSPACE_512);
    assert_eq!(slot_bytes(&config, BufferSlot::GateUp, rows), 512 * 2 * 17_408 * 2);
    assert_eq!(slot_bytes(&config, BufferSlot::GdnAlpha, rows), 512 * 48 * 4);
    assert_eq!(slot_bytes(&config, BufferSlot::Logits, rows), 8 * 248_320 * 2);
    assert_eq!(slot_bytes(&config, BufferSlot::TokenIds, rows), 512 * 4 + 8);
    assert_eq!(slot_bytes(&config, BufferSlot::GdnChunkControl, rows), 32 * 48 * 3328);
    // The plan sizes the workspace from batching.prefill-chunk-tokens.
    let mut settings = settings(32_768);
    settings.batching.prefill_chunk_tokens = Auto::Value(256);
    let plan = plan_with(&config, &rco_table(), &settings, inputs(16 * GIB)).unwrap();
    assert_eq!(plan.rows.rows, 256);
    assert_eq!(
        plan.workspace_bytes,
        workspace_bytes_with_records(
            &config,
            WorkspaceRows {
                rows: 256,
                logits_rows: plan.rows.logits_rows
            },
            input_records(4)
        )
    );
    assert!(plan.workspace_bytes < WORKSPACE_512_MTP4);
    assert_eq!(input_records(0), 2);
    assert_eq!(input_records(1), 2);
    assert_eq!(input_records(4), 5);
    // A quantum larger than the workspace is refused, and so is one that scores more rows than the logits hold.
    assert_eq!(rows.check(512), Ok(()));
    assert_eq!(
        rows.check(513),
        Err(WorkspaceError::TooManyRows {
            rows: 513,
            capacity: 512
        })
    );
    assert_eq!(rows.check_logits(8), Ok(()));
    assert!(rows.check_logits(9).is_err());
}

#[test]
fn gpu_limit_respected_and_gpu_reserve_not_used_by_the_dense_plan() {
    let table = rco_table();
    let config = config();
    let base = settings(32_768);
    let need = plan_with(&config, &table, &base, inputs(16 * GIB))
        .unwrap()
        .device_bytes;

    // The plan fits exactly what is free, with no gpu-reserve taken off (the device budget).
    assert!(
        plan_with(&config, &table, &base, inputs(need))
            .unwrap()
            .offload
            .is_empty()
    );
    assert_eq!(
        plan_with(&config, &table, &base, inputs(need - 1))
            .unwrap()
            .offload
            .host,
        ["text/token_embedding"]
    );
    let mut reserved = base.clone();
    reserved.memory.gpu_reserve = ByteSize::gib(8);
    assert!(
        plan_with(&config, &table, &reserved, inputs(need)).is_ok(),
        "gpu-reserve is a Flash-Next setting"
    );

    // The limit caps what is free, however much is.
    let mut limited = base.clone();
    limited.memory.gpu_limit = Auto::Value(ByteSize(need));
    assert!(plan_with(&config, &table, &limited, inputs(64 * GIB)).is_ok());
    limited.memory.gpu_limit = Auto::Value(ByteSize(need - 1));
    let offloaded = plan_with(&config, &table, &limited, inputs(64 * GIB)).unwrap();
    assert_eq!(offloaded.offload.host, ["text/token_embedding"]);
    limited.memory.gpu_limit = Auto::Value(ByteSize(GIB));
    let error = plan_with(&config, &table, &limited, inputs(64 * GIB)).unwrap_err();
    let PlanError::DeviceTooSmallWithOffload { available, free, .. } = error else {
        panic!("expected DeviceTooSmallWithOffload, got {error:?}");
    };
    assert_eq!(available, GIB);
    assert_eq!(free, 64 * GIB, "the free memory is reported as it was");
}

#[test]
fn the_runtime_reserve_is_a_setting_whose_auto_is_javas() {
    let table = rco_table();
    let config = config();
    let base = settings(32_768);
    let auto = plan_with(&config, &table, &base, inputs(16 * GIB)).unwrap();
    let mut stated = base.clone();
    stated.memory.runtime_reserve = Auto::Value(ByteSize::mib(1280));
    assert_eq!(
        plan_with(&config, &table, &stated, inputs(16 * GIB))
            .unwrap()
            .device_bytes,
        auto.device_bytes
    );

    stated.memory.runtime_reserve = Auto::Value(ByteSize::mib(2000));
    let larger = plan_with(&config, &table, &stated, inputs(16 * GIB)).unwrap();
    assert_eq!(larger.device_bytes, auto.device_bytes + 720 * MIB);
    assert!(
        !plan_with(&config, &table, &stated, inputs(larger.device_bytes - 1))
            .unwrap()
            .offload
            .is_empty()
    );
    // A reserve below what the settings make the runtime need is raised to it: the workspace, the decode scratch, the
    // first sequence's state and the MTP layer's cache are paid from the reserve and counted.
    stated.memory.runtime_reserve = Auto::Value(ByteSize(0));
    let none = plan_with(&config, &table, &stated, inputs(16 * GIB)).unwrap();
    assert_eq!(none.runtime_reserve_bytes, reserve_demand(&none));
    assert_eq!(
        none.device_bytes,
        auto.device_bytes - 1280 * MIB + none.runtime_reserve_bytes
    );
}

/// What the runtime reserve pays for in a plan, from the pieces that allocate it.
fn reserve_demand(plan: &ResidencyPlan) -> u64 {
    let config = config();
    plan.workspace_bytes
        + plan.decode_scratch_bytes
        + footprint::first_sequence_bytes(plan, &config)
        + footprint::mtp_cache_bytes_of(plan, &config)
        + DEFAULT_RUNTIME_HEADROOM_BYTES
}

/// The device bytes that hold `big` with the reserve at its default: `big`'s bytes less what the reserve was raised by.
fn counted_before(big: &ResidencyPlan) -> u64 {
    big.device_bytes - (big.runtime_reserve_bytes - DEFAULT_RUNTIME_RESERVE_BYTES)
}

/// Whether `settings` are planned against `device_free` and a host that holds nothing: the plan is admitted whole on
/// the device or refused, it cannot offload.
fn admitted_on(settings: &Settings, device_free: u64) -> bool {
    let mut inputs = inputs(device_free);
    inputs.host_pinned_bytes = Some(0);
    plan_with(&config(), &rco_table(), settings, inputs).is_ok()
}

#[test]
fn the_defaults_keep_the_default_reserve() {
    for tokens in [4096, 32_768, 131_072] {
        let plan = plan_with(&config(), &rco_table(), &settings(tokens), inputs(64 * GIB)).unwrap();
        assert_eq!(
            plan.runtime_reserve_bytes, DEFAULT_RUNTIME_RESERVE_BYTES,
            "{tokens} tokens"
        );
        assert!(
            reserve_demand(&plan) <= DEFAULT_RUNTIME_RESERVE_BYTES,
            "{tokens} tokens"
        );
    }
}

#[test]
fn the_mtp_cache_of_a_long_bf16_context_is_counted_and_a_device_it_overflows_is_refused_when_the_host_cannot_take_the_weights()
 {
    let mut long = settings(262_144);
    long.context.kv_cache_format = Auto::Value(KvFormat::Bf16);
    long.context.kv_cache_on_gpu_tokens = 262_144;
    let big = plan_with(&config(), &rco_table(), &long, inputs(64 * GIB)).unwrap();
    let mtp = footprint::mtp_cache_bytes_of(&big, &config());
    assert!(mtp > 1000 * MIB, "the layer's cache at 262144 tokens is {mtp}");
    assert!(big.runtime_reserve_bytes > DEFAULT_RUNTIME_RESERVE_BYTES);
    assert_eq!(big.runtime_reserve_bytes, reserve_demand(&big));
    assert!(admitted_on(&long, big.device_bytes));
    // Enough for everything but the reserve's growth: refused resident now.
    assert!(!admitted_on(&long, counted_before(&big)));
}

#[test]
fn a_raised_reserve_keeps_the_headroom_above_the_claims_so_a_device_of_the_plans_bytes_still_starts() {
    let mut long = settings(262_144);
    long.context.kv_cache_format = Auto::Value(KvFormat::Bf16);
    long.context.kv_cache_on_gpu_tokens = 262_144;
    let with_headroom = |headroom: Option<u64>, device_free: u64| {
        let mut stated = long.clone();
        stated.memory.runtime_headroom = headroom.map_or(Auto::Auto, |bytes| Auto::Value(ByteSize(bytes)));
        let mut inputs = inputs(device_free);
        inputs.host_pinned_bytes = Some(0);
        plan_with(&config(), &rco_table(), &stated, inputs)
    };
    let bare = with_headroom(Some(0), 64 * GIB).unwrap();
    let plan = with_headroom(None, 64 * GIB).unwrap();
    // What the startup's claims take is the demand without the headroom; the raised reserve leaves the headroom.
    let claims = reserve_demand(&plan) - DEFAULT_RUNTIME_HEADROOM_BYTES;
    assert_eq!(bare.runtime_reserve_bytes, claims);
    assert_eq!(plan.runtime_reserve_bytes - claims, DEFAULT_RUNTIME_HEADROOM_BYTES);
    assert_eq!(plan.device_bytes - bare.device_bytes, DEFAULT_RUNTIME_HEADROOM_BYTES);
    // A device of exactly the bytes the plan made without the headroom is refused once it is kept.
    assert!(with_headroom(Some(0), bare.device_bytes).is_ok());
    assert!(with_headroom(None, bare.device_bytes).is_err());
    assert!(with_headroom(None, plan.device_bytes).is_ok());
    // The headroom is a setting.
    let small = with_headroom(Some(64 * MIB), 64 * GIB).unwrap();
    assert_eq!(small.runtime_reserve_bytes - claims, 64 * MIB);
}

#[test]
fn the_automatic_headroom_grows_with_the_device_multiprocessors_and_never_falls_below_the_default() {
    assert_eq!(auto_runtime_headroom(Some(70)), DEFAULT_RUNTIME_HEADROOM_BYTES);
    assert_eq!(auto_runtime_headroom(Some(140)), 2 * DEFAULT_RUNTIME_HEADROOM_BYTES);
    assert_eq!(auto_runtime_headroom(None), DEFAULT_RUNTIME_HEADROOM_BYTES);
    // A narrower device keeps the measured figure; an odd count rounds up.
    assert_eq!(auto_runtime_headroom(Some(10)), DEFAULT_RUNTIME_HEADROOM_BYTES);
    assert_eq!(
        auto_runtime_headroom(Some(71)),
        (DEFAULT_RUNTIME_HEADROOM_BYTES * 71).div_ceil(70)
    );
    // The plan resolves `auto` from its inputs' count.
    let mut long = settings(262_144);
    long.context.kv_cache_format = Auto::Value(KvFormat::Bf16);
    long.context.kv_cache_on_gpu_tokens = 262_144;
    // Other terms follow the count too, so the headroom is what `auto` adds to the same plan with none.
    let headroom_on = |multiprocessors: Option<u32>| {
        let reserve = |headroom: Auto<ByteSize>| {
            let mut stated = long.clone();
            stated.memory.runtime_headroom = headroom;
            let mut inputs = inputs(64 * GIB);
            inputs.multiprocessors = multiprocessors;
            plan_with(&config(), &rco_table(), &stated, inputs)
                .unwrap()
                .runtime_reserve_bytes
        };
        reserve(Auto::Auto) - reserve(Auto::Value(ByteSize(0)))
    };
    assert_eq!(headroom_on(Some(70)), DEFAULT_RUNTIME_HEADROOM_BYTES);
    assert_eq!(headroom_on(Some(140)), 2 * DEFAULT_RUNTIME_HEADROOM_BYTES);
    assert_eq!(headroom_on(None), DEFAULT_RUNTIME_HEADROOM_BYTES);
}

#[test]
fn a_plans_prefill_fold_state_is_the_same_on_every_device_and_none_under_exact_numerics() {
    let partials = |multiprocessors: Option<u32>, exact_numerics: bool| {
        let mut inputs = inputs(64 * GIB);
        inputs.multiprocessors = multiprocessors;
        inputs.exact_numerics = exact_numerics;
        plan_with(&config(), &rco_table(), &settings(8192), inputs)
            .unwrap()
            .prefill_partials_bytes
    };
    let unknown = partials(None, false);
    assert!(unknown > 0);
    for count in [1, 70, 170, 256, 1000] {
        assert_eq!(partials(Some(count), false), unknown, "{count} multiprocessors");
    }
    assert_eq!(partials(None, true), 0);
    assert_eq!(partials(Some(170), true), 0);
}

#[test]
fn a_reserve_the_setting_already_covers_is_not_raised_by_the_headroom() {
    let plan = plan_with(&config(), &rco_table(), &settings(8192), inputs(64 * GIB)).unwrap();
    assert_eq!(plan.runtime_reserve_bytes, DEFAULT_RUNTIME_RESERVE_BYTES);
    assert!(reserve_demand(&plan) <= DEFAULT_RUNTIME_RESERVE_BYTES);
}

#[test]
fn a_plan_without_the_mtp_layer_counts_no_mtp_cache() {
    let table = rco_table_without(|name| name.starts_with("mtp/"));
    let mut config = config();
    config.mtp_layer_count = 0;
    let mut long = settings(262_144);
    long.context.kv_cache_format = Auto::Value(KvFormat::Bf16);
    long.context.kv_cache_on_gpu_tokens = 262_144;
    let plan = plan_with(&config, &table, &long, inputs(64 * GIB)).unwrap();
    assert_eq!(plan.draft_depth, 0);
    assert_eq!(footprint::mtp_cache_bytes_of(&plan, &config), 0);
    assert_eq!(plan.runtime_reserve_bytes, DEFAULT_RUNTIME_RESERVE_BYTES);
    assert!(reserve_demand(&plan) < DEFAULT_RUNTIME_RESERVE_BYTES);
}

fn names_a_draft_object(plan: &ResidencyPlan) -> bool {
    plan.device
        .iter()
        .any(|placed| placed.name.starts_with("mtp/") || placed.name.starts_with("text/draft_head"))
}

#[test]
fn speculation_none_plans_no_drafts_and_no_draft_tensors_on_an_mtp_artifact() {
    let mut none = settings(8192);
    none.speculation.mode = SpeculationMode::None;
    let plan = plan_with(&config(), &rco_table(), &none, inputs(64 * GIB)).unwrap();
    assert_eq!(plan.draft_depth, 0);
    assert_eq!(plan.profile.speculation, Speculation::None);
    assert!(!names_a_draft_object(&plan));
    assert_eq!(footprint::mtp_cache_bytes_of(&plan, &config()), 0);
}

#[test]
fn speculation_follows_the_artifact_unless_the_setting_says_none() {
    let plan = plan_with(&config(), &rco_table(), &settings(8192), inputs(64 * GIB)).unwrap();
    assert_eq!(plan.draft_depth, 4);
    assert_eq!(plan.profile.speculation, Speculation::Mtp);
    assert!(names_a_draft_object(&plan));
    assert_eq!(SpeculationMode::default(), SpeculationMode::Artifact);
}

#[test]
fn an_artifact_with_heads_and_no_stored_depth_loads_with_none_and_is_refused_without_it() {
    let mixed = ArtifactProfile {
        quantization: Quantization::Mixed,
        compressed: false,
        speculation: Speculation::Mtp,
        draft_depth: None,
        has_mtp: true,
        has_dflash2: false,
    };
    assert!(matches!(mixed.speculative_depth(), Err(PlanError::Inventory(_))));
    let artifact = Path::new("model.edrl");
    let none = mixed.under(SpeculationMode::None, artifact).unwrap();
    assert_eq!(none.speculative_depth().unwrap(), 0);
    assert!(!none.uploads("mtp/layer/mlp/down") && !none.uploads("text/draft_head"));
    assert_eq!(mixed.under(SpeculationMode::Artifact, artifact).unwrap(), mixed);
}

#[test]
fn the_first_scratch_region_is_the_larger_of_the_trellis_and_the_native_scratch() {
    let table = rco_table();
    let plan = plan_with(&config(), &table, &settings(4096), inputs(64 * GIB)).unwrap();
    let native = plan
        .device
        .iter()
        .filter(|placement| placement.format == WeightFormat::Nvfp4)
        .map(|placement| {
            nvfp4_native_scratch_bytes(
                plan.rows.rows,
                placement.shape[1],
                placement.shape[0],
                skinny_target_ctas(70),
            )
        })
        .max()
        .unwrap();
    assert!(native > 0);
    assert!(plan.scratch_bytes >= native);
    // On this artifact the trellis routes' scratch is the larger: the figures of the plan are the ones it always had.
    assert_eq!(plan.scratch_bytes, RCO_TRELLIS_SCRATCH_512);
}

#[test]
fn a_larger_prefill_chunk_counts_its_workspace_and_a_device_that_cannot_hold_it_is_refused_when_the_host_cannot_take_the_weights()
 {
    let mut chunked = settings(32_768);
    chunked.batching.prefill_chunk_tokens = Auto::Value(2048);
    let big = plan_with(&config(), &rco_table(), &chunked, inputs(64 * GIB)).unwrap();
    assert!(big.runtime_reserve_bytes > DEFAULT_RUNTIME_RESERVE_BYTES);
    assert_eq!(big.runtime_reserve_bytes, reserve_demand(&big));
    assert!(admitted_on(&chunked, big.device_bytes));
    assert!(!admitted_on(&chunked, counted_before(&big)));
}

#[test]
fn a_table_that_is_not_the_model_is_refused_before_anything_else() {
    let table = rco_table_without(|name| name == "text/layers/10/mlp/down");
    let error = plan(&config(), &table, &settings(32_768), 16 * GIB).unwrap_err();
    assert!(matches!(error, PlanError::Inventory(_)), "{error:?}");
    assert!(error.to_string().contains("text/layers/10/mlp/down"), "{error}");

    let table = rco_table_without(|name| name.ends_with("layers/3/mlp/down.suh"));
    let error = plan(&config(), &table, &settings(32_768), 16 * GIB).unwrap_err();
    assert!(error.to_string().contains("missing its companion"), "{error}");

    let mut too_long = settings(262_145);
    too_long.context.kv_cache_on_gpu_tokens = 1;
    let error = plan(&config(), &rco_table(), &too_long, 16 * GIB).unwrap_err();
    assert!(matches!(error, PlanError::Setting(_)), "{error:?}");
}

#[test]
fn the_cache_format_follows_the_artifact_unless_the_settings_choose() {
    let table = rco_table();
    let config = config();
    let mut settings = settings(4096);
    let auto = plan(&config, &table, &settings, 16 * GIB).unwrap();
    assert_eq!(auto.kv_format, KvFormat::Nvfp4);
    settings.context.kv_cache_format = Auto::Value(KvFormat::Bf16);
    let bf16 = plan(&config, &table, &settings, 16 * GIB).unwrap();
    assert_eq!(bf16.kv_format, KvFormat::Bf16);
    // 512-byte head rows: 16 layers x 16 pages x 2 planes x 256 x 512 x 4 heads.
    assert_eq!(bf16.kv_device_bytes, 16 * 16 * 2 * 256 * 512 * 4);
    assert_eq!(auto.kv_device_bytes, 16 * 16 * 2 * 256 * 144 * 4);
}

fn with_sequences(device_free: u64, sequences: usize) -> PlanInputs {
    PlanInputs {
        sequences,
        ..inputs(device_free)
    }
}

/// The device bytes each sequence beyond the first takes in the RCO plan (it drafts 4 tokens a step), besides its cache.
fn extra_of(plan: &ResidencyPlan) -> u64 {
    footprint::extra_sequence_bytes(
        &config(),
        plan.kv_format,
        plan.max_context_tokens as u64,
        1 + plan.draft_depth as u64,
        true,
        plan.rows.rows,
    ) + plan.prefill_partials_bytes
}

#[test]
fn a_plan_of_one_sequence_is_the_plan_that_knew_none() {
    let (config, table) = (config(), rco_table());
    let one = plan_with(&config, &table, &settings(131_072), with_sequences(16 * GIB, 1)).unwrap();
    let unaware = PlanInputs {
        multiprocessors: None,
        exact_numerics: false,
        ..with_sequences(16 * GIB, 1)
    };
    assert_eq!(
        plan(&config, &table, &settings(131_072), 16 * GIB).unwrap(),
        plan_with(&config, &table, &settings(131_072), unaware).unwrap()
    );
    assert_eq!(one.sequences, 1);
    assert_eq!(one.extra_sequence_bytes, 0);
    assert_eq!(
        one.device_bytes,
        one.arena_bytes + RCO_KV_131072 + 1280 * MIB + RCO_TRELLIS_SCRATCH_512
    );
    assert_eq!(one.kv_device_bytes, RCO_KV_131072);
}

#[test]
fn a_plan_of_no_sequence_is_refused() {
    let error = plan_with(&config(), &rco_table(), &settings(32_768), with_sequences(16 * GIB, 0)).unwrap_err();
    assert!(matches!(error, PlanError::Setting(_)), "{error:?}");
}

#[test]
fn each_sequence_adds_its_cache_and_its_state() {
    let (config, table) = (config(), rco_table());
    let settings = settings(32_768);
    let one = plan_with(&config, &table, &settings, with_sequences(16 * GIB, 1)).unwrap();
    let four = plan_with(&config, &table, &settings, with_sequences(16 * GIB, 4)).unwrap();
    let extra = extra_of(&four);
    assert!(extra > 0);
    assert_eq!(four.sequences, 4);
    assert_eq!(four.extra_sequence_bytes, extra);
    // What is shared does not grow, but the workspace's input records (each sequence has records of its own), which the runtime reserve holds.
    assert_eq!(four.arena_bytes, one.arena_bytes);
    let records = input_records(four.draft_depth);
    let records_of = |count: u64| workspace_bytes_with_records(&config, four.rows, count * records);
    assert_eq!(
        one.workspace_bytes,
        workspace_bytes_with_records(&config, one.rows, records)
    );
    assert_eq!(four.workspace_bytes, records_of(4));
    assert!(four.workspace_bytes > one.workspace_bytes);
    assert_eq!(four.scratch_bytes, one.scratch_bytes);
    // Each sequence's cache is the one sequence's.
    assert_eq!(four.kv_device_bytes, one.kv_device_bytes);
    assert_eq!(four.device_bytes, one.device_bytes + 3 * (RCO_KV_32768 + extra));
    assert_eq!(four.location_bytes().device, four.device_bytes);
}

#[test]
fn the_boundary_of_a_plan_of_several_sequences_and_what_the_refusal_says() {
    let (config, table) = (config(), rco_table());
    let settings = settings(32_768);
    let need = plan_with(&config, &table, &settings, with_sequences(16 * GIB, 3))
        .unwrap()
        .device_bytes;
    assert!(plan_with(&config, &table, &settings, with_sequences(need, 3)).is_ok());
    // One byte short: the embedding leaves the device.
    let offloaded = plan_with(&config, &table, &settings, with_sequences(need - 1, 3)).unwrap();
    assert_eq!(offloaded.offload.host, ["text/token_embedding"]);
    let error = plan_with(&config, &table, &settings, with_sequences(GIB, 3)).unwrap_err();
    assert!(
        matches!(error, PlanError::DeviceTooSmallWithOffload { sequences: 3, .. }),
        "{error:?}"
    );
    let message = error.to_string();
    assert!(message.contains("or fewer sequences"), "{message}");
    assert!(message.contains("batching.max-sequences"), "{message}");
    assert!(message.contains("context.max-tokens"), "{message}");
    // The same device holds one sequence.
    assert!(plan_with(&config, &table, &settings, with_sequences(need - 1, 1)).is_ok());
}

#[test]
fn the_host_pages_of_every_sequence_must_fit_the_host() {
    let (config, table) = (config(), rco_table());
    let mut settings = settings(131_072);
    settings.context.kv_cache_on_gpu_tokens = 32_768;
    let spilled = 1_811_939_328;
    let two_need = {
        let whole = plan_with(&config, &table, &settings, with_sequences(64 * GIB, 2)).unwrap();
        // Room for the whole caches of both sequences: nothing spills.
        assert_eq!(whole.kv_host_bytes, 0);
        whole.device_bytes - 1
    };
    let mut host = with_sequences(two_need, 2);
    host.host_pinned_bytes = Some(2 * spilled - 1);
    // The pages of both sequences do not fit the host: they stay on the device and the weights make the room.
    let moved = plan_with(&config, &table, &settings, host).unwrap();
    assert_eq!(moved.kv_host_bytes, 0);
    assert!(!moved.offload.is_empty());
    host.host_pinned_bytes = Some(2 * spilled);
    let plan = plan_with(&config, &table, &settings, host).unwrap();
    assert_eq!(plan.kv_host_bytes, 2 * spilled);
    assert_eq!(plan.kv_host_tokens, 98_304);
}

#[test]
fn the_most_sequences_that_fit_is_found_and_one_more_does_not_fit() {
    let (config, table) = (config(), rco_table());
    let settings = settings(32_768);
    let one = plan_with(&config, &table, &settings, with_sequences(16 * GIB, 1)).unwrap();
    let extra = extra_of(&plan_with(&config, &table, &settings, with_sequences(16 * GIB, 2)).unwrap());
    let each = RCO_KV_32768 + extra;
    // Room for 5 sequences and a byte short of a sixth.
    let free = one.device_bytes + 4 * each + each - 1;
    assert_eq!(sequences_for(&config, &table, &settings, inputs(free), 1000), Ok(5));
    assert!(plan_with(&config, &table, &settings, with_sequences(free, 5)).is_ok());
    assert!(
        !plan_with(&config, &table, &settings, with_sequences(free, 6))
            .unwrap()
            .offload
            .is_empty(),
        "a sixth sequence is made room for by offloading weights"
    );
    // The cap wins when more would fit, and a cap below 1 is 1.
    assert_eq!(sequences_for(&config, &table, &settings, inputs(free), 3), Ok(3));
    assert_eq!(sequences_for(&config, &table, &settings, inputs(free), 0), Ok(1));
    assert_eq!(sequences_for(&config, &table, &settings, inputs(64 * GIB), 7), Ok(7));
    // Exactly one fits.
    assert_eq!(
        sequences_for(&config, &table, &settings, inputs(one.device_bytes), 7),
        Ok(1)
    );
    // The `sequences` of the inputs is not read.
    assert_eq!(
        sequences_for(&config, &table, &settings, with_sequences(free, 9), 1000),
        Ok(5)
    );
}

#[test]
fn a_device_too_small_for_one_sequence_is_refused_not_given_one() {
    let (config, table) = (config(), rco_table());
    let error = sequences_for(&config, &table, &settings(32_768), inputs(GIB), 7).unwrap_err();
    assert!(
        matches!(error, PlanError::DeviceTooSmallWithOffload { sequences: 1, .. }),
        "{error:?}"
    );
}

#[test]
fn more_sequences_fit_when_each_keeps_part_of_its_cache_on_the_host() {
    let (config, table) = (config(), rco_table());
    let mut whole = settings(131_072);
    let one = plan_with(&config, &table, &whole, with_sequences(16 * GIB, 1)).unwrap();
    let free = one.device_bytes + 2 * (RCO_KV_131072 + extra_of(&one));
    let on_device = sequences_for(&config, &table, &whole, inputs(free), 16).unwrap();
    whole.context.kv_cache_on_gpu_tokens = 32_768;
    let spilled = sequences_for(&config, &table, &whole, inputs(free), 16).unwrap();
    assert!(
        spilled > on_device,
        "{spilled} sequences with host pages, {on_device} without"
    );
}

#[test]
fn an_explicit_count_is_the_count_and_zero_is_the_most_that_fit() {
    let (config, table) = (config(), rco_table());
    let mut settings = settings(32_768);
    let roomy = inputs(16 * GIB);
    settings.batching.max_sequences = 3;
    assert_eq!(resolve_sequences(&config, &table, &settings, roomy), Ok(3));
    // An explicit count is not judged here: the plan refuses it with the bytes it needed.
    settings.batching.max_sequences = 100_000;
    assert_eq!(resolve_sequences(&config, &table, &settings, inputs(GIB)), Ok(100_000));

    settings.batching.max_sequences = 0;
    // The cap is the rows a pass holds over a verification's rows: 512 / (1 + 4 drafts).
    assert_eq!(
        resolve_sequences(&config, &table, &settings, inputs(1024 * GIB)),
        Ok(102)
    );
    settings.batching.max_tokens_per_pass = Auto::Value(20);
    assert_eq!(resolve_sequences(&config, &table, &settings, inputs(1024 * GIB)), Ok(4));
    settings.batching.max_tokens_per_pass = Auto::Value(1);
    assert_eq!(resolve_sequences(&config, &table, &settings, inputs(1024 * GIB)), Ok(1));
    // A pass cannot hold more rows than a prefill chunk.
    settings.batching.max_tokens_per_pass = Auto::Value(5000);
    assert_eq!(
        resolve_sequences(&config, &table, &settings, inputs(1024 * GIB)),
        Ok(102)
    );
    // Limited by the device.
    settings.batching.max_tokens_per_pass = Auto::Auto;
    let one = plan_with(&config, &table, &settings, with_sequences(16 * GIB, 1)).unwrap();
    let each = RCO_KV_32768 + extra_of(&one);
    assert_eq!(
        resolve_sequences(&config, &table, &settings, inputs(one.device_bytes + 2 * each)),
        Ok(3)
    );
}

#[test]
fn the_extra_state_of_a_sequence_without_drafts_is_its_gdn_state_scratch_and_selections() {
    let config = config();
    let plain = footprint::extra_sequence_bytes(&config, KvFormat::Nvfp4, 32_768, 0, false, 512);
    let selections = 2 * 8;
    // Without verification the state is the recurrent and convolution state of each GDN layer, nothing more.
    let convolution = (config.gdn_query_key_width() + config.gdn_value_width()) as u64
        * (config.linear_conv_kernel_dim as u64 - 1)
        * 2;
    let recurrent = config.linear_num_value_heads as u64
        * config.linear_key_head_dim as u64
        * config.linear_value_head_dim as u64
        * 4;
    assert_eq!(
        footprint::gdn_bytes(&config, 0),
        config.gdn_layers() as u64 * (recurrent + convolution)
    );
    assert_eq!(
        plain,
        footprint::gdn_bytes(&config, 0)
            + footprint::decode_scratch_bytes(config.num_attention_heads as u64, 1)
            + selections
    );
    let verified = 5;
    let drafting = footprint::extra_sequence_bytes(&config, KvFormat::Nvfp4, 32_768, verified, true, 512);
    let hidden = config.hidden_size as u64;
    // 6 selections of 5 rows' keys: the drafts and two more.
    assert_eq!(
        drafting,
        footprint::gdn_bytes(&config, verified)
            + footprint::decode_scratch_bytes(config.num_attention_heads as u64, 8)
            + 6 * verified * 8
            + 512 * hidden * 2
            + hidden * 2
            + 4 * 17
            + 128 * footprint::page_bytes(&config, KvFormat::Nvfp4)
    );
    // The seed rows are a prefill chunk's, and the MTP cache follows the context.
    let longer = footprint::extra_sequence_bytes(&config, KvFormat::Nvfp4, 65_536, verified, true, 1024);
    assert_eq!(
        longer - drafting,
        512 * hidden * 2 + 128 * footprint::page_bytes(&config, KvFormat::Nvfp4)
    );
}

#[test]
fn the_prefix_cache_arena_is_granted_only_the_host_room_left_over() {
    let (config, table) = (config(), rco_table());
    let mut settings = settings(131_072);
    settings.prefix_cache.size = ByteSize::gib(1);
    let granted = |settings: &Settings, host: u64| {
        let mut inputs = inputs(64 * GIB);
        inputs.host_pinned_bytes = Some(host);
        plan_with(&config, &table, settings, inputs).unwrap().prefix_cache_bytes
    };
    assert_eq!(granted(&settings, u64::MAX), GIB);
    // A host too small for the whole arena grants what is left of it, and the plan is still made.
    let shrunk = granted(&settings, GIB - 1);
    assert!(shrunk > 0 && shrunk < GIB, "{shrunk}");
    assert_eq!(granted(&settings, 0), 0);
    assert_eq!(granted(&settings, GIB), GIB);
    settings.prefix_cache.size = ByteSize(0);
    assert_eq!(granted(&settings, u64::MAX), 0);
}

#[test]
fn a_plan_of_several_sequences_sizes_the_logits_for_a_pass_and_counts_them() {
    let (config, table) = (config(), rco_table());
    let settings = settings(32_768);
    let one = plan_with(&config, &table, &settings, with_sequences(16 * GIB, 1)).unwrap();
    let four = plan_with(&config, &table, &settings, with_sequences(16 * GIB, 4)).unwrap();
    let verified = 1 + one.draft_depth as u64;
    assert!(one.draft_depth > 0);
    assert!(one.rows.logits_rows >= verified && one.rows.logits_rows < four.rows.logits_rows);
    assert_eq!(one.rows.logits_rows, 8, "one sequence is sized as it always was");
    assert_eq!(one.pass_parts, 1);
    assert_eq!(four.pass_parts, 4);
    assert_eq!(four.pass_rows as u64, 4 * verified);
    assert_eq!(four.rows.logits_rows, four.pass_rows as u64);
    assert_eq!(one.rows.rows, four.rows.rows);
    // The workspace the plan counts is the one that holds those rows.
    assert!(
        four.workspace_bytes > workspace_bytes_with_records(&config, one.rows, 4 * input_records(four.draft_depth))
    );
}

#[test]
fn an_artifact_with_the_dflash2_drafter_plans_its_drafts_its_weights_and_its_state() {
    let config = dflash2_config();
    let table = dflash2_table_without(true, |_| false);
    let plan = plan_with(&config, &table, &settings(32_768), inputs(40 * GIB)).unwrap();
    assert_eq!(plan.profile.speculation, Speculation::Dflash2);
    assert_eq!(plan.draft_depth, 6);
    // The drafter's weights are on the device, and the MTP layer's, which the artifact also holds, are not.
    assert!(plan.placement("dflash2/fc").is_some());
    assert!(plan.device.iter().all(|placement| !placement.name.starts_with("mtp/")));
    // No MTP cache is planned; the drafter's buffers are paid for by the sequence's state.
    assert_eq!(footprint::mtp_cache_bytes_of(&plan, &config), 0);
    let drafter = footprint::drafter_bytes(&config, plan.profile.speculation, plan.draft_depth, plan.rows.rows);
    let shape = config.dflash2.as_ref().unwrap();
    let rings = 2 * (shape.layers * shape.sliding_window * shape.kv_width() * 2) as u64;
    assert!(
        drafter > rings,
        "{drafter} bytes cannot hold the {rings} bytes of rings and the tap rows"
    );
    let plain = plan_with(&config, &table, &with_speculation_none(32_768), inputs(40 * GIB)).unwrap();
    assert_eq!(
        footprint::drafter_bytes(&config, plain.profile.speculation, plain.draft_depth, 512),
        0
    );
    assert!(plan.runtime_reserve_bytes >= plain.runtime_reserve_bytes);
}

fn with_speculation_none(tokens: u32) -> Settings {
    let mut none = settings(tokens);
    none.speculation.mode = SpeculationMode::None;
    none
}

/// The plan of the RCO artifact with a stored draft depth of `depth`, for `sequences` sequences.
fn plan_of_depth(depth: u8, sequences: usize) -> ResidencyPlan {
    let mut config = config();
    config.draft_depth = Some(depth);
    plan_with(
        &config,
        &rco_table(),
        &settings(8192),
        with_sequences(64 * GIB, sequences),
    )
    .unwrap()
}

#[test]
fn a_stored_draft_depth_above_what_drafting_uses_sizes_the_plan_like_the_deepest_one_drafting_uses() {
    let seven = plan_of_depth(7, 3);
    let sixteen = plan_of_depth(16, 3);
    assert_eq!(seven.draft_depth, 7);
    assert_eq!(sixteen.draft_depth, 7);
    assert_eq!(sixteen.verified_rows(), seven.verified_rows());
    assert_eq!(sixteen.workspace_bytes, seven.workspace_bytes);
    assert_eq!(sixteen.extra_sequence_bytes, seven.extra_sequence_bytes);
    assert_eq!(sixteen.device_bytes, seven.device_bytes);
    assert_eq!(sixteen.rows, seven.rows);
    let mut deep = config();
    deep.draft_depth = Some(16);
    let profile = ArtifactProfile::of(&rco_table(), &deep).unwrap();
    assert_eq!(
        profile.speculative_depth().unwrap(),
        7,
        "the artifact's depth is not refused"
    );
}

#[test]
fn a_stored_draft_depth_within_what_drafting_uses_is_unchanged() {
    for depth in [3u8, 7] {
        let plan = plan_of_depth(depth, 2);
        assert_eq!(plan.draft_depth, usize::from(depth));
        assert_eq!(plan.verified_rows(), 1 + u64::from(depth));
    }
    assert!(plan_of_depth(3, 2).workspace_bytes < plan_of_depth(7, 2).workspace_bytes);
}

fn is_mtp_object(name: &str) -> bool {
    name.starts_with("mtp/") || name.starts_with("text/draft_head")
}

/// The four object sets a drafter choice meets: MTP only, DFlash2 only, both, neither.
fn drafter_sets() -> [(&'static str, TensorTable); 4] {
    [
        ("mtp", rco_table()),
        ("dflash2", dflash2_table_without(true, is_mtp_object)),
        ("both", dflash2_table_without(true, |_| false)),
        ("neither", rco_table_without(is_mtp_object)),
    ]
}

#[test]
fn the_speculation_mode_chooses_the_drafter_the_artifact_holds_or_is_refused() {
    use Speculation::{Dflash2, Mtp, None as NoDrafter};
    use SpeculationMode as Mode;
    let config = dflash2_config();
    let artifact = Path::new("both.edrl");
    // Per set: the choice under artifact, mtp and dflash2 (`None` is a refusal).
    let expected = [
        ("mtp", [Some(Mtp), Some(Mtp), None]),
        ("dflash2", [Some(Dflash2), None, Some(Dflash2)]),
        ("both", [Some(Dflash2), Some(Mtp), Some(Dflash2)]),
        ("neither", [Some(NoDrafter), None, None]),
    ];
    for ((name, table), (named, choices)) in drafter_sets().iter().zip(expected) {
        assert_eq!(*name, named);
        for (mode, choice) in [Mode::Artifact, Mode::Mtp, Mode::Dflash2].into_iter().zip(choices) {
            let profile = ArtifactProfile::of(table, &config).unwrap().under(mode, artifact);
            match (profile, choice) {
                (Ok(profile), Some(speculation)) => assert_eq!(profile.speculation, speculation, "{name} {mode:?}"),
                (Err(PlanError::Drafter { artifact: file, .. }), None) => assert_eq!(file, artifact, "{name}"),
                (other, choice) => panic!("{name} {mode:?}: {other:?}, expected {choice:?}"),
            }
        }
    }
}

#[test]
fn a_refused_drafter_choice_names_the_setting_the_value_and_the_file() {
    let config = dflash2_config();
    let table = rco_table();
    let refusal = ArtifactProfile::of(&table, &config)
        .unwrap()
        .under(SpeculationMode::Dflash2, Path::new("only-mtp.edrl"))
        .unwrap_err()
        .to_string();
    assert!(
        refusal.contains("speculation.mode") && refusal.contains("dflash2") && refusal.contains("only-mtp.edrl"),
        "{refusal}"
    );
}

#[test]
fn choosing_mtp_on_an_artifact_with_both_plans_no_dflash2_object() {
    let config = dflash2_config();
    let table = dflash2_table_without(true, |_| false);
    let mut mtp = settings(8192);
    mtp.speculation.mode = SpeculationMode::Mtp;
    let plan = plan_with(&config, &table, &mtp, inputs(64 * GIB)).unwrap();
    assert_eq!(plan.profile.speculation, Speculation::Mtp);
    assert_eq!(plan.draft_depth, 4);
    assert!(names_a_draft_object(&plan));
    assert!(plan.device.iter().all(|placed| !placed.name.starts_with("dflash2/")));
    let mut dflash2 = settings(8192);
    dflash2.speculation.mode = SpeculationMode::Dflash2;
    let plan = plan_with(&config, &table, &dflash2, inputs(64 * GIB)).unwrap();
    assert!(plan.placement("dflash2/fc").is_some());
    assert!(plan.device.iter().all(|placed| !is_mtp_object(&placed.name)));
}

#[test]
fn the_planner_refuses_a_drafter_the_artifact_lacks() {
    let mut dflash2 = settings(8192);
    dflash2.speculation.mode = SpeculationMode::Dflash2;
    let error = plan_with(&config(), &rco_table(), &dflash2, inputs(64 * GIB)).unwrap_err();
    assert!(
        matches!(error, PlanError::Drafter { value: "dflash2", .. }),
        "{error:?}"
    );
}

#[test]
fn a_drafter_is_named_as_the_settings_and_reports_spell_it() {
    assert_eq!(
        [Speculation::None, Speculation::Mtp, Speculation::Dflash2].map(Speculation::name),
        ["none", "mtp", "dflash2"]
    );
}

#[test]
fn a_stored_depth_above_the_verified_most_is_reported_as_capped_for_mtp_only() {
    let profile = |depth: u8, speculation| ArtifactProfile {
        quantization: Quantization::Nvfp4,
        compressed: false,
        speculation,
        draft_depth: Some(depth),
        has_mtp: true,
        has_dflash2: false,
    };
    assert_eq!(profile(9, Speculation::Mtp).capped_depth(), Some((9, 7)));
    assert_eq!(profile(7, Speculation::Mtp).capped_depth(), None);
    assert_eq!(profile(9, Speculation::None).capped_depth(), None);
}

#[test]
fn a_refusal_names_the_drafter_without_a_stray_article() {
    let refusal = ArtifactProfile::of(&rco_table(), &config())
        .unwrap()
        .under(SpeculationMode::Dflash2, Path::new("m.edrl"))
        .unwrap_err()
        .to_string();
    assert!(refusal.ends_with("holds no DFlash2 drafter"), "{refusal}");
}

#[test]
fn the_plan_names_the_drafter_its_requests_draft_with() {
    let table = dflash2_table_without(true, |_| false);
    let named = |mode| {
        let mut chosen = settings(8192);
        chosen.speculation.mode = mode;
        let plan = plan_with(&dflash2_config(), &table, &chosen, inputs(64 * GIB)).unwrap();
        plan.drafts_with().name()
    };
    assert_eq!(named(SpeculationMode::Mtp), "mtp");
    assert_eq!(named(SpeculationMode::Dflash2), "dflash2");
    assert_eq!(named(SpeculationMode::Artifact), "dflash2");
    assert_eq!(named(SpeculationMode::None), "none");
}

/// Inputs whose host cannot take any weight, so a plan that does not fit the device is refused.
fn resident_only(device_free: u64) -> PlanInputs {
    PlanInputs {
        host_pinned_bytes: Some(0),
        ..inputs(device_free)
    }
}

fn on_rows(mut settings: Settings) -> Settings {
    settings.kernels.gdn_prompt_recurrence = Auto::Value(GdnPromptRecurrence::Rows);
    settings
}

fn with_chunk(mut settings: Settings, chunk: Auto<u32>) -> Settings {
    settings.batching.prefill_chunk_tokens = chunk;
    settings
}

fn without_prefix_cache(mut settings: Settings) -> Settings {
    settings.prefix_cache.size = ByteSize(0);
    settings
}

fn resolved(
    config: &ModelConfig,
    table: &TensorTable,
    settings: &Settings,
    device_free: u64,
) -> Result<u32, PlanError> {
    resolve_prefill_chunk(config, table, settings, resident_only(device_free))
}

#[test]
fn auto_resolves_to_the_largest_chunk_the_checkpoint_interval_allows_when_memory_is_plentiful() {
    let settings = with_chunk(settings(32_768), Auto::Auto);
    assert_eq!(resolved(&config(), &rco_table(), &settings, 64 * GIB).unwrap(), 2048);
}

#[test]
fn auto_falls_to_a_smaller_chunk_when_the_larger_one_does_not_fit_the_device() {
    let (config, table) = (config(), rco_table());
    let need = |chunk: u32| {
        let fixed = with_chunk(settings(131_072), Auto::Value(chunk));
        plan_with(&config, &table, &fixed, resident_only(64 * GIB))
            .unwrap()
            .device_bytes
    };
    let (small, large) = (need(512), need(2048));
    assert!(large > small, "a larger chunk takes more workspace");
    let free = small + (large - small) / 2;
    let auto = with_chunk(settings(131_072), Auto::Auto);
    let chunk = resolved(&config, &table, &auto, free).unwrap();
    assert!((512..2048).contains(&chunk), "{chunk}");
    let next = with_chunk(settings(131_072), Auto::Value(chunk * 2));
    assert!(
        plan_closest(&config, &table, &next, resident_only(free))
            .unwrap()
            .1
            .is_some(),
        "the chunk above the resolved one does not fit"
    );
    let plan = plan_with(&config, &table, &auto, resident_only(free)).unwrap();
    assert_eq!(plan.rows.rows, u64::from(chunk), "the plan runs the resolved chunk");
}

#[test]
fn auto_with_no_fitting_candidate_fails_as_the_smallest_candidate_does() {
    let (config, table) = (config(), rco_table());
    let free = 4 * GIB;
    let smallest = plan_with(
        &config,
        &table,
        &with_chunk(settings(131_072), Auto::Value(512)),
        resident_only(free),
    );
    let smallest = smallest.unwrap_err().to_string();
    let auto = with_chunk(settings(131_072), Auto::Auto);
    assert_eq!(
        resolved(&config, &table, &auto, free).unwrap_err().to_string(),
        smallest
    );
}

#[test]
fn auto_stays_within_the_drafters_window() {
    let (mut config, table) = (dflash2_config(), dflash2_table_without(true, |_| false));
    config.dflash2.as_mut().unwrap().sliding_window = 1024;
    let auto = without_prefix_cache(with_chunk(settings(32_768), Auto::Auto));
    assert_eq!(resolved(&config, &table, &auto, 64 * GIB).unwrap(), 1024);
    let plain = (self::config(), rco_table());
    assert_eq!(
        resolved(&plain.0, &plain.1, &auto, 64 * GIB).unwrap(),
        2048,
        "without a drafter no window limits"
    );
}

#[test]
fn auto_divides_the_checkpoint_interval_and_the_context_bounds_it() {
    let (config, table) = (config(), rco_table());
    let mut interval = with_chunk(settings(32_768), Auto::Auto);
    interval.prefix_cache.checkpoint_tokens = 1024;
    assert_eq!(resolved(&config, &table, &interval, 64 * GIB).unwrap(), 1024);
    interval.prefix_cache.checkpoint_tokens = 1536;
    assert_eq!(
        resolved(&config, &table, &interval, 64 * GIB).unwrap(),
        512,
        "512 is the largest divisor of 1536"
    );
    let short = without_prefix_cache(with_chunk(settings(1000), Auto::Auto));
    assert_eq!(
        resolved(&config, &table, &short, 64 * GIB).unwrap(),
        1024,
        "a chunk beyond the context is idle"
    );
}

#[test]
fn a_stated_chunk_is_kept_exactly_and_the_prefix_cache_refuses_one_it_cannot_run() {
    let (config, table) = (config(), rco_table());
    for stated in [512, 1024, 2048] {
        let fixed = with_chunk(on_rows(settings(32_768)), Auto::Value(stated));
        assert_eq!(resolved(&config, &table, &fixed, 64 * GIB).unwrap(), stated);
    }
    for stated in [100, 1500] {
        let fixed = without_prefix_cache(with_chunk(on_rows(settings(32_768)), Auto::Value(stated)));
        assert_eq!(
            resolved(&config, &table, &fixed, 64 * GIB).unwrap(),
            stated,
            "without the cache nothing limits it"
        );
    }
    let refused = |stated: u32| {
        let fixed = with_chunk(on_rows(settings(32_768)), Auto::Value(stated));
        resolved(&config, &table, &fixed, 64 * GIB).unwrap_err().to_string()
    };
    for (stated, limit) in [(4096, "2048"), (100, "256"), (1500, "256"), (768, "2048")] {
        let error = refused(stated);
        assert!(
            error.contains(&stated.to_string()) && error.contains(limit) && error.contains("prefix cache"),
            "{stated}: {error}"
        );
    }
    let (mut config, table) = (dflash2_config(), dflash2_table_without(true, |_| false));
    config.dflash2.as_mut().unwrap().sliding_window = 1024;
    let beyond = without_prefix_cache(with_chunk(on_rows(settings(32_768)), Auto::Value(2048)));
    let error = resolved(&config, &table, &beyond, 64 * GIB).unwrap_err().to_string();
    assert!(
        error.contains("2048") && error.contains("1024") && error.contains("drafter"),
        "{error}"
    );
}

#[test]
fn a_stated_chunk_is_a_multiple_of_the_chunked_recurrences_rows_unless_the_rows_route_is_set() {
    let (config, table) = (config(), rco_table());
    let stated = |rows: u32, route: Auto<GdnPromptRecurrence>| {
        let mut settings = without_prefix_cache(with_chunk(settings(32_768), Auto::Value(rows)));
        settings.kernels.gdn_prompt_recurrence = route;
        resolved(&config, &table, &settings, 64 * GIB)
    };
    let error = stated(1_000, Auto::Auto).unwrap_err().to_string();
    assert!(
        error.contains("1000") && error.contains("multiple of 16") && error.contains("kernels.gdn-prompt-recurrence"),
        "{error}"
    );
    assert_eq!(
        stated(1_000, Auto::Value(GdnPromptRecurrence::Chunked))
            .unwrap_err()
            .to_string(),
        error
    );
    assert_eq!(stated(1_008, Auto::Auto).unwrap(), 1_008);
    assert_eq!(stated(1_000, Auto::Value(GdnPromptRecurrence::Rows)).unwrap(), 1_000);
}

#[test]
fn auto_takes_the_smaller_of_the_windows_power_of_two_and_the_intervals_divisor() {
    let table = dflash2_table_without(true, |_| false);
    // (window, interval, cache on, expected): the interval must be a multiple of the chunk, the window is a power of
    // two the chunk fits in.
    for (window, interval, expected) in [
        (1024, 2048, 1024),
        (2048, 1024, 1024),
        (2048, 2048, 2048),
        (2048, 3072, 1024),
        (1500, 2048, 1024),
        (1500, 6144, 1024),
        (1024, 1536, 512),
    ] {
        let mut config = dflash2_config();
        config.dflash2.as_mut().unwrap().sliding_window = window;
        let mut auto = with_chunk(settings(32_768), Auto::Auto);
        auto.prefix_cache.checkpoint_tokens = interval;
        let chunk = resolved(&config, &table, &auto, 64 * GIB).unwrap();
        assert_eq!(chunk, expected, "window {window}, interval {interval}");
        assert_eq!(u64::from(interval) % u64::from(chunk), 0, "{chunk} divides {interval}");
    }
    let mut config = dflash2_config();
    config.dflash2.as_mut().unwrap().sliding_window = 1500;
    let off = without_prefix_cache(with_chunk(settings(32_768), Auto::Auto));
    assert_eq!(
        resolved(&config, &table, &off, 64 * GIB).unwrap(),
        1024,
        "the largest power of two within the window"
    );
}

#[test]
fn auto_never_moves_more_weights_or_cache_to_the_host_than_the_smallest_chunk_does() {
    let (config, table) = (config(), rco_table());
    let need = |chunk: u32| {
        let fixed = with_chunk(settings(32_768), Auto::Value(chunk));
        plan_with(&config, &table, &fixed, resident_only(64 * GIB))
            .unwrap()
            .device_bytes
    };
    let (small, large) = (need(512), need(2048));
    let at_512 = with_chunk(settings(32_768), Auto::Value(512));
    let auto = with_chunk(settings(32_768), Auto::Auto);
    let mut larger_spills = false;
    // From a device the smallest chunk fills to one the largest fits: with a host to take weights, a larger chunk's plan
    // fits everywhere by offloading, and is taken only where it offloads no more than the smallest chunk's.
    for step in 0..=16 {
        let free = small + (large - small) * step / 16;
        let base = plan_with(&config, &table, &at_512, inputs(free)).unwrap();
        let plan = plan_with(&config, &table, &auto, inputs(free)).unwrap();
        assert!(plan.offloaded_bytes() <= base.offloaded_bytes(), "step {step}");
        assert!(plan.kv_host_bytes <= base.kv_host_bytes, "step {step}");
        let wider = with_chunk(settings(32_768), Auto::Value(2048));
        let wide = plan_with(&config, &table, &wider, inputs(free)).unwrap();
        larger_spills |= wide.offloaded_bytes() > base.offloaded_bytes();
    }
    assert!(
        larger_spills,
        "the sweep reaches a device where the largest chunk would offload more weights"
    );
}

#[test]
fn auto_is_refused_naming_the_limit_that_allows_less_than_the_smallest_chunk() {
    let table = dflash2_table_without(true, |_| false);
    let mut config = dflash2_config();
    config.dflash2.as_mut().unwrap().sliding_window = 300;
    let off = without_prefix_cache(with_chunk(settings(32_768), Auto::Auto));
    let error = resolved(&config, &table, &off, 64 * GIB).unwrap_err();
    assert!(matches!(error, PlanError::Setting(_)), "{error:?}");
    let text = error.to_string();
    assert!(text.contains("300") && text.contains("window"), "{text}");
    for interval in [768, 0] {
        let mut auto = with_chunk(settings(32_768), Auto::Auto);
        auto.prefix_cache.checkpoint_tokens = interval;
        let text = resolved(&self::config(), &rco_table(), &auto, 64 * GIB)
            .unwrap_err()
            .to_string();
        assert!(
            text.contains(&interval.to_string()) && text.contains("checkpoint interval"),
            "{text}"
        );
    }
}

#[test]
fn auto_is_the_smallest_candidates_plan_beside_its_refusal_when_none_fits() {
    let (config, table) = (config(), rco_table());
    let fixed = with_chunk(settings(131_072), Auto::Value(512));
    let (_, refusal) = plan_closest(&config, &table, &fixed, resident_only(4 * GIB)).unwrap();
    let refusal = refusal.expect("512 does not fit 4 GiB");
    let auto = with_chunk(settings(131_072), Auto::Auto);
    let (plan, closest) = plan_closest(&config, &table, &auto, resident_only(4 * GIB)).unwrap();
    assert_eq!(closest.unwrap().to_string(), refusal.to_string());
    assert_eq!(
        plan.rows.rows, 512,
        "the plan beside the refusal is the smallest candidate's"
    );
}

#[test]
fn the_sequences_a_start_holds_fall_before_its_chunk_is_resolved() {
    let (config, table) = (config(), rco_table());
    let device_for_two = |free: u64| {
        let fixed = with_chunk(settings(32_768), Auto::Value(512));
        let inputs = PlanInputs {
            sequences: 2,
            ..resident_only(free)
        };
        plan_with(&config, &table, &fixed, inputs)
    };
    let need = device_for_two(64 * GIB).unwrap().device_bytes;
    // Setup: two sequences fit at 512 with `need` free and not with one byte less.
    assert!(device_for_two(need).is_ok() && device_for_two(need - 1).is_err());
    let mut auto = with_chunk(settings(32_768), Auto::Auto);
    auto.batching.max_sequences = 0;
    let first = 2;
    let short = resident_only(need - 1);
    assert!(
        resolve_prefill_chunk(
            &config,
            &table,
            &auto,
            PlanInputs {
                sequences: first,
                ..short
            }
        )
        .is_err(),
        "no chunk holds two sequences here"
    );
    let (sizing, resolved) = sized_settings(&config, &table, &auto, short, first).unwrap();
    assert_eq!(sizing.sequences, 1, "the count falls to the one that fits");
    let chunk = resolved
        .batching
        .prefill_chunk_tokens
        .into_value()
        .expect("a resolved chunk");
    assert!(chunk >= 512);
    plan_with(&config, &table, &resolved, PlanInputs { sequences: 1, ..short }).unwrap();
}

#[test]
fn auto_is_resolved_for_the_sequences_the_plan_holds() {
    let (config, table) = (config(), rco_table());
    let need = |chunk: u32, sequences: usize| {
        let fixed = with_chunk(settings(32_768), Auto::Value(chunk));
        let inputs = PlanInputs {
            sequences,
            ..inputs(64 * GIB)
        };
        plan_with(&config, &table, &fixed, inputs).unwrap().device_bytes
    };
    let (one, many) = (need(2048, 1), need(2048, 4));
    assert!(many > one, "more sequences take more device memory");
    assert!(need(512, 4) < many, "a smaller chunk takes less");
    let free = one + (many - one) / 2;
    let auto = with_chunk(settings(32_768), Auto::Auto);
    let resolve = |sequences: usize| {
        let inputs = PlanInputs {
            sequences,
            ..inputs(free)
        };
        resolve_prefill_chunk(&config, &table, &auto, inputs)
    };
    assert_eq!(resolve(1).unwrap(), 2048);
    assert!(
        resolve(4).unwrap() < 2048,
        "four sequences do not fit a chunk of 2048 here"
    );
}

#[test]
fn auto_on_a_small_card_keeps_the_plan_resident_with_a_chunk_that_fits() {
    let (config, table) = (config(), rco_table());
    let auto = with_chunk(settings(131_072), Auto::Auto);
    let at_512 = with_chunk(settings(131_072), Auto::Value(512));
    for free in (10..=18).map(|gib| gib * GIB) {
        let base = plan_with(&config, &table, &at_512, inputs(free)).unwrap();
        let chunk = resolve_prefill_chunk(&config, &table, &auto, inputs(free)).unwrap();
        assert!((512..=2048).contains(&chunk), "{chunk} at {free}");
        let plan = plan_with(&config, &table, &auto, inputs(free)).unwrap();
        assert_eq!(plan.rows.rows, u64::from(chunk));
        assert!(plan.offloaded_bytes() <= base.offloaded_bytes(), "weights at {free}");
        assert!(plan.kv_host_bytes <= base.kv_host_bytes, "cache at {free}");
    }
}

#[test]
fn a_stated_chunk_whose_plan_does_not_fit_is_refused_as_the_plan_refuses_it() {
    let fixed = with_chunk(settings(131_072), Auto::Value(2048));
    let planned = plan_with(&config(), &rco_table(), &fixed, resident_only(4 * GIB)).unwrap_err();
    let error = resolved(&config(), &rco_table(), &fixed, 4 * GIB).unwrap_err();
    assert!(!matches!(error, PlanError::Setting(_)), "{error:?}");
    assert_eq!(error.to_string(), planned.to_string());
}
