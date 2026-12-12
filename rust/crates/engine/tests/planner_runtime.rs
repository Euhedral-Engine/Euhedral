//! The sequence count and the settings of a start, resolved by the runtime on the plan of the RCO artifact
//! (`tests/fixtures/rco_table.tsv`). The planner's own contract is `crates/model/tests/planner.rs`; these two need
//! `resolve_sequences` and `sized_settings`, which the runtime owns.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]

use euhedral_inference_engine::runtime::{resolve_sequences, sized_settings};
use euhedral_inference_engine::summary::Facts;
use euhedral_inference_model::residency::footprint;
use euhedral_inference_model::residency::planner::{PlanInputs, ResidencyPlan, plan_with, resolve_prefill_chunk};
use euhedral_inference_settings::{Auto, Settings};

mod common;

use common::{config, rco_table, settings};

const GIB: u64 = 1 << 30;
const RCO_KV_32768: u64 = 603_979_776;

fn inputs(device_free: u64) -> PlanInputs {
    PlanInputs {
        device_free,
        multiprocessors: Some(70),
        exact_numerics: false,
        host_pinned_bytes: Some(u64::MAX),
        sequences: 1,
    }
}

fn resident(max_tokens: u32) -> ResidencyPlan {
    plan_with(
        &config(),
        &rco_table(),
        &settings(max_tokens),
        PlanInputs {
            host_pinned_bytes: Some(u64::MAX),
            ..inputs(64 * GIB)
        },
    )
    .unwrap()
}

fn with_sequences(device_free: u64, sequences: usize) -> PlanInputs {
    PlanInputs {
        sequences,
        ..inputs(device_free)
    }
}

fn resident_only(device_free: u64) -> PlanInputs {
    PlanInputs {
        host_pinned_bytes: Some(0),
        ..inputs(device_free)
    }
}

fn with_chunk(mut settings: Settings, chunk: Auto<u32>) -> Settings {
    settings.batching.prefill_chunk_tokens = chunk;
    settings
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
fn the_summary_facts_are_the_plans() {
    let (config, table, settings) = (config(), rco_table(), settings(4096));
    let whole = resident(4096);
    let need = whole.device_bytes;
    let hosted = plan_with(
        &config,
        &table,
        &settings,
        PlanInputs {
            host_pinned_bytes: Some(u64::MAX),
            ..inputs(need - 1)
        },
    )
    .unwrap();
    for plan in [&whole, &hosted] {
        let facts = Facts::of(plan, &settings, None);
        assert_eq!(facts.device_bytes, plan.device_bytes);
        assert_eq!(facts.available_bytes, plan.budget_bytes);
        assert_eq!(facts.host_weight_bytes, plan.offload.host_arena_bytes);
        assert_eq!(facts.context_tokens, 4096);
        assert_eq!(facts.sequences, 1);
        assert_eq!(facts.disk_weight_bytes, 0);
        assert_eq!(facts.prefix_cache, None);
    }
    assert_eq!(Facts::of(&whole, &settings, None).host_weight_bytes, 0);
    assert!(Facts::of(&hosted, &settings, None).host_weight_bytes > 0);
    let cached = Facts::of(&whole, &settings, Some(1 << 30));
    assert_eq!(
        cached.prefix_cache,
        Some((1 << 30, u64::from(settings.prefix_cache.checkpoint_tokens)))
    );
}
