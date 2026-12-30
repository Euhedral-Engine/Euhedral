use std::collections::BTreeSet;

use super::*;

#[test]
fn the_kernels_that_take_tensor_maps_are_the_native_nvfp4_tiles() {
    let names: BTreeSet<&str> = KERNELS
        .iter()
        .filter(|kernel| kernel.tensor_map_arguments())
        .map(|kernel| kernel.name)
        .collect();
    let expected = BTreeSet::from([
        "euhedral_nvfp4n_linear_128x128",
        "euhedral_nvfp4n_linear_128x128_sd4",
        "euhedral_nvfp4n_linear_128x128_t1",
        "euhedral_nvfp4n_linear_128x128_sd4_t1",
        "euhedral_nvfp4n_gate_up_swiglu_128x64",
        "euhedral_nvfp4n_gate_up_swiglu_128x64_sd4",
        "euhedral_nvfp4n_gate_up_swiglu_128x64_t1",
        "euhedral_nvfp4n_gate_up_swiglu_128x64_sd4_t1",
    ]);
    assert_eq!(names, expected);
}

#[test]
fn every_kernel_is_listed_once() {
    let names: BTreeSet<&str> = KERNELS.iter().map(|kernel| kernel.name).collect();
    assert_eq!(names.len(), KERNELS.len());
    for (index, kernel) in KERNELS.iter().enumerate() {
        assert_eq!(lookup(kernel.name).map(KernelId::index), Some(index), "{}", kernel.name);
    }
    assert_eq!(lookup("euhedral_not_a_kernel"), None);
}

#[test]
fn catalog_pdl_set_equals_the_native_registrations() {
    // The registrations of the native library, for the kernels the Rust engine launches, by name.
    let mut registered: BTreeSet<String> = BTreeSet::new();
    for name in [
        "euhedral_argmax_bf16",
        "euhedral_argmax_logprob_bf16",
        "euhedral_selected_token",
        "euhedral_gdn_project_control_fp32",
        "euhedral_residual_rms_norm_bf16",
        "euhedral_residual_rms_norm_row_bf16",
        "euhedral_gdn_convolution_bf16",
        "euhedral_gdn_recurrence_bf16",
        "euhedral_gdn_recurrence_c8_bf16",
        "euhedral_gdn_gated_rms_norm_bf16",
        "euhedral_residual_add_bf16",
        "euhedral_swiglu_bf16",
        "euhedral_attention_qk_norm_rope_bf16",
        "euhedral_attention_qk_norm_rope_rows_bf16",
        "euhedral_attention_prefill_fold_reset",
        "euhedral_attention_prefill_fold_nvfp4",
        "euhedral_attention_prefill_fold_bf16",
        "euhedral_attention_prefill_fold_fp8",
    ] {
        registered.insert(name.to_string());
    }
    // Once per cache format: append, decode, decode_exact, decode_gqa, merge, decode_rows, decode_gqa_rows,
    // merge_rows, and the fused kernels of 2 to 6 tiles, which only nvfp4 has.
    for format in ["nvfp4", "fp8", "bf16"] {
        for pattern in [
            "kv_append_F",
            "decode_F",
            "decode_F_exact",
            "decode_gqa_F",
            "merge_F",
            "decode_F_rows",
            "decode_gqa_F_rows",
            "merge_F_rows",
        ] {
            registered.insert(format!("euhedral_attention_{}", pattern.replace('F', format)));
        }
    }
    for tiles in 2..=6 {
        registered.insert(format!("euhedral_attention_decode_gqa_nvfp4_fused{tiles}"));
    }
    registered.insert("euhedral_rms_norm_bf16".to_string());
    // Rows 1 to 8 and groups 2 to 4, every layout and tile.
    for layout in ["", "_sd4"] {
        for tile in ["w8", "w4", "w4r2"] {
            for rows in 1..=8 {
                registered.insert(format!("euhedral_nvfp4_decode_rows{rows}_{tile}{layout}"));
            }
            for groups in 2..=4 {
                registered.insert(format!("euhedral_nvfp4_decode_groups{groups}_{tile}{layout}"));
            }
        }
    }
    // The one-row decode kernel, its 2 to 8 row twins and the token-row twin, and the
    // P2E2 decode kernels of 1 to 4 rows (the expansion is not registered).
    registered.insert("euhedral_q3_decode_contiguous".to_string());
    registered.insert("euhedral_q3_decode_contiguous_tokens".to_string());
    for rows in 2..=8 {
        registered.insert(format!("euhedral_q3_decode_contiguous_rows{rows}"));
    }
    registered.insert("euhedral_q3_p2e2_decode".to_string());
    for rows in 2..=4 {
        registered.insert(format!("euhedral_q3_p2e2_decode_rows{rows}"));
    }
    // Q4 and Q5.
    for bits in [4, 5] {
        registered.insert(format!("euhedral_q{bits}_decode_contiguous"));
        registered.insert(format!("euhedral_q{bits}_decode_contiguous_tokens"));
        for rows in 2..=8 {
            registered.insert(format!("euhedral_q{bits}_decode_contiguous_rows{rows}"));
        }
    }
    // Every drafter kernel.
    for name in [
        "linear",
        "linear_rows",
        "linear_split",
        "linear_rows_split",
        "rms_norm",
        "conv",
        "context_kv",
        "block_qk",
        "attention_tc",
        "attention_merge",
        "swiglu",
        "topk_partial",
        "topk_merge",
        "select",
    ] {
        registered.insert(format!("euhedral_dflash_{name}_bf16"));
    }
    // Registered natively and not launched by the Rust engine, so not in the catalog:
    // `euhedral_linear_bf16_to_float` and `euhedral_gdn_control_fp32`.
    for name in ["euhedral_linear_bf16_to_float", "euhedral_gdn_control_fp32"] {
        assert_eq!(lookup(name), None);
    }

    let flagged: BTreeSet<String> = KERNELS
        .iter()
        .filter(|kernel| kernel.pdl_registered)
        .map(|kernel| kernel.name.to_string())
        .collect();
    assert_eq!(flagged, registered);
}

#[test]
fn the_linear_table_entries_are_the_native_table_in_order() {
    // The native table, which `LinearKernel::ALL` in the engine lists in the same order (the engine's
    // `catalog` test compares them directly).
    let names = [
        "euhedral_trellis_prepass",
        "euhedral_trellis_mma",
        "euhedral_trellis_mma_rows",
        "euhedral_trellis_mma_rows64",
        "euhedral_trellis_epilogue",
        "euhedral_trellis_decode_bf16",
        "euhedral_trellis_epilogue_bf16",
        "euhedral_trellis_reference",
        "euhedral_trellis_mma_rows_fp8",
        "euhedral_trellis_mma_rows64_fp8",
        "euhedral_nvfp4_embedding",
    ];
    let table: Vec<&str> = linear_table().iter().map(|kernel| kernel.name).collect();
    assert_eq!(table, names);
    assert!(linear_table().iter().all(|kernel| kernel.family == Family::LinearTable));
    // The reference's opt-in, and the FP8 module.
    assert_eq!(
        kernel!("euhedral_trellis_reference").spec().shared_opt_in_bytes,
        4 * 17408
    );
    assert!(kernel!("euhedral_trellis_mma_rows_fp8").spec().architecture_specific());
    assert!(
        kernel!("euhedral_trellis_mma_rows64_fp8")
            .spec()
            .architecture_specific()
    );
    assert!(!kernel!("euhedral_trellis_mma").spec().architecture_specific());
}

#[test]
fn the_qwen4_table_entries_are_the_native_table_in_order() {
    // The Flash-Next table, in order.
    let names = [
        "linear_bf16",
        "grouped_rms_norm_bf16",
        "scaled_silu_bf16",
        "hc_mix_bf16",
        "hc_inject_bf16",
        "repeat_streams_bf16",
        "ngram_expand_bf16",
        "ple_gate_bf16",
        "ple_conv_bf16",
        "conv_history_bf16",
        "gdn_conv_bf16",
        "gdn_control_bf16",
        "gdn_gated_norm_bf16",
        "head_norm_rope_bf16",
        "qsa_pool_keys_bf16",
        "qsa_tail_bf16",
        "qsa_scores",
        "qsa_select",
        "qsa_attention",
        "qsa_merge",
        "qsa_kv_append",
        "router_bf16",
        "swiglu_bf16",
        "moe_finish_bf16",
        "embedding_bf16",
        "expert_gate_up_swiglu_bf16",
        "expert_down_bf16",
        "expert_combine_bf16",
        "swiglu_padded_bf16",
        "nvfp4_pad_k",
        "linear_tc_bf16",
        "linear_tc_split_bf16",
        "linear_tc_rows_bf16",
        "linear_tc_rows_split_bf16",
        "linear_split4_bf16",
        "linear_split8_bf16",
        "qsa_attention_fp8",
        "qsa_kv_append_fp8",
        "calibrated_quantize",
        "calibrated_gate_up_swiglu",
        "calibrated_down",
        "ngram_expand_fp8",
        "expert_gather_bf16",
        "expert_weight_bf16",
        "calibrated_mma_gate_up",
        "calibrated_mma_down",
        "grouped_calibrated_quantize",
        "grouped_calibrated_gate_up",
        "grouped_calibrated_down",
        "checked_route",
        "indirect_gate_up",
        "indirect_down",
        "indexed_gate_up",
        "indexed_mma_gate_up",
        "linear_tc_rows_shared_bf16",
        "bank_check",
        "bank_gate_mma",
        "bank_gate_scalar",
        "bank_pack_down",
        "bank_down_mma",
        "bank_down_scalar",
        "head_int8",
        "fused_weight_ordered_combine_bf16",
        "compact_prefill_bind",
        "compact_prefill_restore",
        "compact_prefill_finish",
        "compact_prefill_gate_mma",
        "compact_prefill_gate_scalar",
        "compact_prefill_down_mma",
        "compact_prefill_down_scalar",
        "compact_prefill_guard",
        "compact_decode_bind",
        "compact_decode_restore",
        "compact_decode_finish",
        "compact_decode_gate",
        "compact_decode_down",
    ];
    let table: Vec<String> = qwen4_table().iter().map(|kernel| kernel.name.to_string()).collect();
    let expected: Vec<String> = names.iter().map(|name| format!("euhedral_q4_{name}")).collect();
    assert_eq!(table, expected);
    for kernel in qwen4_table() {
        assert_eq!(kernel.family, Family::Qwen4Table);
        let expected_module = if kernel.name.starts_with("euhedral_q4_compact_prefill_") {
            Module::Qwen4CompactPrefill
        } else if kernel.name.starts_with("euhedral_q4_compact_decode_") {
            Module::Qwen4CompactDecode
        } else if kernel.name.starts_with("euhedral_q4_calibrated_mma_")
            || kernel.name == "euhedral_q4_indexed_mma_gate_up"
            || kernel.name.starts_with("euhedral_q4_bank_")
        {
            Module::Nvfp4Native
        } else {
            Module::Qwen4
        };
        assert_eq!(kernel.module, expected_module);
        assert!(!kernel.pdl_registered);
    }
    // One unit's three warps.
    assert_eq!(kernel!("euhedral_q4_qsa_attention").spec().shared_opt_in_bytes, 28224);
}

#[test]
fn only_the_native_modules_are_architecture_specific() {
    let specific: BTreeSet<&str> = KERNELS
        .iter()
        .filter(|kernel| kernel.architecture_specific())
        .map(|kernel| kernel.module.root())
        .collect();
    assert_eq!(
        specific,
        BTreeSet::from([
            "trellis_fp8/kernels.cu",
            "nvfp4_native/kernels.cu",
            "q3_mx/kernels.cu",
            "qwen4/compact/prefill.cu",
            "qwen4/compact/decode.cu"
        ])
    );
}

#[test]
fn the_opt_in_shared_bytes_are_the_native_ones() {
    assert_eq!(
        kernel!("euhedral_attention_prefill_fold_nvfp4")
            .spec()
            .shared_opt_in_bytes,
        67584
    );
    assert_eq!(
        kernel!("euhedral_attention_prefill_fold_bf16")
            .spec()
            .shared_opt_in_bytes,
        67584
    );
    assert_eq!(
        kernel!("euhedral_attention_prefill_fold_fp8")
            .spec()
            .shared_opt_in_bytes,
        67584
    );
    // The fused kernels for 2 and 6 tiles.
    assert_eq!(
        kernel!("euhedral_attention_decode_gqa_nvfp4_fused2")
            .spec()
            .shared_opt_in_bytes,
        40096
    );
    assert_eq!(
        kernel!("euhedral_attention_decode_gqa_nvfp4_fused6")
            .spec()
            .shared_opt_in_bytes,
        47392
    );
    // The native tile kernel, and the skinny kernels for 16, 32 and 64 rows with two terms.
    assert_eq!(
        kernel!("euhedral_nvfp4n_linear_128x128").spec().shared_opt_in_bytes,
        85040
    );
    assert_eq!(kernel!("euhedral_nvfp4n_skinny_16").spec().shared_opt_in_bytes, 61440);
    // The drafter's attention kernel.
    assert_eq!(
        kernel!("euhedral_dflash_attention_tc_bf16").spec().shared_opt_in_bytes,
        75776
    );
    assert_eq!(
        kernel!("euhedral_nvfp4n_skinny_32_sd4").spec().shared_opt_in_bytes,
        81920
    );
    assert_eq!(kernel!("euhedral_nvfp4n_skinny_64").spec().shared_opt_in_bytes, 92160);
    // Everything else sets none.
    let with: usize = KERNELS.iter().filter(|kernel| kernel.shared_opt_in_bytes != 0).count();
    // The three FP8 prefill linears of Q3, Q4 and Q5.
    assert_eq!(
        kernel!("euhedral_q3mx_linear_128x128").spec().shared_opt_in_bytes,
        75264
    );
    assert_eq!(
        kernel!("euhedral_q4mx_linear_128x128").spec().shared_opt_in_bytes,
        75264
    );
    assert_eq!(
        kernel!("euhedral_q5mx_linear_128x128").spec().shared_opt_in_bytes,
        75264
    );
    assert_eq!(
        kernel!("euhedral_q3mx_gate_up_swiglu_128x64")
            .spec()
            .shared_opt_in_bytes,
        75264
    );
    // The gate/up tile kernels of the native route share the projection tile's pipeline.
    for (name, bytes) in [
        ("euhedral_nvfp4n_gate_up_swiglu_128x64", 85040),
        ("euhedral_nvfp4n_gate_up_swiglu_128x64_sd4", 85040),
        ("euhedral_nvfp4n_gate_up_swiglu_128x64_t1", 57392),
        ("euhedral_nvfp4n_gate_up_swiglu_128x64_sd4_t1", 57392),
    ] {
        assert_eq!(lookup(name).unwrap().spec().shared_opt_in_bytes, bytes, "{name}");
    }
    assert_eq!(
        kernel!("euhedral_gdn_chunk_recurrence_bf16").spec().shared_opt_in_bytes,
        31232
    );
    assert_eq!(with, 1 + 1 + 1 + 2 + 5 + 2 + 6 + 3 + 1 + 1 + 2 + 4 + 2);
}

#[test]
fn floats_round_trip_as_their_exact_bits() {
    let single = f32::from_bits(0x7fc0_1234); // a NaN with a payload
    let double = f64::from_bits(0xfff0_0000_dead_beef); // a NaN with a payload and the sign set
    let args = Arguments::new()
        .f32(single)
        .f64(double)
        .f32(-0.0)
        .f64(f64::MIN_POSITIVE / 2.0);
    assert_eq!(args.words()[0], 0x7fc0_1234);
    assert_eq!(args.words()[1], 0xfff0_0000_dead_beef);
    assert_eq!(args.sizes(), [4, 8, 4, 8]);
    assert_eq!(args.f32_at(0).map(f32::to_bits), Some(single.to_bits()));
    assert_eq!(args.f64_at(1).map(f64::to_bits), Some(double.to_bits()));
    assert_eq!(args.f32_at(2).map(f32::to_bits), Some((-0.0f32).to_bits()));
    assert_eq!(
        args.f64_at(3).map(f64::to_bits),
        Some((f64::MIN_POSITIVE / 2.0).to_bits())
    );
    // A float is not read as the other width.
    assert_eq!(args.f64_at(0), None);
    assert_eq!(args.f32_at(1), None);
}

#[test]
fn a_launch_is_eligible_for_overlap_exactly_when_the_kernel_is_registered() {
    let add = Launch::new(
        kernel!("euhedral_residual_add_bf16"),
        [1, 1, 1],
        [256, 1, 1],
        0,
        Arguments::new(),
    );
    assert!(add.programmatic);
    let prefill = Launch::new(
        kernel!("euhedral_attention_prefill32_bf16"),
        [1, 1, 1],
        [128, 1, 1],
        0,
        Arguments::new(),
    );
    assert!(!prefill.programmatic);
}

#[test]
fn arguments_past_the_limit_are_counted_and_not_stored() {
    let mut args = Arguments::new();
    for value in 0..(MAX_ARGUMENTS as u32 + 2) {
        args = args.u32(value);
    }
    assert_eq!(args.count(), MAX_ARGUMENTS + 2);
    assert_eq!(args.words().len(), MAX_ARGUMENTS);
}
