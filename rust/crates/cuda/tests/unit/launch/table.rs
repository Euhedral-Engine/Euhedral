use super::*;
use crate::kernel;

const GEOMETRY: Geometry = Geometry {
    grid: [3, 2, 1],
    block: [128, 1, 1],
    shared_bytes: 4096,
};

fn plan(
    table: Table,
    kernel: i32,
    geometry: Geometry,
    words: &[u64],
    sizes: &[u8],
) -> (Result<(), PlanError>, Vec<Launch>) {
    let mut launches = Vec::new();
    let result = plan_table_launch(table, kernel, geometry, words, sizes, true, &mut |l| launches.push(l));
    (result, launches)
}

#[test]
fn linear_entries_map_to_their_named_kernels() {
    // The table's order is the ABI (the engine's `LinearKernel` list): index 4 is the epilogue, 7 the reference, 10 the
    // embedding.
    for (index, name) in [
        (0, "euhedral_trellis_prepass"),
        (1, "euhedral_trellis_mma"),
        (4, "euhedral_trellis_epilogue"),
        (7, "euhedral_trellis_reference"),
        (9, "euhedral_trellis_mma_rows64_fp8"),
        (10, "euhedral_nvfp4_embedding"),
    ] {
        let (result, launches) = plan(Table::Linear, index, GEOMETRY, &[], &[]);
        assert_eq!(result, Ok(()));
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].kernel.name(), name);
        assert_eq!(launches[0].grid, [3, 2, 1]);
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(launches[0].shared_bytes, 4096);
        // Table kernels are never launched programmatically (a table launch carries no attribute).
        assert!(!launches[0].programmatic);
    }
    // The first, the second and the last entry of the Flash-Next kernel table.
    for (index, name) in [
        (0, "euhedral_q4_linear_bf16"),
        (1, "euhedral_q4_grouped_rms_norm_bf16"),
        (35, "euhedral_q4_linear_split8_bf16"),
        (36, "euhedral_q4_qsa_attention_fp8"),
        (37, "euhedral_q4_qsa_kv_append_fp8"),
        (38, "euhedral_q4_calibrated_quantize"),
        (39, "euhedral_q4_calibrated_gate_up_swiglu"),
        (40, "euhedral_q4_calibrated_down"),
        (41, "euhedral_q4_ngram_expand_fp8"),
        (42, "euhedral_q4_expert_gather_bf16"),
        (43, "euhedral_q4_expert_weight_bf16"),
        (44, "euhedral_q4_calibrated_mma_gate_up"),
        (45, "euhedral_q4_calibrated_mma_down"),
        (46, "euhedral_q4_grouped_calibrated_quantize"),
        (47, "euhedral_q4_grouped_calibrated_gate_up"),
        (48, "euhedral_q4_grouped_calibrated_down"),
        (49, "euhedral_q4_checked_route"),
        (50, "euhedral_q4_indirect_gate_up"),
        (51, "euhedral_q4_indirect_down"),
        (52, "euhedral_q4_indexed_gate_up"),
        (53, "euhedral_q4_indexed_mma_gate_up"),
        (54, "euhedral_q4_linear_tc_rows_shared_bf16"),
        (55, "euhedral_q4_bank_check"),
        (56, "euhedral_q4_bank_gate_mma"),
        (57, "euhedral_q4_bank_gate_scalar"),
        (58, "euhedral_q4_bank_pack_down"),
        (59, "euhedral_q4_bank_down_mma"),
        (60, "euhedral_q4_bank_down_scalar"),
        (61, "euhedral_q4_head_int8"),
        (62, "euhedral_q4_fused_weight_ordered_combine_bf16"),
        (63, "euhedral_q4_compact_prefill_bind"),
        (64, "euhedral_q4_compact_prefill_restore"),
        (65, "euhedral_q4_compact_prefill_finish"),
        (66, "euhedral_q4_compact_prefill_gate_mma"),
        (67, "euhedral_q4_compact_prefill_gate_scalar"),
        (68, "euhedral_q4_compact_prefill_down_mma"),
        (69, "euhedral_q4_compact_prefill_down_scalar"),
        (70, "euhedral_q4_compact_prefill_guard"),
        (71, "euhedral_q4_compact_decode_bind"),
        (72, "euhedral_q4_compact_decode_restore"),
        (73, "euhedral_q4_compact_decode_finish"),
        (74, "euhedral_q4_compact_decode_gate"),
        (75, "euhedral_q4_compact_decode_down"),
    ] {
        let (result, launches) = plan_qwen4(index);
        assert_eq!(result, Ok(()));
        assert_eq!(launches[0].kernel.name(), name);
    }
}

fn plan_qwen4(kernel: i32) -> (Result<(), PlanError>, Vec<Launch>) {
    plan(Table::Qwen4, kernel, GEOMETRY, &[], &[])
}

#[test]
fn words_are_typed_by_size_and_narrowed() {
    // Size 8 keeps the word, size 4 is `(uint32_t)word`.
    let words = [0x1234_5678_9abc_def0, 0x1_2345_6789, f32::to_bits(0.5) as u64, 7];
    let sizes = [8, 4, 4, 8];
    let (result, launches) = plan(Table::Linear, 3, GEOMETRY, &words, &sizes);
    assert_eq!(result, Ok(()));
    let args = launches[0].args;
    assert_eq!(args.words(), &[0x1234_5678_9abc_def0, 0x2345_6789, 0x3f00_0000, 7]);
    assert_eq!(args.sizes(), &[8, 4, 4, 8]);
    assert_eq!(args.f32_at(2), Some(0.5));
    assert_eq!(args.f64_at(2), None);
    // Sixteen kernel arguments of 32 are fine, 32 are the most, 33 are refused.
    for (count, expected) in [(16, Ok(())), (32, Ok(())), (33, Err(PlanError::InvalidArgument))] {
        let words = vec![1u64; count];
        let sizes = vec![4u8; count];
        let (result, launches) = plan(Table::Linear, 0, GEOMETRY, &words, &sizes);
        assert_eq!(result, expected);
        assert_eq!(launches.len(), usize::from(expected.is_ok()));
    }
}

#[test]
fn the_launcher_refusals() {
    // The argument-count and the index checks.
    for table in [Table::Linear, Table::Qwen4] {
        let first_invalid = i32::try_from(table.len()).unwrap();
        assert_eq!(plan(table, first_invalid - 1, GEOMETRY, &[], &[]).0, Ok(()));
        assert_eq!(
            plan(table, first_invalid, GEOMETRY, &[], &[]),
            (Err(PlanError::InvalidArgument), vec![])
        );
        assert_eq!(
            plan(table, -1, GEOMETRY, &[], &[]),
            (Err(PlanError::InvalidArgument), vec![])
        );
    }
    for geometry in [
        Geometry {
            grid: [0, 1, 1],
            ..GEOMETRY
        },
        Geometry {
            grid: [1, 0, 1],
            ..GEOMETRY
        },
        Geometry {
            grid: [1, 1, 0],
            ..GEOMETRY
        },
        Geometry {
            block: [0, 1, 1],
            ..GEOMETRY
        },
        Geometry {
            block: [1, 0, 1],
            ..GEOMETRY
        },
        Geometry {
            block: [1, 1, 0],
            ..GEOMETRY
        },
    ] {
        assert_eq!(
            plan(Table::Linear, 0, geometry, &[], &[]),
            (Err(PlanError::InvalidArgument), vec![])
        );
    }
    // A width other than 4 or 8, or arrays of different lengths, cannot match a parameter.
    assert_eq!(
        plan(Table::Linear, 0, GEOMETRY, &[1], &[2]).0,
        Err(PlanError::InvalidArgument)
    );
    assert_eq!(
        plan(Table::Linear, 0, GEOMETRY, &[1], &[0]).0,
        Err(PlanError::InvalidArgument)
    );
    assert_eq!(
        plan(Table::Linear, 0, GEOMETRY, &[1, 2], &[4]).0,
        Err(PlanError::InvalidArgument)
    );
    // Shared bytes are the caller's and pass through untouched.
    let (_, launches) = plan(
        Table::Linear,
        7,
        Geometry {
            shared_bytes: 69632,
            ..GEOMETRY
        },
        &[],
        &[],
    );
    assert_eq!(launches[0].shared_bytes, 69632);
}

#[test]
fn a_kernel_the_device_lacks_is_unavailable_before_its_arguments_are_checked() {
    // Linear entry 9 is an FP8 kernel of an architecture-specific module.
    let mut launches = Vec::new();
    let mut run = |target: bool, words: &[u64], sizes: &[u8]| {
        plan_linear_launch(9, GEOMETRY, words, sizes, target, &mut |l| launches.push(l))
    };
    assert_eq!(run(false, &[], &[]), Err(PlanError::RouteUnavailable));
    // A width no parameter has would be refused as an argument error on a device that has the kernel.
    assert_eq!(run(false, &[1], &[2]), Err(PlanError::RouteUnavailable));
    assert_eq!(run(true, &[1], &[2]), Err(PlanError::InvalidArgument));
    assert_eq!(run(true, &[], &[]), Ok(()));
    // A kernel of a portable module is unaffected.
    assert_eq!(plan(Table::Linear, 0, GEOMETRY, &[], &[]).0, Ok(()));
    assert!(launches.len() == 1);
}

#[test]
fn the_two_entry_points_use_their_own_tables() {
    let mut linear = Vec::new();
    let mut qwen4 = Vec::new();
    plan_linear_launch(5, GEOMETRY, &[], &[], true, &mut |l| linear.push(l)).unwrap();
    plan_qwen4_launch(5, GEOMETRY, &[], &[], true, &mut |l| qwen4.push(l)).unwrap();
    assert_eq!(linear[0].kernel, kernel!("euhedral_trellis_decode_bf16"));
    assert_eq!(qwen4[0].kernel.name(), qwen4_table()[5].name);
    assert_ne!(linear[0].kernel, qwen4[0].kernel);
}
