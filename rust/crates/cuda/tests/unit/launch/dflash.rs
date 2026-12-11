use super::*;

fn ptr(address: u64) -> DevicePtr {
    // SAFETY: the planner never dereferences a pointer.
    unsafe { DevicePtr::from_raw(address) }
}

fn collect(plan: impl FnOnce(&mut dyn FnMut(Launch)) -> Result<(), PlanError>) -> (Vec<Launch>, Result<(), PlanError>) {
    let mut launches = Vec::new();
    let result = plan(&mut |launch| launches.push(launch));
    (launches, result)
}

fn linear(rows: u32, out_features: u32) -> (Vec<Launch>, Result<(), PlanError>) {
    let shape = LinearShape {
        input: ptr(0x1000),
        weights: ptr(0x2000),
        output: ptr(0x3000),
        rows,
        in_features: 5120,
        out_features,
    };
    collect(|sink| plan_linear(&shape, &mut |l| sink(l)))
}

#[test]
fn linear_picks_the_kernel_by_output_width_and_row_count() {
    // up to 1536 outputs split K (tile of 8 outputs), wider ones do not (tile of 32); up to 16 rows take
    // the streaming kernel, more the 64-row kernel.
    for (rows, outputs, kernel, grid) in [
        (7, 1024, kernel!("euhedral_dflash_linear_split_bf16"), [128, 1, 1]),
        (17, 1536, kernel!("euhedral_dflash_linear_rows_split_bf16"), [192, 1, 1]),
        (16, 2048, kernel!("euhedral_dflash_linear_bf16"), [64, 1, 1]),
        (130, 34816, kernel!("euhedral_dflash_linear_rows_bf16"), [1088, 3, 1]),
    ] {
        let (launches, result) = linear(rows, outputs);
        assert_eq!(result, Ok(()));
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].kernel, kernel);
        let mut expected = grid;
        if rows > 16 {
            expected[1] = rows.div_ceil(64);
        }
        assert_eq!(launches[0].grid, expected, "rows {rows} outputs {outputs}");
        assert_eq!(launches[0].block, [128, 1, 1]);
        assert_eq!(
            launches[0].args.words(),
            &[0x1000, 0x2000, 0x3000, u64::from(rows), 5120, u64::from(outputs)]
        );
    }
}

#[test]
fn linear_refuses_what_the_native_wrapper_refuses() {
    // Outputs must be a multiple of the tile (8 up to 1536, else 32), inputs of 32.
    for (rows, outputs) in [(0, 1024), (1, 0), (1, 1028), (1, 1540)] {
        assert_eq!(
            linear(rows, outputs).1,
            Err(PlanError::InvalidArgument),
            "{rows} {outputs}"
        );
    }
    let shape = LinearShape {
        input: ptr(1),
        weights: ptr(2),
        output: ptr(3),
        rows: 1,
        in_features: 33,
        out_features: 8,
    };
    assert_eq!(
        collect(|sink| plan_linear(&shape, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
    let shape = LinearShape {
        input: DevicePtr::NULL,
        in_features: 32,
        ..shape
    };
    assert_eq!(
        collect(|sink| plan_linear(&shape, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
}

#[test]
fn attention_is_the_split_pass_then_the_merge() {
    let shape = AttentionShape {
        query: ptr(1),
        block_keys: ptr(2),
        kv: ptr(3),
        ring_keys: ptr(4),
        ring_values: ptr(5),
        output: ptr(6),
        scratch: ptr(7),
        rows: 8,
        position: ptr(9),
        window: 2048,
        heads: 32,
        key_value_heads: 8,
        head_dim: 128,
    };
    let (launches, result) = collect(|sink| plan_attention(&shape, &mut |l| sink(l)));
    assert_eq!(result, Ok(()));
    assert_eq!(launches.len(), 2);
    assert_eq!(launches[0].kernel, kernel!("euhedral_dflash_attention_tc_bf16"));
    assert_eq!(launches[0].grid, [8, 8, 1]);
    assert_eq!(launches[0].shared_bytes, 75776);
    assert_eq!(launches[0].args.words(), &[1, 2, 3, 4, 5, 7, 9, 8, 2048, 32, 8]);
    assert_eq!(launches[1].kernel, kernel!("euhedral_dflash_attention_merge_bf16"));
    assert_eq!(launches[1].grid, [8, 32, 1]);
    assert_eq!(launches[1].args.words(), &[7, 6, 32]);
    // Nine rows of four queries per key head are 36 queries: more than the kernel's 32.
    let (launches, result) = collect(|sink| plan_attention(&AttentionShape { rows: 9, ..shape }, &mut |l| sink(l)));
    assert_eq!((launches.len(), result), (0, Err(PlanError::InvalidArgument)));
    let window = AttentionShape { window: 2049, ..shape };
    assert_eq!(
        collect(|sink| plan_attention(&window, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
}

#[test]
fn context_kv_refuses_more_rows_than_the_window() {
    let shape = ContextKvShape {
        kv: ptr(1),
        key_norm: ptr(2),
        ring_keys: ptr(3),
        ring_values: ptr(4),
        rows: 2048,
        position: ptr(5),
        window: 2048,
        key_value_heads: 8,
        head_dim: 128,
        epsilon: 1e-6,
        theta: 1e7,
    };
    let (launches, result) = collect(|sink| plan_context_kv(&shape, &mut |l| sink(l)));
    assert_eq!(result, Ok(()));
    assert_eq!(launches[0].grid, [2048, 8, 1]);
    assert_eq!(launches[0].args.f32_at(7), Some(1e-6));
    let over = ContextKvShape { rows: 2049, ..shape };
    assert_eq!(
        collect(|sink| plan_context_kv(&over, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
    let head = ContextKvShape { head_dim: 64, ..shape };
    assert_eq!(
        collect(|sink| plan_context_kv(&head, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
}

#[test]
fn topk_puts_the_merge_candidates_after_the_slice_values() {
    let shape = TopkShape {
        logits: ptr(0x100),
        rows: 7,
        vocabulary: 248_320,
        values: ptr(0x200),
        indices: ptr(0x300),
        scratch: ptr(0x1000),
    };
    let (launches, result) = collect(|sink| plan_topk(&shape, &mut |l| sink(l)));
    assert_eq!(result, Ok(()));
    assert_eq!(launches.len(), 2);
    let indices_at = 0x1000 + 7 * 64 * 16 * 4;
    assert_eq!(launches[0].grid, [7, 64, 1]);
    assert_eq!(launches[0].args.words(), &[0x100, 248_320, 0x1000, indices_at]);
    assert_eq!(launches[1].grid, [7, 1, 1]);
    assert_eq!(launches[1].args.words(), &[0x1000, indices_at, 64, 0x200, 0x300]);
    assert_eq!(topk_scratch_bytes(7), 7 * 64 * 16 * 8);
    // The slices keep 16 each: a vocabulary under 1024 cannot fill them.
    let short = TopkShape {
        vocabulary: 1023,
        ..shape
    };
    assert_eq!(
        collect(|sink| plan_topk(&short, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
}

#[test]
fn select_is_one_block_and_refuses_a_rank_past_1024() {
    let shape = SelectShape {
        hidden: ptr(1),
        values: ptr(2),
        indices: ptr(3),
        predecessor: ptr(4),
        successor: ptr(5),
        anchor: ptr(6),
        positions: 7,
        rank: 256,
        tokens: ptr(7),
        scores: ptr(8),
    };
    let (launches, result) = collect(|sink| plan_select(&shape, &mut |l| sink(l)));
    assert_eq!(result, Ok(()));
    assert_eq!((launches[0].grid, launches[0].block), ([1, 1, 1], [512, 1, 1]));
    assert_eq!(launches[0].args.words(), &[1, 2, 3, 4, 5, 6, 7, 256, 7, 8]);
    let wide = SelectShape { rank: 1025, ..shape };
    assert_eq!(
        collect(|sink| plan_select(&wide, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
}

#[test]
fn conv_and_swiglu_and_norm_grids_follow_the_element_count() {
    let conv = ConvShape {
        input: ptr(1),
        dynamic: ptr(2),
        base: ptr(3),
        output: ptr(4),
        rows: 3,
        width: 5120,
        group: 16,
        taps: 2,
        part: 1,
    };
    let (launches, _) = collect(|sink| plan_conv(&conv, &mut |l| sink(l)));
    assert_eq!(launches[0].grid, [60, 1, 1]);
    let bad = ConvShape { part: 2, ..conv };
    assert_eq!(
        collect(|sink| plan_conv(&bad, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
    let bad = ConvShape { width: 5121, ..conv };
    assert_eq!(
        collect(|sink| plan_conv(&bad, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
    let swiglu = SwigluShape {
        gate_up: ptr(1),
        output: ptr(2),
        rows: 7,
        intermediate: 17408,
    };
    let (launches, _) = collect(|sink| plan_swiglu(&swiglu, &mut |l| sink(l)));
    assert_eq!(launches[0].grid, [476, 1, 1]);
    let norm = RmsNormShape {
        input: ptr(1),
        weight: ptr(2),
        output: ptr(3),
        rows: 7,
        width: 5120,
        epsilon: f32::NAN,
    };
    assert_eq!(
        collect(|sink| plan_rms_norm(&norm, &mut |l| sink(l))).1,
        Err(PlanError::InvalidArgument)
    );
    let norm = RmsNormShape { epsilon: 1e-6, ..norm };
    let (launches, _) = collect(|sink| plan_rms_norm(&norm, &mut |l| sink(l)));
    assert_eq!((launches[0].grid, launches[0].block), ([7, 1, 1], [256, 1, 1]));
}

#[test]
fn block_qk_runs_a_block_per_row_and_head() {
    let shape = BlockQkShape {
        query: ptr(1),
        kv: ptr(2),
        query_norm: ptr(3),
        key_norm: ptr(4),
        query_out: ptr(5),
        key_out: ptr(6),
        rows: 8,
        position: ptr(7),
        heads: 32,
        key_value_heads: 8,
        head_dim: 128,
        epsilon: 1e-6,
        theta: 1e7,
    };
    let (launches, result) = collect(|sink| plan_block_qk(&shape, &mut |l| sink(l)));
    assert_eq!(result, Ok(()));
    assert_eq!(launches[0].grid, [8, 40, 1]);
    assert_eq!(launches[0].args.words()[..9], [1, 2, 3, 4, 5, 6, 7, 32, 8]);
}
