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

const RELAXED: Modes = Modes {
    row_exact: false,
    exact_numerics: false,
    prompt: false,
};
const ROW_EXACT: Modes = Modes {
    row_exact: true,
    exact_numerics: false,
    prompt: false,
};
const EXACT: Modes = Modes {
    row_exact: false,
    exact_numerics: true,
    prompt: false,
};

fn add(rows: u32, width: u32) -> ResidualAddShape {
    ResidualAddShape {
        residual: ptr(0x1000),
        delta: ptr(0x2000),
        output: ptr(0x3000),
        rows,
        width,
    }
}

fn plan_add(shape: &ResidualAddShape) -> (Vec<Launch>, Result<(), PlanError>) {
    collect(|sink| plan_residual_add(shape, &mut |l| sink(l)))
}

#[test]
fn residual_add_grid_rounds_up_by_256() {
    // (count + 255) / 256 blocks of 256.
    for (rows, width, grid) in [(1, 256, 1), (1, 257, 2), (3, 1000, 12), (1, 1, 1), (2, 128, 1)] {
        let (launches, result) = plan_add(&add(rows, width));
        assert_eq!(result, Ok(()));
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].kernel, kernel!("euhedral_residual_add_bf16"));
        assert_eq!(launches[0].grid, [grid, 1, 1], "rows {rows} width {width}");
        assert_eq!(launches[0].block, [256, 1, 1]);
        assert_eq!(launches[0].shared_bytes, 0);
        assert!(launches[0].programmatic);
    }
}

#[test]
fn residual_add_arguments_and_limits() {
    let (launches, _) = plan_add(&add(3, 1000));
    // three pointers and the element count as u32.
    assert_eq!(launches[0].args.words(), &[0x1000, 0x2000, 0x3000, 3000]);
    assert_eq!(launches[0].args.sizes(), &[8, 8, 8, 4]);
    // 65536 x 65535 = 2^32 - 65536 elements fit; the block count is (2^32 - 65536 + 255) / 256 = 16776960.
    let (launches, result) = plan_add(&add(65536, 65535));
    assert_eq!(result, Ok(()));
    assert_eq!(launches[0].grid, [16_776_960, 1, 1]);
    assert_eq!(launches[0].args.words()[3], 4_294_901_760);
    // 65536 x 65536 = 2^32 does not.
    let (launches, result) = plan_add(&add(65536, 65536));
    assert_eq!((launches.len(), result), (0, Err(PlanError::SizeOverflow)));
    for bad in [
        ResidualAddShape {
            residual: DevicePtr::NULL,
            ..add(1, 1)
        },
        ResidualAddShape {
            delta: DevicePtr::NULL,
            ..add(1, 1)
        },
        ResidualAddShape {
            output: DevicePtr::NULL,
            ..add(1, 1)
        },
        add(0, 1),
        add(1, 0),
    ] {
        assert_eq!(plan_add(&bad), (vec![], Err(PlanError::InvalidArgument)));
    }
}

#[test]
fn swiglu_grid_arguments_and_errors() {
    let shape = SwigluShape {
        gate_up: ptr(0x1000),
        output: ptr(0x2000),
        rows: 5,
        intermediate_size: 3072,
    };
    let (launches, result) = collect(|sink| plan_swiglu(&shape, &mut |l| sink(l)));
    assert_eq!(result, Ok(()));
    // 15360 elements are 60 blocks of 256; arguments are rows and width, not the count.
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].kernel, kernel!("euhedral_swiglu_bf16"));
    assert_eq!(launches[0].grid, [60, 1, 1]);
    assert_eq!(launches[0].block, [256, 1, 1]);
    assert_eq!(launches[0].args.words(), &[0x1000, 0x2000, 5, 3072]);
    assert_eq!(launches[0].args.sizes(), &[8, 8, 4, 4]);
    let odd = SwigluShape {
        rows: 1,
        intermediate_size: 257,
        ..shape
    };
    let (launches, _) = collect(|sink| plan_swiglu(&odd, &mut |l| sink(l)));
    assert_eq!(launches[0].grid, [2, 1, 1]);
    let big = SwigluShape {
        rows: 65536,
        intermediate_size: 65536,
        ..shape
    };
    assert_eq!(
        collect(|sink| plan_swiglu(&big, &mut |l| sink(l))),
        (vec![], Err(PlanError::SizeOverflow))
    );
    for bad in [
        SwigluShape {
            gate_up: DevicePtr::NULL,
            ..shape
        },
        SwigluShape {
            output: DevicePtr::NULL,
            ..shape
        },
        SwigluShape { rows: 0, ..shape },
        SwigluShape {
            intermediate_size: 0,
            ..shape
        },
    ] {
        assert_eq!(
            collect(|sink| plan_swiglu(&bad, &mut |l| sink(l))),
            (vec![], Err(PlanError::InvalidArgument))
        );
    }
}

fn norm(rows: u32, width: u32) -> ResidualRmsNormShape {
    ResidualRmsNormShape {
        residual: ptr(0x1000),
        delta: ptr(0x2000),
        weight: ptr(0x3000),
        hidden: ptr(0x4000),
        normalized: ptr(0x5000),
        rows,
        width,
        epsilon: 1e-6,
    }
}

fn plan_norm(shape: &ResidualRmsNormShape, modes: Modes) -> (Vec<Launch>, Result<(), PlanError>) {
    collect(|sink| plan_residual_rms_norm(shape, modes, &mut |l| sink(l)))
}

const ROW: KernelId = kernel!("euhedral_residual_rms_norm_row_bf16");
const WIDE: KernelId = kernel!("euhedral_residual_rms_norm_bf16");

#[test]
fn residual_rms_norm_one_row_takes_the_row_kernel_with_a_block_of_whole_warps() {
    // block (width / 8 + 31) / 32 * 32.
    for (width, block) in [(8, 32), (256, 32), (264, 64), (5120, 640), (8192, 1024), (2048, 256)] {
        let (launches, result) = plan_norm(&norm(1, width), RELAXED);
        assert_eq!(result, Ok(()));
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].kernel, ROW);
        assert_eq!(launches[0].grid, [1, 1, 1]);
        assert_eq!(launches[0].block, [block, 1, 1], "width {width}");
        assert!(launches[0].programmatic);
    }
    let (launches, _) = plan_norm(&norm(1, 5120), RELAXED);
    // five pointers, rows, width and epsilon's bits.
    assert_eq!(
        launches[0].args.words(),
        &[
            0x1000,
            0x2000,
            0x3000,
            0x4000,
            0x5000,
            1,
            5120,
            u64::from(1e-6f32.to_bits())
        ]
    );
    assert_eq!(launches[0].args.sizes(), &[8, 8, 8, 8, 8, 4, 4, 4]);
    assert_eq!(launches[0].args.f32_at(7), Some(1e-6));
}

#[test]
fn residual_rms_norm_row_kernel_conditions_each_flipped_alone() {
    // width % 8, width <= 8192, every pointer 16-byte aligned, not exact.
    let wide_width = |width| plan_norm(&norm(1, width), RELAXED).0[0].kernel;
    assert_eq!(wide_width(8192), ROW);
    assert_eq!(wide_width(8200), WIDE);
    assert_eq!(wide_width(8184), ROW);
    assert_eq!(wide_width(12), WIDE);
    assert_eq!(wide_width(1), WIDE);
    assert_eq!(plan_norm(&norm(1, 4096), EXACT).0[0].kernel, WIDE);
    for which in 0..5 {
        let mut shape = norm(1, 4096);
        let slot = [
            &mut shape.residual,
            &mut shape.delta,
            &mut shape.weight,
            &mut shape.hidden,
            &mut shape.normalized,
        ]
        .into_iter()
        .nth(which)
        .unwrap();
        *slot = ptr(slot.get() + 8);
        assert_eq!(plan_norm(&shape, RELAXED).0[0].kernel, WIDE, "pointer {which}");
    }
    // The wide kernel keeps one CTA row per launch and a 128-thread block.
    let (launches, _) = plan_norm(&norm(1, 12), RELAXED);
    assert_eq!((launches[0].grid, launches[0].block), ([1, 1, 1], [128, 1, 1]));
}

#[test]
fn residual_rms_norm_of_a_prompts_single_row_is_the_wide_launch() {
    let prompt = Modes {
        prompt: true,
        ..RELAXED
    };
    let (launches, result) = plan_norm(&norm(1, 5120), prompt);
    assert_eq!(result, Ok(()));
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].kernel, WIDE);
    assert_eq!((launches[0].grid, launches[0].block), ([1, 1, 1], [128, 1, 1]));
    // Row-exact rows keep the row kernel.
    let row_exact = Modes {
        prompt: true,
        ..ROW_EXACT
    };
    assert_eq!(plan_norm(&norm(9, 5120), row_exact).0[0].kernel, ROW);
}

#[test]
fn residual_rms_norm_many_rows_relaxed_is_one_wide_launch() {
    // rows blocks of 128, whatever the width.
    let (launches, result) = plan_norm(&norm(7, 4096), RELAXED);
    assert_eq!(result, Ok(()));
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].kernel, WIDE);
    assert_eq!((launches[0].grid, launches[0].block), ([7, 1, 1], [128, 1, 1]));
    // Exact numerics with many rows: the same wide launch.
    let (launches, _) = plan_norm(&norm(7, 4096), EXACT);
    assert_eq!(launches[0].kernel, WIDE);
    // Exact numerics and row-exact together: the row kernel is off, so one launch per row.
    let both = Modes {
        row_exact: true,
        exact_numerics: true,
        prompt: false,
    };
    assert_eq!(plan_norm(&norm(3, 4096), both).0.len(), 3);
}

#[test]
fn residual_rms_norm_row_exact_with_the_row_kernel_is_one_launch_of_rows_blocks() {
    // (rows == 1 || row_exact) && row_kernel.
    let (launches, result) = plan_norm(&norm(9, 5120), ROW_EXACT);
    assert_eq!(result, Ok(()));
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].kernel, ROW);
    assert_eq!((launches[0].grid, launches[0].block), ([9, 1, 1], [640, 1, 1]));
    assert_eq!(launches[0].args.words()[5], 9);
}

#[test]
fn residual_rms_norm_row_exact_without_the_row_kernel_recurses_per_row() {
    // residual_rms_norm_bf16: one one-row call per row, each slice width * 2 bytes on.
    for rows in [1u32, 2, 3, 1000] {
        // width 8200 is too wide for the row kernel; one row is not a recursion (row-exact needs rows > 1).
        let (launches, result) = plan_norm(&norm(rows, 8200), ROW_EXACT);
        assert_eq!(result, Ok(()));
        assert_eq!(launches.len(), rows as usize);
        for (row, launch) in launches.iter().enumerate() {
            let step = row as u64 * 16400;
            assert_eq!(launch.kernel, WIDE);
            assert_eq!((launch.grid, launch.block), ([1, 1, 1], [128, 1, 1]));
            // weight is shared; the rest move; rows is 1, width and epsilon are kept.
            assert_eq!(
                launch.args.words()[..7],
                [
                    0x1000 + step,
                    0x2000 + step,
                    0x3000,
                    0x4000 + step,
                    0x5000 + step,
                    1,
                    8200
                ]
            );
            assert_eq!(launch.args.f32_at(7), Some(1e-6));
        }
    }
}

#[test]
fn residual_rms_norm_recursion_advances_pointers_with_wrapping_like_c() {
    let shape = ResidualRmsNormShape {
        residual: ptr(0xffff_ffff_ffff_fff0),
        ..norm(2, 16)
    };
    let exact_rows = Modes {
        row_exact: true,
        exact_numerics: true,
        prompt: false,
    };
    let (launches, result) = plan_norm(&shape, exact_rows);
    assert_eq!(result, Ok(()));
    assert_eq!(launches.len(), 2);
    assert_eq!(launches[0].args.words()[0], 0xffff_ffff_ffff_fff0);
    assert_eq!(launches[1].args.words()[0], 0x10);
    assert_eq!(launches[1].args.words()[1], 0x2000 + 32);
}

#[test]
fn residual_rms_norm_recursion_refuses_more_rows_than_i32_max_before_it_starts() {
    // The plan refuses at once and emits none, where the recursion would emit 2^31 launches.
    let too_many = norm(1 << 31, 8200);
    assert_eq!(
        plan_norm(&too_many, ROW_EXACT),
        (vec![], Err(PlanError::InvalidArgument))
    );
    // The largest count the check accepts still recurses: with a null weight its first call fails, so the
    // test does not walk the rows.
    let largest = ResidualRmsNormShape {
        weight: DevicePtr::NULL,
        ..norm(i32::MAX as u32, 8200)
    };
    assert_eq!(
        plan_norm(&largest, ROW_EXACT),
        (vec![], Err(PlanError::InvalidArgument))
    );
}

#[test]
fn residual_rms_norm_recursion_checks_each_call() {
    // A null weight still recurses (residual_rms_norm_bf16 does not test it); the first row's call refuses it.
    let no_weight = ResidualRmsNormShape {
        weight: DevicePtr::NULL,
        ..norm(3, 8200)
    };
    assert_eq!(
        plan_norm(&no_weight, ROW_EXACT),
        (vec![], Err(PlanError::InvalidArgument))
    );
    let nan = ResidualRmsNormShape {
        epsilon: f32::NAN,
        ..norm(3, 8200)
    };
    assert_eq!(plan_norm(&nan, ROW_EXACT), (vec![], Err(PlanError::InvalidArgument)));
    // A null hidden pointer skips the recursion and fails the plain check.
    let no_hidden = ResidualRmsNormShape {
        hidden: DevicePtr::NULL,
        ..norm(3, 8200)
    };
    assert_eq!(
        plan_norm(&no_hidden, ROW_EXACT),
        (vec![], Err(PlanError::InvalidArgument))
    );
}

#[test]
fn residual_rms_norm_validation_and_size_limits() {
    for bad in [
        ResidualRmsNormShape {
            residual: DevicePtr::NULL,
            ..norm(2, 64)
        },
        ResidualRmsNormShape {
            delta: DevicePtr::NULL,
            ..norm(2, 64)
        },
        ResidualRmsNormShape {
            weight: DevicePtr::NULL,
            ..norm(2, 64)
        },
        ResidualRmsNormShape {
            hidden: DevicePtr::NULL,
            ..norm(2, 64)
        },
        ResidualRmsNormShape {
            normalized: DevicePtr::NULL,
            ..norm(2, 64)
        },
        norm(0, 64),
        norm(2, 0),
        ResidualRmsNormShape {
            epsilon: f32::INFINITY,
            ..norm(2, 64)
        },
        ResidualRmsNormShape {
            epsilon: -1e-9,
            ..norm(2, 64)
        },
    ] {
        assert_eq!(plan_norm(&bad, RELAXED), (vec![], Err(PlanError::InvalidArgument)));
    }
    // Epsilon 0 is allowed (`epsilon < 0.0` is the test).
    assert_eq!(
        plan_norm(
            &ResidualRmsNormShape {
                epsilon: 0.0,
                ..norm(2, 64)
            },
            RELAXED
        )
        .1,
        Ok(())
    );
    // more rows than i32::MAX, or rows * width past u32::MAX.
    assert_eq!(
        plan_norm(&norm(1 << 31, 1), RELAXED),
        (vec![], Err(PlanError::SizeOverflow))
    );
    assert_eq!(
        plan_norm(&norm(65536, 65536), RELAXED),
        (vec![], Err(PlanError::SizeOverflow))
    );
    let (launches, result) = plan_norm(&norm(i32::MAX as u32, 1), RELAXED);
    assert_eq!(result, Ok(()));
    assert_eq!(launches[0].grid, [i32::MAX as u32, 1, 1]);
}

fn rms(rows: u32) -> RmsNormShape {
    RmsNormShape {
        input: ptr(0x1000),
        weight: ptr(0x2000),
        output: ptr(0x3000),
        rows,
        width: 128,
        epsilon: 1e-6,
    }
}

#[test]
fn a_configured_slice_count_sets_the_grid_of_a_one_row_norm_only() {
    for (rows, grid) in [(1, [1, 7, 1]), (2, [2, 1, 1])] {
        let (plain, _) = collect(|sink| plan_rms_norm_sliced(&rms(rows), 7, &mut |l| sink(l)));
        let (unit, _) = collect(|sink| plan_rms_norm_unit_offset_sliced(&rms(rows), 7, &mut |l| sink(l)));
        assert_eq!(plain[0].grid, grid);
        assert_eq!(unit[0].grid, grid);
    }
}

#[test]
fn rms_norm_slices_one_row_over_forty() {
    for (rows, grid) in [(1, [1, 40, 1]), (2, [2, 1, 1]), (3, [3, 1, 1]), (100, [100, 1, 1])] {
        let (launches, result) = collect(|sink| plan_rms_norm(&rms(rows), &mut |l| sink(l)));
        assert_eq!(result, Ok(()));
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].kernel, kernel!("euhedral_rms_norm_bf16"));
        assert_eq!((launches[0].grid, launches[0].block), (grid, [128, 1, 1]));
        assert_eq!(launches[0].shared_bytes, 0);
    }
}

#[test]
fn rms_norm_offset_is_a_float_word_of_zero_or_one() {
    let (plain, _) = collect(|sink| plan_rms_norm(&rms(2), &mut |l| sink(l)));
    let (unit, _) = collect(|sink| plan_rms_norm_unit_offset(&rms(2), &mut |l| sink(l)));
    // input, weight, output, rows, width, epsilon, weight offset.
    assert_eq!(
        plain[0].args.words()[..6],
        [0x1000, 0x2000, 0x3000, 2, 128, u64::from(1e-6f32.to_bits())]
    );
    assert_eq!(plain[0].args.sizes(), &[8, 8, 8, 4, 4, 4, 4]);
    assert_eq!(plain[0].args.words()[6], 0);
    assert_eq!(unit[0].args.words()[6], 0x3f80_0000);
    assert_eq!(unit[0].args.f32_at(6), Some(1.0));
    assert_eq!(unit[0].args.words()[..6], plain[0].args.words()[..6]);
}

#[test]
fn rms_norm_validation() {
    for bad in [
        RmsNormShape {
            input: DevicePtr::NULL,
            ..rms(1)
        },
        RmsNormShape {
            weight: DevicePtr::NULL,
            ..rms(1)
        },
        RmsNormShape {
            output: DevicePtr::NULL,
            ..rms(1)
        },
        rms(0),
        RmsNormShape { width: 0, ..rms(1) },
        RmsNormShape {
            epsilon: f32::NAN,
            ..rms(1)
        },
        RmsNormShape {
            epsilon: -1.0,
            ..rms(1)
        },
    ] {
        assert_eq!(
            collect(|sink| plan_rms_norm_unit_offset(&bad, &mut |l| sink(l))),
            (vec![], Err(PlanError::InvalidArgument))
        );
    }
}

fn check_argmax(name: &str, plan: impl Fn(&ArgmaxShape, &mut Vec<Launch>) -> Result<(), PlanError>) {
    let shape = ArgmaxShape {
        logits: ptr(0x1000),
        count: 248_320,
        result: ptr(0x2000),
    };
    let mut launches = Vec::new();
    assert_eq!(plan(&shape, &mut launches), Ok(()));
    assert_eq!(launches.len(), 1);
    assert_eq!(launches[0].kernel.name(), name);
    // one block of 1024; logits, count, result.
    assert_eq!((launches[0].grid, launches[0].block), ([1, 1, 1], [1024, 1, 1]));
    assert_eq!(launches[0].args.words(), &[0x1000, 248_320, 0x2000]);
    assert_eq!(launches[0].args.sizes(), &[8, 4, 8]);
    for bad in [
        ArgmaxShape {
            logits: DevicePtr::NULL,
            ..shape
        },
        ArgmaxShape {
            result: DevicePtr::NULL,
            ..shape
        },
        ArgmaxShape { count: 0, ..shape },
    ] {
        let mut none = Vec::new();
        assert_eq!(plan(&bad, &mut none), Err(PlanError::InvalidArgument));
        assert!(none.is_empty());
    }
}

#[test]
fn argmax_and_selected_token() {
    check_argmax("euhedral_argmax_bf16", |s, v| plan_argmax(s, &mut |l| v.push(l)));
    check_argmax("euhedral_argmax_logprob_bf16", |s, v| {
        plan_argmax_logprob(s, &mut |l| v.push(l))
    });
    let token = SelectedTokenShape {
        key: ptr(0x1000),
        ids: DevicePtr::NULL,
        token: ptr(0x3000),
    };
    let (launches, result) = collect(|sink| plan_selected_token(&token, &mut |l| sink(l)));
    assert_eq!(result, Ok(()));
    // one thread; the ids pointer may be null.
    assert_eq!((launches[0].grid, launches[0].block), ([1, 1, 1], [1, 1, 1]));
    assert_eq!(launches[0].args.words(), &[0x1000, 0, 0x3000]);
    assert_eq!(launches[0].args.sizes(), &[8, 8, 8]);
    for bad in [
        SelectedTokenShape {
            key: DevicePtr::NULL,
            ..token
        },
        SelectedTokenShape {
            token: DevicePtr::NULL,
            ..token
        },
    ] {
        assert_eq!(
            collect(|sink| plan_selected_token(&bad, &mut |l| sink(l))),
            (vec![], Err(PlanError::InvalidArgument))
        );
    }
}

#[test]
fn zero_device_memory_checks() {
    assert_eq!(check_zero_device_memory(ptr(0x1000), 1), Ok(()));
    assert_eq!(
        check_zero_device_memory(DevicePtr::NULL, 1),
        Err(PlanError::InvalidArgument)
    );
    assert_eq!(
        check_zero_device_memory(ptr(0x1000), 0),
        Err(PlanError::InvalidArgument)
    );
}
