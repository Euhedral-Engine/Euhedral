use super::*;

fn at(address: u64) -> DevicePtr {
    // SAFETY: the tests never dereference it.
    unsafe { DevicePtr::from_raw(address) }
}

const A: u64 = 0x1000;
const B: u64 = 0x2000;
const C: u64 = 0x3000;
const D: u64 = 0x4000;
const E: u64 = 0x5000;

fn items(count: u32) -> ExpertItems {
    ExpertItems {
        slots: at(0x10_000),
        items: at(0x10_100),
        item_count: count,
        pairs: at(0x10_200),
    }
}

fn refused(result: Result<Launch, FlashError>) -> String {
    result.unwrap_err().to_string()
}

#[test]
fn routing_and_shared_launches_carry_javas_arguments_in_javas_order() {
    let line = |launch: Result<Launch, FlashError>| launch.unwrap().line();
    assert_eq!(
        line(router(at(A), at(B), at(C), 7, 512, 10)),
        "euhedral_q4_router_bf16 grid=7,1,1 block=256,1,1 smem=0 args=p1000,p2000,p3000,i7,i512,i10"
    );
    assert_eq!(
        line(swiglu(at(A), at(B), at(C), 1025)),
        "euhedral_q4_swiglu_bf16 grid=5,1,1 block=256,1,1 smem=0 args=p1000,p2000,p3000,i1025"
    );
    assert_eq!(
        line(swiglu_padded(at(A), at(B), at(C), 9, 512, 768)),
        "euhedral_q4_swiglu_padded_bf16 grid=3,9,1 block=256,1,1 smem=0 args=p1000,p2000,p3000,i512,i768"
    );
    assert_eq!(
        line(moe_finish(at(A), at(B), at(C), at(D), 3, 2560)),
        "euhedral_q4_moe_finish_bf16 grid=10,3,1 block=256,1,1 smem=0 args=p1000,p2000,p3000,p4000,i3,i2560"
    );
}

#[test]
fn expert_launches_carry_javas_arguments_in_javas_order() {
    let geometry = ExpertGeometry::flash_next();
    assert_eq!(
        expert_gate_up(&geometry, &items(2), at(A), at(B)).unwrap().line(),
        "euhedral_q4_expert_gate_up_swiglu_bf16 grid=20,2,1 block=128,1,1 smem=0 \
         args=p10000,p10100,p10200,p1000,p2000,i0,i2560,i640"
    );
    assert_eq!(
        expert_down(&geometry, &items(2), at(B), at(C)).unwrap().line(),
        "euhedral_q4_expert_down_bf16 grid=20,2,1 block=128,1,1 smem=0 \
         args=p10000,p10100,p10200,p2000,p3000,i1843456,i640,i2560"
    );
    assert_eq!(
        expert_combine(&geometry, at(C), at(D), at(E), at(A), 4).unwrap().line(),
        "euhedral_q4_expert_combine_bf16 grid=2,4,1 block=256,1,1 smem=0 args=p3000,p4000,p5000,p1000,i2560,i1"
    );
}

#[test]
fn the_expert_scratch_is_act_then_weighted_each_sixteen_byte_aligned() {
    let geometry = ExpertGeometry::flash_next();
    // 3 pairs of 640 BF16 values is 3840 bytes, a multiple of 16; 5 pairs of 2560 is 25600.
    assert_eq!(geometry.weighted_offset(3), 3840);
    assert_eq!(geometry.scratch_bytes(5), 6400 + 25600);
    // One pair of 128 BF16 values is 256 bytes.
    let narrow = ExpertGeometry::new(128, 128, 0, 256).unwrap();
    assert_eq!(narrow.weighted_offset(1), 256);
}

#[test]
fn each_launch_refuses_what_its_kernel_cannot_take() {
    assert!(refused(router(at(A), at(B), at(C), 0, 512, 10)).contains("rows must be positive"));
    assert!(refused(router(at(A), at(B), at(C), 1, 1025, 10)).contains("router shape 1 x 1025 top 10"));
    assert!(refused(router(at(A), at(B), at(C), 1, 512, 17)).contains("top 17"));
    assert!(refused(router(at(A), at(B), at(C), 1, 8, 9)).contains("top 9"));
    assert!(refused(swiglu(at(A), at(B), at(C), 0)).contains("count must be positive"));
    assert!(refused(swiglu_padded(at(A), at(B), at(C), 2, 512, 256)).contains("padded width 256 is below the 512"));
    assert!(refused(moe_finish(at(A), at(B), at(C), at(D), 1, 0)).contains("width must be positive"));
    let geometry = ExpertGeometry::flash_next();
    assert!(refused(expert_gate_up(&geometry, &items(0), at(A), at(B))).contains("item count must be positive"));
    assert!(refused(expert_gate_up(&geometry, &items(1), at(A + 8), at(B))).contains("input 0x1008 is not 16-byte"));
    assert!(refused(expert_down(&geometry, &items(1), at(A), DevicePtr::NULL)).contains("weighted 0x0"));
    assert!(refused(expert_combine(&geometry, at(A), at(B), at(C), at(D), 0)).contains("rows must be positive"));
    assert!(refused(expert_combine(&geometry, at(A), at(B), at(C + 4), at(D), 1)).contains("row pairs 0x3004"));
}

#[test]
fn a_geometry_refuses_extents_and_offsets_the_kernels_cannot_read() {
    let message = |hidden, inter, gate_up, down| {
        ExpertGeometry::new(hidden, inter, gate_up, down)
            .unwrap_err()
            .to_string()
    };
    assert!(message(0, 640, 0, 256).contains("hidden must be positive"));
    assert!(message(2560, 600, 0, 256).contains("multiples of 128, got 2560, 600"));
    assert!(message(2560, 640, 100, 256).contains("gate_up offset 100"));
    assert!(message(2560, 640, 0, 1 << 40).contains("down offset"));
    assert_eq!(
        ExpertGeometry::new(2560, 640, 0, 1_843_456).unwrap(),
        ExpertGeometry::flash_next()
    );
}

#[test]
fn the_nvfp4_padding_launches_javas_arguments_and_refuses_widths_the_kernel_cannot_take() {
    let line = nvfp4_pad_k(at(A), at(B), 2560, 640, 768).unwrap().line();
    assert_eq!(
        line,
        "euhedral_q4_nvfp4_pad_k grid=2561,1,1 block=128,1,1 smem=0 args=p1000,p2000,i2560,i640,i768"
    );
    assert!(refused(nvfp4_pad_k(at(A), at(B), 2560, 640, 640 - 128)).contains("640"));
    assert!(refused(nvfp4_pad_k(at(A), at(B), 2560, 100, 128)).contains("100"));
    assert!(refused(nvfp4_pad_k(at(A), at(B), 2560, 640, 700)).contains("700"));
    assert!(refused(nvfp4_pad_k(at(A), at(B), 0, 640, 768)).contains("rows"));
}

#[test]
fn a_plain_nvfp4_tensor_is_its_codes_its_aligned_scales_and_one_global() {
    // 4 rows of 128 values: 256 code bytes, 32 scale bytes aligned to 256, then the four-byte global.
    assert_eq!(nvfp4_bytes(4, 128), 256 + 256 + 4);
}

#[test]
fn calibrated_launches_reuse_the_pack_and_pass_separate_scales() {
    let geometry = ExpertGeometry::new(2048, 512, 0, 256).unwrap();
    let launches = calibrated_expert(at(A), at(B), at(C), at(D), at(0x9000), 9, geometry, 0.125, 0.25).unwrap();
    let lines = launches.map(|launch| launch.line());
    assert_eq!(
        lines,
        [
            "euhedral_q4_calibrated_quantize grid=9,1,1 block=128,1,1 smem=0 args=p1000,p4000,i9,i2048,i1040187392",
            "euhedral_q4_calibrated_gate_up_swiglu grid=128,9,1 block=128,1,1 smem=0 args=p4000,p2000,p6880,i9,i2048,i512,i1040187392",
            "euhedral_q4_calibrated_quantize grid=9,1,1 block=128,1,1 smem=0 args=p6880,p4000,i9,i512,i1048576000",
            "euhedral_q4_calibrated_down grid=512,9,1 block=128,1,1 smem=0 args=p4000,p3000,p9000,i9,i512,i2048,i1048576000",
        ]
    );
    assert_eq!(calibrated_expert_scratch_bytes(9, geometry).unwrap(), 19_584);
}

#[test]
fn calibrated_launches_refuse_scales_that_cannot_quantize_and_rows_that_cannot_launch() {
    let geometry = ExpertGeometry::new(2048, 512, 0, 256).unwrap();
    let error = |rows, gate_scale, down_scale| {
        calibrated_expert(
            at(A),
            at(B),
            at(C),
            at(D),
            at(E),
            rows,
            geometry,
            gate_scale,
            down_scale,
        )
        .unwrap_err()
        .to_string()
    };
    assert!(error(0, 1.0, 1.0).contains("got 0"));
    assert!(error(65536, 1.0, 1.0).contains("got 65536"));
    assert!(error(1, f32::NAN, 1.0).contains("gate_up input scale NaN"));
    assert!(error(1, 1.0, -1.0).contains("down input scale -1"));
    assert!(error(1, 1.0, 0.0).contains("down input scale 0"));
    for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN_POSITIVE] {
        assert!(error(1, invalid, 1.0).contains(&format!("gate_up input scale {invalid}")));
        assert!(error(1, 1.0, invalid).contains(&format!("down input scale {invalid}")));
    }
}

#[test]
fn calibrated_launches_refuse_pointers_that_cannot_address_their_buffers() {
    let geometry = ExpertGeometry::new(2048, 512, 0, 256).unwrap();
    let error = |[input, gate_up, down, scratch, output]: [u64; 5]| {
        calibrated_expert(
            at(input),
            at(gate_up),
            at(down),
            at(scratch),
            at(output),
            1,
            geometry,
            1.0,
            1.0,
        )
        .unwrap_err()
        .to_string()
    };
    let addresses = [A, B, C, D, E];
    for (index, (name, alignment)) in [
        ("input", 2),
        ("gate_up", 256),
        ("down", 256),
        ("scratch", 2),
        ("output", 2),
    ]
    .into_iter()
    .enumerate()
    {
        for invalid in [0, addresses[index] + alignment / 2] {
            let mut changed = addresses;
            changed[index] = invalid;
            assert!(error(changed).contains(&format!("{name} {invalid:#x} is not {alignment}-byte aligned")));
        }
    }

    // The intermediate pointer fits, but the full scratch allocation crosses the address limit.
    let mut wrapping = addresses;
    wrapping[3] = u64::MAX - 1535;
    assert!(error(wrapping).contains("exceeds the address space with 2176 bytes"));
}

#[test]
fn calibrated_experts_refuse_a_gate_up_width_that_cannot_be_doubled() {
    let geometry = ExpertGeometry::new(128, 1 << 31, 0, 256).unwrap();
    let expected = "twice the intermediate extent must fit u32, got 2147483648";
    assert!(
        calibrated_expert_scratch_bytes(1, geometry)
            .unwrap_err()
            .to_string()
            .contains(expected)
    );
    assert!(
        calibrated_expert(at(A), at(B), at(C), at(D), at(E), 1, geometry, 1.0, 1.0)
            .unwrap_err()
            .to_string()
            .contains(expected)
    );
}

#[test]
fn calibrated_scratch_fits_the_down_pack_when_the_intermediate_is_wider() {
    let geometry = ExpertGeometry::new(128, 512, 0, 256).unwrap();
    let rows = 3;
    // Three rows of 256 code bytes, 32 scale bytes, and 1024 BF16 intermediate bytes.
    assert_eq!(
        calibrated_expert_scratch_bytes(rows, geometry).unwrap(),
        3 * (256 + 32 + 1024)
    );
    let launches = calibrated_expert(at(A), at(B), at(C), at(D), at(E), rows, geometry, 1.0, 1.0).unwrap();
    assert!(launches[2].line().contains("args=p4360,p4000,i3,i512,"));
}

#[test]
fn calibrated_tensor_cores_cover_row_tails_and_preserve_the_scalar_path_for_narrow_rows() {
    let geometry = ExpertGeometry::new(2048, 512, 0, 256).unwrap();
    let plan = |rows, scratch, allow_mma| {
        calibrated_expert_for_device(
            at(A),
            at(B),
            at(C),
            at(scratch),
            at(E),
            rows,
            geometry,
            0.125,
            0.25,
            allow_mma,
        )
        .unwrap()
    };
    for (rows, scratch, enabled) in [(1, D, true), (7, D, true), (17, D + 2, true), (17, D, false)] {
        let launch = plan(rows, scratch, enabled);
        assert_eq!(launch[1].symbol, Qwen4Kernel::CalibratedGateUpSwiglu.symbol());
        assert_eq!(launch[3].symbol, Qwen4Kernel::CalibratedDown.symbol());
    }
    for rows in [8, 16, 17, 345] {
        let launch = plan(rows, D, true);
        let scalar = plan(rows, D, false);
        assert_eq!(launch[0].line(), scalar[0].line());
        assert_eq!(launch[2].line(), scalar[2].line());
        assert_eq!(launch[1].symbol, Qwen4Kernel::CalibratedMmaGateUp.symbol());
        assert_eq!(launch[1].grid, [16, rows.div_ceil(16), 1]);
        assert_eq!(launch[3].symbol, Qwen4Kernel::CalibratedMmaDown.symbol());
        assert_eq!(launch[3].grid, [64, rows.div_ceil(16), 1]);
        let scalar_project = |step: usize| scalar[step].line().split("args=").nth(1).unwrap().to_owned();
        assert!(launch[1].line().ends_with(&scalar_project(1)));
        assert!(launch[3].line().ends_with(&scalar_project(3)));
    }
}

fn group_buffers(scratch: DevicePtr) -> GroupedExpertBuffers {
    GroupedExpertBuffers {
        pairs: at(A),
        input: at(B),
        gathered: at(C),
        scratch,
        output: at(E),
    }
}

#[test]
fn grouped_experts_keep_their_own_record_addresses_and_scratch_stride() {
    let geometry = ExpertGeometry::new(2048, 512, 0, 256).unwrap();
    let records = [at(0x10000), at(0x40000), at(0x20000)];
    let launches = grouped_calibrated_experts(group_buffers(at(D)), &records, geometry, [0.125, 0.25]).unwrap();
    assert_eq!(launches[1].grid, [3, 1, 1]);
    assert_eq!(launches[2].grid, [128, 3, 1]);
    assert_eq!(launches[4].grid, [512, 3, 1]);
    assert!(
        launches[1]
            .line()
            .ends_with("args=p3000,p4000,i2048,i2176,i2048,i1040187392")
    );
    assert!(launches[2].line().ends_with("p10000,p40000,p20000,p0,p0,p0,p0,p0"));
    assert!(launches[4].line().ends_with("p10100,p40100,p20100,p0,p0,p0,p0,p0"));
}

#[test]
fn grouped_experts_refuse_invalid_width_alignment_scale_and_scratch_span() {
    let geometry = ExpertGeometry::new(2048, 512, 0, 256).unwrap();
    let plan = |records: &[DevicePtr], scratch: DevicePtr, scales| {
        grouped_calibrated_experts(group_buffers(scratch), records, geometry, scales)
    };
    let records = [at(0x10000); 9];
    for count in [0, 1, 9] {
        assert!(plan(&records[..count], at(D), [1.0, 1.0]).is_err());
    }
    for record in [DevicePtr::NULL, at(0x10001), at(u64::MAX - 255)] {
        assert!(plan(&[records[0], record], at(D), [1.0, 1.0]).is_err());
    }
    assert!(plan(&records[..2], at(u64::MAX - 2047), [1.0, 1.0]).is_err());
    assert!(plan(&records[..2], at(D), [f32::INFINITY, 1.0]).is_err());
}

#[test]
fn the_mixed_pack_sizes_both_planes_from_the_actual_row_count() {
    let packed_base = 0x200_0000;
    let geometry = ExpertGeometry::new(2048, 512, 0, 1_179_904).unwrap();
    for rows in [17, 3940, 4095, 4096] {
        let capacity = u64::from(rows) * 1152;
        let pack = |input, packed, bytes, scale| pack_mixed(at(input), at(packed), bytes, rows, geometry, scale);
        let launch = pack(A, packed_base, capacity, 0.125).unwrap();
        assert_eq!(launch.grid, [rows, 1, 1]);
        assert_eq!(launch.symbol, Qwen4Kernel::CalibratedQuantize.symbol());
        assert_eq!(
            &launch.args.arguments().words()[..5],
            &[A, packed_base, u64::from(rows), 2048, u64::from(0.125f32.to_bits())]
        );
        assert!(pack(A, B, capacity, 0.125).is_err());
        assert!(pack(A, packed_base, capacity - 1, 0.125).is_err());
        assert!(pack(A, packed_base, capacity, 0.0).is_err());
        assert!(pack(A + 1, B, capacity, 0.125).is_err());
        assert!(pack(u64::MAX - 1, B, capacity, 0.125).is_err());
        assert!(pack(A, B + 2, capacity, 0.125).is_err());
        assert!(pack(A, u64::MAX - 3, capacity, 0.125).is_err());
    }
}

#[test]
fn indexed_gate_up_reads_the_shared_planes_and_keeps_down_expert_local() {
    for rows in [1, 7, 8, 15, 16, 17, 50, 157, 345] {
        for allow_mma in [false, true] {
            let span = CalibratedExpert {
                gate_up: at(B),
                down: at(C),
                scratch: at(D),
                output: at(E),
                rows,
                geometry: ExpertGeometry::new(2048, 512, 0, 1_179_904).unwrap(),
                scales: [0.125, 0.25],
                allow_mma,
            };
            let [_, old_gate, old_pack, old_down] = span.contiguous(at(A)).unwrap();
            let [gate, pack, down] = span.indexed(at(0x6000), at(A), 3940).unwrap();
            let expected = if rows >= 8 && allow_mma {
                Qwen4Kernel::IndexedMmaGateUp
            } else {
                Qwen4Kernel::IndexedGateUp
            };
            assert_eq!(gate.symbol, expected.symbol());
            assert_eq!(gate.grid, old_gate.grid);
            let args = gate.args.arguments();
            assert_eq!(args.words()[0], 0x6000);
            assert_eq!(&args.words()[1..7], &old_gate.args.arguments().words()[1..7]);
            assert_eq!(&args.words()[7..9], &[A, 3940]);
            assert_eq!(pack.line(), old_pack.line());
            assert_eq!(down.line(), old_down.line());
            for bad in [0, A + 2, u64::MAX - 3] {
                assert!(span.indexed(at(bad), at(A), 3940).is_err());
                assert!(span.indexed(at(0x6000), at(bad), 3940).is_err());
            }
            assert!(span.indexed(at(0x6000), at(A), 0).is_err());
        }
    }
}
