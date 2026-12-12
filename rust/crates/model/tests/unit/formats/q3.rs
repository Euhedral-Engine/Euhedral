use euhedral_inference_edrl::TensorDataType;

use super::*;
use crate::weights::Residence;

fn weight(p2e2: bool, out: u64, input: u64) -> WeightRef {
    let layout = if p2e2 {
        WeightLayout::RowSplitP2e2V1
    } else {
        WeightLayout::RowSplitK128V1
    };
    WeightRef {
        name: "text/layers/0/mlp/gate_up".to_string(),
        shape: vec![out, input],
        dtype: TensorDataType::Uint8,
        format: WeightFormat::Q3G64Fp16,
        layout,
        ptr: DevicePtr::NULL,
        bytes: q3_byte_size(out as u32, input as u32),
        residence: Residence::Device,
        trellis: None,
    }
}

#[test]
fn the_scratch_of_a_format_covers_every_launch_in_every_mode() {
    let shapes = [
        (5120u64, 5120u64),
        (34816, 5120),
        (5120, 17408),
        (5000, 5120),
        (4096, 3072),
        (1024, 1000),
    ];
    for exact in [false, true] {
        for mx in [false, true] {
            let mut linears = Q3Linear::with_mx_route(mx, 70);
            if exact {
                linears = linears.with_exact_numerics();
            }
            for p2e2 in [false, true] {
                for (out, input) in shapes {
                    let weight = weight(p2e2, out, input);
                    let shape = Shape {
                        out: out as u32,
                        input: input as u32,
                    };
                    for rows in (1..=40).chain([63, 64, 65, 127, 128, 129, 200, 256, 257, 512]) {
                        for row_exact in [false, true] {
                            let demanded = linears.demand(p2e2, shape, rows, row_exact);
                            let mode = LinearMode {
                                row_exact,
                                prefill: true,
                            };
                            let held = linears.scratch_bytes(&weight, rows as usize, mode) as u64;
                            assert!(
                                held >= demanded,
                                "exact {exact} mx {mx} p2e2 {p2e2} {out}x{input} rows {rows} row-exact {row_exact}: \
                                 {held} bytes held, {demanded} demanded"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn a_compressed_tensor_is_expanded_wherever_its_fused_decode_does_not_run() {
    let weight = weight(true, 5120, 5120);
    let expanded = q3_byte_size(5120, 5120).next_multiple_of(256) as usize;
    let mode = LinearMode::default();
    let plain = Q3Linear::with_mx_route(true, 70);
    assert_eq!(plain.scratch_bytes(&weight, 1, mode), 0);
    assert_eq!(plain.scratch_bytes(&weight, 8, mode), 0);
    assert!(plain.scratch_bytes(&weight, 9, mode) >= expanded);
    // The exact kernels expand it whatever the rows.
    let exact = Q3Linear::with_mx_route(true, 70).with_exact_numerics();
    assert_eq!(exact.scratch_bytes(&weight, 1, mode), expanded);
    assert_eq!(exact.scratch_bytes(&weight, 8, mode), expanded);
    // So does a shape the decode kernels do not take.
    let odd = self::weight(true, 5000, 5120);
    assert!(plain.scratch_bytes(&odd, 1, mode) > 0);
}

#[test]
fn a_gate_up_projection_fuses_with_its_swiglu_from_sixty_four_rows() {
    let mode = LinearMode::default();
    for p2e2 in [false, true] {
        let gate_up = weight(p2e2, 34816, 5120);
        let linears = Q3Linear::with_mx_route(true, 170);
        assert!(!linears.fuses_gate_up_swiglu(&gate_up, 63, mode), "p2e2 {p2e2}");
        assert!(linears.fuses_gate_up_swiglu(&gate_up, 64, mode), "p2e2 {p2e2}");
        assert!(linears.fuses_gate_up_swiglu(&gate_up, 512, mode), "p2e2 {p2e2}");
        // Not on a device without the FP8 route, not for a verification, not under exact numerics.
        assert!(!Q3Linear::with_mx_route(false, 170).fuses_gate_up_swiglu(&gate_up, 64, mode));
        let verification = LinearMode {
            row_exact: true,
            prefill: false,
        };
        assert!(!linears.fuses_gate_up_swiglu(&gate_up, 64, verification));
        assert!(
            !Q3Linear::with_mx_route(true, 170)
                .with_exact_numerics()
                .fuses_gate_up_swiglu(&gate_up, 64, mode)
        );
        // Not for a shape the paired kernel has no tiles for.
        assert!(!linears.fuses_gate_up_swiglu(&weight(p2e2, 34800, 5120), 64, mode));
        // The scratch of the plain linear holds the paired launch's.
        let paired = mx_scratch_bytes(64, 5120, 0, 170, 0) as usize;
        assert!(linears.scratch_bytes(&gate_up, 64, mode) >= paired);
    }
    // Q4 and Q5 tensors are never paired.
    let mut q4 = weight(false, 34816, 5120);
    q4.format = WeightFormat::Q4G64Fp16;
    assert!(!Q3Linear::with_mx_route(true, 170).fuses_gate_up_swiglu(&q4, 64, mode));
}
