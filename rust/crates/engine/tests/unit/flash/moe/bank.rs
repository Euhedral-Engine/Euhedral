use std::mem;

use super::*;
use crate::flash::moe::routing::DescriptorLayout;

#[test]
fn resident_tiles_keep_short_and_mma_spans_sorted_without_touching_pair_lists() {
    for rows in [17, 33, 868, 7936] {
        let layout = DescriptorLayout::new(256, 8, 7936).unwrap();
        let mut routing = Routing::new(layout);
        for picks in [0, 1, 2, 3] {
            routing
                .plan(
                    rows,
                    |i| match picks {
                        0 => 256,
                        1 => 7,
                        2 if i < 7 => 3,
                        2 if i < 15 => 1,
                        2 if i < 32 => 2,
                        2 => 256,
                        _ => (i % 256) as i32,
                    },
                    |i| i as u16,
                )
                .unwrap();
            let mut words = vec![0; layout.bytes() / 4];
            routing.fill(&mut |i, v| words[i] = v);
            let original = words.clone();
            write_tiles(&routing, |i, v| words[i] = v).unwrap();
            let first = layout.items_offset() / 4;
            let end = layout.pairs_offset() / 4;
            assert_eq!(original[..first], words[..first]);
            assert_eq!(original[end..], words[end..]);
            let mut previous = 0;
            let mut covered = vec![false; routing.pair_count() as usize];
            let mut short = false;
            let mut cursor = first;
            let mut remaining = covered.len();
            while remaining > 0 {
                assert!(cursor + 4 <= end);
                let [id, base, len, tile]: [u32; 4] = words[cursor..cursor + 4].try_into().unwrap();
                if len < 8 && !short {
                    previous = 0;
                    short = true;
                }
                assert!(id >= previous && id < 256 && short == (len < 8));
                previous = id;
                for i in tile * 16..len.min(tile * 16 + 16) {
                    let at = (base + i) as usize;
                    remaining -= 1;
                    assert!(!mem::replace(&mut covered[at], true));
                }
                cursor += 4;
            }
            if picks == 2 {
                assert_eq!(
                    words[first..first + 16],
                    [1, 0, 8, 0, 2, 8, 17, 0, 2, 8, 17, 1, 3, 25, 7, 0]
                );
            }
        }
    }
}

#[test]
fn grouped_launches_consume_exactly_the_mixed_pack_and_compact_pair_layout() {
    use super::super::layer::{MoeLayer, MoeShape};
    use super::super::ops::ExpertGeometry;
    use super::super::testing::{Source, at, weights};
    use crate::flash::static_bank::{BankView, STATUS_BYTES, UPLOAD_BYTES};
    use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel::*;
    use euhedral_inference_model::flash::buffers::{FlashRegions, StreamShape};
    use euhedral_inference_model::flash::sequence::Op;
    use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;
    use std::sync::Arc;
    let layout = DescriptorLayout::new(256, 8, 7936).unwrap();
    let shape = MoeShape::new(layout, ExpertGeometry::new(2048, 512, 0, 1179904).unwrap(), 512)
        .unwrap()
        .with_calibrated_experts([0.125f32.to_bits(), 0.25f32.to_bits()])
        .unwrap();
    let device = Nvfp4Device::with_native_route(true, 170);
    let weights = weights(false);
    let sizes = MoeLayer::scratch_sizes(&shape, &weights, &device);
    let regions = FlashRegions::over(at(0x40000000), 7936, StreamShape::new(2048, 4).unwrap(), sizes).unwrap();
    let layer = MoeLayer::new(3, 5, shape, weights, regions, device, Arc::new(Source::default())).unwrap();
    let bank = BankView {
        table: at(0x400000),
        arena: 0x80000000,
    };
    let mut routing = Routing::new(layout);
    let plan = BlockPlan::new(layout.max_active());
    routing.plan(7936, |i| if i < 7 { 3 } else { 1 }, |_| 0x3f00).unwrap();
    plan.publish(&routing).unwrap();
    let ops = layer.bank_ops(bank, &plan, 7936, false).unwrap();
    let launches: Vec<_> = ops
        .iter()
        .map(|op| match op {
            Op::Launch(l) => l,
            _ => panic!("unexpected non-launch"),
        })
        .collect();
    assert_eq!(
        launches.iter().map(|l| l.kernel).collect::<Vec<_>>(),
        [
            BankCheck,
            BankGateMma,
            BankGateScalar,
            BankPackDown,
            BankDownMma,
            BankDownScalar,
            ExpertWeight,
            ExpertCombine,
            MoeFinish,
        ]
        .map(|k| k.index())
    );
    assert_eq!(launches[1].grid, [16, 3968, 1]);
    assert_eq!(launches[2].grid, [128, 1, 8]);
    assert_eq!(launches[3].grid, [16, 3969, 1]);
    assert_eq!(launches[4].grid, [64, 3968, 1]);
    assert_eq!(launches[5].grid, [512, 1, 8]);
    assert_eq!(launches[6].grid, [63488, 1, 1]);
    assert!(STATUS_BYTES <= layout.items_offset());
    let check = launches[0].args.arguments();
    let status = bank.table.get() + UPLOAD_BYTES as u64 + 3 * 4;
    assert_eq!(check.words()[8], status);
    assert_eq!(launches[3].args.arguments().words()[3], status);
    let desc = layer.descriptor().get();
    for i in [1, 2, 4, 5] {
        let args = launches[i].args.arguments();
        let words = args.words();
        assert_eq!(words[2], bank.table.get() + 3 * 256 * 8);
        assert_eq!(
            words[3],
            desc + layout.items_offset() as u64 + if i == 2 || i == 5 { 3968 * 16 } else { 0 }
        );
        assert_eq!(words[5], desc + layout.pairs_offset() as u64);
        assert_eq!(words[6], 7936);
        assert_eq!(words[8], status);
        assert_eq!(words[7], u64::from((if i < 3 { 0.125f32 } else { 0.25f32 }).to_bits()));
    }
    let fused = layer.bank_ops(bank, &plan, 7936, true).unwrap();
    let candidate: Vec<_> = fused
        .iter()
        .map(|op| match op {
            Op::Launch(launch) => launch,
            _ => panic!("unexpected fused non-launch"),
        })
        .collect();
    assert_eq!(candidate.len(), 8);
    assert_eq!(&candidate[..6], &launches[..6]);
    assert_eq!(candidate[7], launches[8]);
    let suffix = candidate[6];
    assert_eq!(suffix.kernel, FusedWeightCombine.index());
    assert_eq!(suffix.grid, [1, 7936, 1]);
    assert_eq!(suffix.block, [256, 1, 1]);
    let args = suffix.args.arguments();
    assert_eq!(args.sizes(), &[8, 8, 8, 8, 8, 4, 4]);
    assert_eq!(
        args.words(),
        &[
            launches[4].args.arguments().words()[4],
            desc + layout.pairs_offset() as u64,
            desc + layout.row_offsets_offset() as u64,
            desc + layout.row_pairs_offset() as u64,
            launches[7].args.arguments().words()[3],
            2048,
            1,
        ]
    );
    assert_eq!(args.words()[0], launches[5].args.arguments().words()[4]);

    for (rows, partial) in [(7810, false), (7936, true), (33, true)] {
        routing
            .plan(
                rows,
                |i| if partial && i > 16 { 256 } else { (i % 7) as i32 },
                |_| 0x3f00,
            )
            .unwrap();
        let edge_plan = BlockPlan::new(layout.max_active());
        edge_plan.publish(&routing).unwrap();
        let ordinary = layer.bank_ops(bank, &edge_plan, rows, false).unwrap();
        let enabled = layer.bank_ops(bank, &edge_plan, rows, true).unwrap();
        assert!(ordinary.iter().zip(&enabled).all(|(left, right)| match (left, right) {
            (Op::Launch(left), Op::Launch(right)) => left == right,
            _ => false,
        }));
        assert_eq!(ordinary.len(), enabled.len());
    }
    assert!(layer.bank_ops(bank, &plan, 7935, false).is_err());
    assert!(
        layer
            .bank_ops(
                BankView {
                    arena: u64::MAX - 255,
                    ..bank
                },
                &plan,
                7936,
                false,
            )
            .is_err()
    );
    for invalid in [at(u64::MAX - 255), at(0x400004)] {
        assert!(
            layer
                .bank_ops(BankView { table: invalid, ..bank }, &plan, 7936, false)
                .is_err()
        );
    }
    routing.plan(33, |_| 256, |_| 0).unwrap();
    plan.publish(&routing).unwrap();
    assert!(
        matches!(layer.bank_ops(bank, &plan, 33, false).unwrap().as_slice(), [Op::Launch(check), Op::Zero { .. }, Op::Launch(finish)] if check.kernel == BankCheck.index() && finish.kernel == MoeFinish.index())
    );
    routing.plan(33, |i| if i < 7 { 1 } else { 256 }, |_| 0).unwrap();
    plan.publish(&routing).unwrap();
    assert_eq!(layer.bank_ops(bank, &plan, 33, false).unwrap().len(), 7);
    routing.plan(33, |_| 7, |_| 0).unwrap();
    plan.publish(&routing).unwrap();
    assert_eq!(layer.bank_ops(bank, &plan, 33, false).unwrap().len(), 7);
}
