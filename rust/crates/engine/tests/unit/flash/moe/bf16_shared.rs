use super::*;

#[test]
fn the_bf16_shared_expert_uses_its_own_width_and_no_nvfp4_expansion() {
    let shape = MoeShape::new(DescriptorLayout::new(8, 2, 9).unwrap(), *shape().geometry(), 512).unwrap();
    let project = |address| {
        FixedLinear::Bf16(Weight {
            address: at(address),
            bytes: 2 * 128 * 512,
        })
    };
    let weights = MoeWeights {
        shared_gate: project(0x110000),
        shared_up: project(0x120000),
        shared_down: project(0x130000),
        ..weights(false)
    };
    let device = Nvfp4Device::with_native_route(true, 8);
    let sizes = MoeLayer::scratch_sizes(&shape, &weights, &device);
    assert_eq!(sizes.expansion, 0);
    let regions = FlashRegions::over(at(testing::REGIONS), 9, StreamShape::new(128, 2).unwrap(), sizes).unwrap();
    let layer = MoeLayer::new(0, 0, shape, weights, regions, device, Arc::new(Source::default())).unwrap();
    let ops = layer.shared_ops(9, false).unwrap();
    assert!(matches!(&ops[2], Op::Launch(launch) if launch.symbol == "euhedral_q4_swiglu_bf16"));
    assert!(matches!(&ops[3], Op::Launch(launch)
        if launch.symbol == "euhedral_q4_linear_tc_split_bf16" && launch.line().ends_with(",i9,i512,i128")));
}
