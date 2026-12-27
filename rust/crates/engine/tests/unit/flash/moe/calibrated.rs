use super::*;
use crate::flash::moe::testing::{at, shape, weights};
use euhedral_inference_cuda::shapes::Launch;
use euhedral_inference_model::flash::buffers::{FlashRegions, StreamShape};
use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;

fn calibrated_layer(native_available: bool) -> MoeLayer {
    let shape = shape()
        .with_calibrated_experts([0.125f32.to_bits(), 0.25f32.to_bits()])
        .unwrap();
    let device = Nvfp4Device::with_native_route(native_available, 8);
    let weights = weights(false);
    let sizes = MoeLayer::scratch_sizes(&shape, &weights, &device);
    let regions = FlashRegions::over(at(0x1000_0000), 4, StreamShape::new(128, 2).unwrap(), sizes).unwrap();
    MoeLayer::new(3, 5, shape, weights, regions, device, Arc::new(Source::default())).unwrap()
}

#[test]
fn a_calibrated_stage_uses_its_pair_span_and_fences_the_record_lease() {
    let stage = MoeExpert::new(Arc::new(calibrated_layer(false)), 2);
    let (lanes, _) = FakeTimeline::pool(&["lane"]);
    let harness = StageHarness::new(lanes).on_lane(LaneId(0)).unwrap();
    let log = Log::default();
    let plan = block();
    assert_eq!(plan.expert_pairs(0), Some((0, 2)));
    assert_eq!(plan.expert_pairs(1), Some((2, 1)));
    assert_eq!(plan.expert_pairs(2), Some((3, 3)));
    plan.hold(2, Lease::boxed(0xa000, Some(marker(3)), &log));
    let host = Host::new(plan).answering(Ok(Submitted::marker(marker(9))));
    assert!(harness.run(&stage as &dyn Stage<Host>, &host).result.is_ok());
    assert_eq!((host.word(4), host.word(5)), (0, 0));
    assert_eq!(
        host.log.lines(),
        ["queue Calibrated { input: Gather, record: DevicePtr(40960), first_pair: 3, rows: 3, pairs: 6 } after [3]"]
    );
    assert_eq!(log.lines(), ["fence 0xa000 behind 9", "close 0xa000"]);
}

#[test]
fn calibrated_experts_share_the_descriptor_and_keep_their_device_rows_disjoint() {
    let layer = calibrated_layer(false);
    let first = layer.calibrated_launches(at(0xa000), 0, 2, 6, false).unwrap();
    let second = layer.calibrated_launches(at(0xc000), 2, 4, 6, false).unwrap();
    assert_eq!(
        first.map(|launch| launch.symbol),
        [
            "euhedral_q4_expert_gather_bf16",
            "euhedral_q4_calibrated_quantize",
            "euhedral_q4_calibrated_gate_up_swiglu",
            "euhedral_q4_calibrated_quantize",
            "euhedral_q4_calibrated_down",
            "euhedral_q4_expert_weight_bf16",
        ]
    );
    let argument = |launch: &Launch, index| launch.args.arguments().words()[index];
    assert_eq!(argument(&second[0], 0) - argument(&first[0], 0), 2 * 8);
    assert_eq!(argument(&second[0], 2) - argument(&first[0], 2), 2 * 128 * 2);
    assert_eq!(argument(&second[1], 1) - argument(&first[1], 1), 2 * (72 + 128 * 2));
    assert_eq!(argument(&second[5], 1) - argument(&first[5], 1), 2 * 128 * 2);
    assert_eq!(argument(&second[2], 1), 0xc000);
    assert_eq!(argument(&second[4], 1), 0xd000);
    assert!(layer.calibrated_launches(at(0xc000), 3, 4, 6, false).is_err());
    assert!(layer.calibrated_launches(at(0xc000), 0, 1, 9, false).is_err());
    assert!(layer.calibrated_launches(at(u64::MAX - 255), 0, 1, 6, false).is_err());
}

#[test]
fn exact_calibrated_stages_use_scalar_projections_on_a_tensor_core_device() {
    let layer = calibrated_layer(true);
    let relaxed = layer.calibrated_launches(at(0xa000), 0, 8, 8, false).unwrap();
    let exact = layer.calibrated_launches(at(0xa000), 0, 8, 8, true).unwrap();
    assert_eq!(relaxed[2].symbol, "euhedral_q4_calibrated_mma_gate_up");
    assert_eq!(relaxed[4].symbol, "euhedral_q4_calibrated_mma_down");
    assert_eq!(exact[2].symbol, "euhedral_q4_calibrated_gate_up_swiglu");
    assert_eq!(exact[4].symbol, "euhedral_q4_calibrated_down");
    for step in [0, 1, 3, 5] {
        assert_eq!(relaxed[step].line(), exact[step].line());
    }
}

#[test]
fn indexed_spans_share_the_gather_region_and_keep_their_original_pair_weights() {
    let layer = calibrated_layer(true);
    let pack = layer.pack_mixed(4).unwrap();
    let control = layer.calibrated_launches(at(0xa000), 0, 2, 6, false).unwrap();
    let shared = pack.args.arguments().words()[1];
    assert_eq!(shared, control[0].args.arguments().words()[2]);
    for (first, rows) in [(0, 2), (2, 4)] {
        let indexed = layer.indexed_launches(at(0xc000), first, rows, 6, 4, false).unwrap();
        let old = layer.calibrated_launches(at(0xc000), first, rows, 6, false).unwrap();
        let gate = indexed[0].args.arguments();
        assert_eq!(gate.words()[0], shared);
        assert_eq!(gate.words()[7], old[0].args.arguments().words()[0]);
        assert_eq!(gate.words()[8], 4);
        for step in 1..4 {
            assert_eq!(indexed[step].line(), old[step + 2].line());
        }
    }
    assert!(layer.pack_mixed(5).is_err());
    assert!(layer.indexed_launches(at(0xc000), 2, 4, 6, 2, false).is_err());
    assert!(layer.indexed_launches(at(0xc000), 2, 4, 6, 5, false).is_err());
    assert!(layer.indexed_launches(at(0xc000), 3, 4, 6, 4, false).is_err());
}

#[test]
fn a_failed_indexed_projection_keeps_its_lease_until_retirement() {
    let stage = MoeExpert::indexed(Arc::new(calibrated_layer(false)), 2);
    let (lanes, _) = FakeTimeline::pool(&["lane"]);
    let harness = StageHarness::new(lanes).on_lane(LaneId(0)).unwrap();
    let log = Log::default();
    let plan = block();
    plan.hold(2, Lease::boxed(0xa000, Some(marker(3)), &log));
    let host = Host::new(plan).answering(Err(fatal("projection failed")));
    assert!(matches!(
        harness.run(&stage as &dyn Stage<Host>, &host).result,
        Err(StageError::Fatal(_))
    ));
    assert!(host.log.lines()[0].contains("input: Indexed"));
    harness.abandoned(&stage as &dyn Stage<Host>, &host, LaneId(0)).unwrap();
    assert!(log.lines().is_empty());
    <MoeExpert as Stage<Host>>::retired(&stage, &host, false);
    assert_eq!(log.lines(), ["close 0xa000"]);
}
