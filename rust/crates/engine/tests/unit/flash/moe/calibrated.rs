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
fn indexed_projections_share_the_gather_region_and_leave_weighting_to_the_finish() {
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
        for step in 1..3 {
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

#[test]
fn indexed_finish_weights_each_routed_pair_before_the_ordered_sum() {
    use crate::flash::moe::layer::MoeShape;
    use crate::flash::moe::routing::DescriptorLayout;
    use euhedral_inference_cuda::launch::moe_ops::ExpertGeometry;
    use euhedral_inference_model::flash::sequence::Op;

    let rows = 7936;
    let pairs = rows * 8;
    let layout = DescriptorLayout::new(256, 8, rows).unwrap();
    let geometry = ExpertGeometry::new(2048, 512, 0, 0x120000).unwrap();
    let shape = MoeShape::new(layout, geometry, 512)
        .unwrap()
        .with_calibrated_experts([0.125f32.to_bits(), 0.25f32.to_bits()])
        .unwrap();
    let device = Nvfp4Device::with_native_route(true, 8);
    let weights = weights(false);
    let regions = FlashRegions::over(
        at(0x1000_0000),
        rows,
        StreamShape::new(2048, 2).unwrap(),
        MoeLayer::scratch_sizes(&shape, &weights, &device),
    )
    .unwrap();
    let layer = MoeLayer::new(3, 5, shape, weights, regions, device, Arc::new(Source::default())).unwrap();
    let finish = layer.indexed_finish_ops(rows, pairs).unwrap();
    let [Op::Launch(weight), Op::Launch(combine), Op::Launch(shared)] = finish.as_slice() else {
        panic!("expected routing weights, ordered combine, and shared output");
    };
    assert_eq!(weight.symbol, "euhedral_q4_expert_weight_bf16");
    assert_eq!(weight.grid, [63488, 1, 1]);
    assert_eq!(combine.symbol, "euhedral_q4_expert_combine_bf16");
    assert_eq!(shared.symbol, "euhedral_q4_moe_finish_bf16");

    let pointer = |launch: &Launch, index| launch.args.arguments().words()[index];
    let base_pair = layer.descriptor().get() + layout.pairs_offset() as u64;
    assert_eq!(pointer(weight, 0), base_pair);
    assert_eq!(pointer(weight, 1), pointer(combine, 0));
    for (first, count) in [(0, 7), (7, 8), (15, 17), (32, 63456)] {
        let [_, _, down] = layer
            .indexed_launches(at(0x200000), first, count, pairs, rows, false)
            .unwrap();
        let previous = layer
            .calibrated_launches(at(0x200000), first, count, pairs, false)
            .unwrap();
        assert_eq!(pointer(&previous[5], 0), base_pair + 8 * u64::from(first));
        assert_eq!(pointer(&down, 2), pointer(weight, 1) + 4096 * u64::from(first));
    }

    assert!(matches!(
        layer.indexed_finish_ops(3, 0).unwrap().as_slice(),
        [Op::Zero { .. }, Op::Launch(_)]
    ));
    assert!(matches!(
        layer.indexed_finish_ops(3, 11).unwrap().as_slice(),
        [Op::Launch(weight), ..] if weight.grid == [11, 1, 1]
    ));
    assert!(layer.indexed_finish_ops(rows, pairs + 1).is_err());
    assert!(layer.indexed_finish_ops(rows + 1, pairs).is_err());
    assert!(layer.indexed_finish_ops(3, 25).is_err());
}

#[test]
fn a_cancelled_indexed_join_retires_partial_weighting_before_scratch_is_reused() {
    use crate::stages::{Unmarked, submit_on};
    use euhedral_gpu::fake::{FakeGpu, FakeKernel, FakeModule, FakeOp};
    use euhedral_gpu::{Args, CompileOptions, LaneEnqueue, Launch as Grid, Module, StreamOptions, open_shared_lanes};
    use euhedral_graph::Timeline;
    use euhedral_inference_model::flash::sequence::Op;

    let layer = Arc::new(calibrated_layer(false));
    let producer = MoeExpert::indexed(Arc::clone(&layer), 0);
    let skipped = MoeExpert::indexed(Arc::clone(&layer), 1);
    let gpu = FakeGpu::new();
    let scratch = gpu.alloc(1);
    let [_, _, down] = layer.indexed_launches(at(0xa000), 0, 2, 6, 3, false).unwrap();
    let finish = layer.indexed_finish_ops(3, 6).unwrap();
    let [Op::Launch(weight), Op::Launch(combine), Op::Launch(_)] = finish.as_slice() else {
        panic!("the join must weight, combine, then add the shared result");
    };

    assert_eq!(weight.symbol, "euhedral_q4_expert_weight_bf16");
    assert_eq!(combine.symbol, "euhedral_q4_expert_combine_bf16");

    // Represent one produced pair and its reuse on a distinct fake lane. The expected value at each
    // command makes the waits observable rather than relying on the fake scheduler's lane order.
    let transition = |name: &'static str, before, after| {
        gpu.define(name, move |memory, _, args| {
            let address = args.read::<u64>(0).unwrap();
            let bytes = memory.bytes_mut(address, 1)?;
            assert_eq!(bytes[0], before, "{name} ran before its input was ready");
            bytes[0] = after;
            Ok(())
        });
        FakeModule::from_source(&gpu, name, &CompileOptions::default())
            .unwrap()
            .kernel(name)
            .unwrap()
    };
    let down = transition(down.symbol, 0, 1);
    let weight = transition(weight.symbol, 1, 2);
    let reuse = transition("fresh_scratch", 2, 3);
    fn queue<E: LaneEnqueue<Kernel = FakeKernel>>(
        lane: &mut E,
        kernel: &FakeKernel,
        scratch: u64,
    ) -> Result<(), StageError> {
        // SAFETY: The fake allocation stays live until both lanes retire.
        unsafe { lane.launch(kernel, Grid::linear(1, 1), &Args::new().device(scratch)) }.map_err(fatal)
    }
    let lanes = open_shared_lanes(
        &gpu,
        &[("join", StreamOptions::default()), ("expert", StreamOptions::default())],
    )
    .unwrap();
    let home = lanes.pool.lane(LaneId(0)).unwrap();
    let expert = lanes.pool.lane(LaneId(1)).unwrap();
    let unmarked = Unmarked::new(2);
    let produced = submit_on(&**expert, [], &unmarked, |lane| queue(lane, &down, scratch)).unwrap();

    let leases = Log::default();
    let plan = block();
    plan.hold(0, Lease::boxed(0xa000, None, &leases));
    plan.hold(1, Lease::boxed(0xb000, None, &leases));
    let host = Host::new(plan).answering(Ok(Submitted::marker(produced)));
    let harness = StageHarness::new(Arc::clone(&lanes.queues)).on_lane(LaneId(1)).unwrap();
    let first = harness.run(&producer as &dyn Stage<Host>, &host);
    assert!(first.contract_breach().is_none());
    assert_eq!(first.result.unwrap().marker, Some(produced));
    host.cancel.store(true, Ordering::Release);
    assert!(
        harness
            .run(&skipped as &dyn Stage<Host>, &host)
            .result
            .unwrap()
            .marker
            .is_none()
    );
    assert_eq!(
        host.log.lines().len(),
        1,
        "only the indexed producer reached the submission queue"
    );
    assert!(host.log.lines()[0].contains("input: Indexed"));
    assert_eq!(
        leases.lines(),
        [
            format!("fence 0xa000 behind {}", produced.value),
            "close 0xa000".into(),
            "close 0xb000".into()
        ]
    );

    // The first join command was accepted while its ordered combine was refused. A retry of the
    // whole join would weight the same row twice, so the failure must publish a retirement marker.
    let failed = submit_on(&**home, [produced], &unmarked, |lane| {
        queue(lane, &weight, scratch)?;
        Err(fatal(combine.symbol))
    });
    assert!(matches!(failed, Err(StageError::Fatal(message)) if message == combine.symbol));
    let partial_finish = unmarked.latest(LaneId(0)).unwrap();
    assert_eq!(gpu.read(scratch, 1), [0]);
    assert!(
        unmarked
            .await_on(&**expert, |lane| lanes.pool.lane(lane).ok().map(|lane| lane.id()))
            .is_empty()
    );
    assert_eq!(unmarked.latest(LaneId(0)), None);
    submit_on(&**expert, [], &unmarked, |lane| queue(lane, &reuse, scratch)).unwrap();
    gpu.run_until_idle();
    assert_eq!(gpu.read(scratch, 1), [3]);
    let awaits: Vec<_> = gpu
        .log()
        .into_iter()
        .filter(|op| matches!(op, FakeOp::Await { .. }))
        .collect();
    assert_eq!(
        awaits,
        [
            FakeOp::Await {
                lane: 0,
                value: produced.value
            },
            FakeOp::Await {
                lane: 1,
                value: partial_finish
            },
        ]
    );
}
