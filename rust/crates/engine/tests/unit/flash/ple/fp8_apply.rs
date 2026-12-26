use super::*;

#[test]
fn fp8_ple_expands_raw_rows_and_runs_bf16_projections_without_nvfp4_scratch() {
    let shard: Arc<dyn ShardBytes> = Arc::new(MemoryShard(vec![0; 3200]));
    let table = NgramRows::fp8(vec![shard], 100, 100, 32, 0.125).unwrap();
    let shape = PleShape::new(64, 2, 128, &ids(), &table, 3, 2, 1e-6).unwrap();
    let weights = PleWeights {
        key_proj: FixedLinear::Bf16(weight(0x100000)),
        value_proj: FixedLinear::Bf16(weight(0x110000)),
        ..weights()
    };
    let sizes = ScratchSizes {
        layer: shape.scratch_bytes(9),
        ..ScratchSizes::default()
    };
    let regions = regions_of(&shape, 2, 9, sizes);
    let apply = PleApply::new(shape, weights, at(0x190000), regions, device()).unwrap();
    let ops = apply.ops(9, false).unwrap();
    assert!(matches!(&ops[0], Op::Launch(launch) if launch.symbol == "euhedral_q4_ngram_expand_fp8"));
    for op in [&ops[1], &ops[3]] {
        assert!(matches!(op, Op::Launch(launch) if launch.symbol == "euhedral_q4_linear_tc_split_bf16"));
    }
}
