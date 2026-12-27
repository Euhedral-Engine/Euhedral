use super::*;

#[test]
fn a_group_submits_its_ready_pairs_before_fetching_cold_pairs_and_finishing() {
    let plan = DensePlan::with_grouped_moe(&tiny_config(), 8).unwrap();
    let at = |kind| plan.index_of(kind).unwrap();
    let [planning, fetch_all, group, finish] = [
        at(NodeKind::MoePlan(1)),
        at(NodeKind::MoeFetchAll(1)),
        at(NodeKind::MoeGroup(1)),
        at(NodeKind::MoeFinish(1)),
    ];
    let nodes = plan.nodes();
    assert_eq!(nodes[fetch_all].after, [planning]);
    assert_eq!(nodes[group].after, [fetch_all, planning]);
    assert!(nodes[group].completed.is_empty());
    assert!(nodes[finish].after.contains(&group));
    for index in 0..8 {
        let fetch = at(NodeKind::MoeFetch(1, index));
        let expert = at(NodeKind::MoeExpert(1, index));
        assert_eq!(nodes[fetch].after, [group]);
        assert!(nodes[fetch].completed.is_empty());
        assert_eq!(nodes[expert].after, [fetch, planning]);
        assert!(nodes[finish].after.contains(&expert));
    }
    assert!(DensePlan::with_grouped_moe(&tiny_config(), 9).is_err());
}

#[test]
fn the_default_step_groups_only_eligible_one_row_calibrated_experts() {
    use euhedral_inference_edrl::Qwen4MoeStorage;

    use crate::flash::step::Buckets;

    let legacy = tiny_config();
    let mut calibrated = legacy.clone();
    calibrated.qwen4_moe = Some(Qwen4MoeStorage {
        draft_bf16: false,
        source_revision: "synthetic-fixture".to_owned(),
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; calibrated.text.num_layers as usize],
        ple_scale_bits: 1.0f32.to_bits(),
    });
    for width in [1, 2, 8, 9] {
        let buckets = Buckets::new(512, 256, width).unwrap();
        assert_eq!(
            buckets
                .plan(&calibrated, 1)
                .unwrap()
                .index_of(NodeKind::MoeGroup(0))
                .is_some(),
            (2..=8).contains(&width),
        );
        for bucket in buckets.sizes() {
            assert!(
                buckets
                    .plan(&legacy, bucket)
                    .unwrap()
                    .index_of(NodeKind::MoeGroup(0))
                    .is_none()
            );
            if bucket != 1 {
                assert!(
                    buckets
                        .plan(&calibrated, bucket)
                        .unwrap()
                        .index_of(NodeKind::MoeGroup(0))
                        .is_none()
                );
            }
        }
    }
}

#[test]
fn verifier_plan_reuses_middle_storage_and_limits_the_fallback_chain_to_two_rows() {
    use crate::flash::step::Buckets;
    use euhedral_inference_edrl::Qwen4MoeStorage;

    let mut config = tiny_config();
    let buckets = Buckets::new(512, 256, 8).unwrap();
    assert!(buckets.verification_plan(&config).is_err());
    config.qwen4_moe = Some(Qwen4MoeStorage {
        draft_bf16: false,
        source_revision: "synthetic-fixture".to_owned(),
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; config.text.num_layers as usize],
        ple_scale_bits: 1.0f32.to_bits(),
    });
    let (storage, verification) = buckets.verification_plan(&config).unwrap();
    assert_eq!(storage, buckets.bucket_for(2).unwrap());
    let ready = verification.index_of(NodeKind::MoeGroup(0)).unwrap();
    let cold = verification.index_of(NodeKind::MoeFetch(0, 15)).unwrap();
    let expert = verification.index_of(NodeKind::MoeExpert(0, 15)).unwrap();
    let finish = verification.index_of(NodeKind::MoeFinish(0)).unwrap();
    assert_eq!(verification.nodes()[cold].after, [ready]);
    assert!(verification.nodes()[finish].after.contains(&expert));
    assert!(verification.index_of(NodeKind::MoeExpert(0, 16)).is_none());
    let ordinary = buckets.plan(&config, storage).unwrap();
    assert!(ordinary.index_of(NodeKind::MoeGroup(0)).is_none());
    assert!(ordinary.index_of(NodeKind::MoeExpert(0, 127)).is_some());
    assert!(Buckets::new(1, 256, 8).unwrap().verification_plan(&config).is_err());
}

#[test]
fn each_indexed_reader_waits_for_the_mixed_pack_and_its_own_fetch() {
    use crate::flash::step::Buckets;
    use euhedral_inference_edrl::Qwen4MoeStorage;
    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.moe.intermediate_size = 512;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel;
    let bare = Buckets::new(4096, 256, 8).unwrap();
    let buckets = bare.with_prefill_kernels(|_| true);
    let ordinary = |plan: DensePlan| {
        assert!(plan.nodes().iter().all(|node| !matches!(
            node.kind,
            NodeKind::MoePack(_) | NodeKind::MoeIndexedExpert(..) | NodeKind::MoeIndexedFinish(_)
        )))
    };
    ordinary(buckets.plan(&config, 4096).unwrap());
    config.qwen4_moe = Some(Qwen4MoeStorage {
        draft_bf16: false,
        source_revision: "fixture".into(),
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; config.text.num_layers as usize],
        ple_scale_bits: 1.0f32.to_bits(),
    });
    let gather = DensePlan::with_moe(&config, 256).unwrap();
    assert_eq!(bare.plan(&config, 4096).unwrap(), gather);
    for missing in [Qwen4Kernel::IndexedGateUp, Qwen4Kernel::IndexedMmaGateUp] {
        let partial = bare.with_prefill_kernels(|kernel| kernel != missing);
        assert_eq!(partial.plan(&config, 4096).unwrap(), gather);
        assert_eq!(partial.plan(&config, 1).unwrap(), buckets.plan(&config, 1).unwrap());
        assert_eq!(
            partial.verification_plan(&config).unwrap(),
            buckets.verification_plan(&config).unwrap()
        );
    }
    for rows in [1, 2, 16] {
        ordinary(buckets.plan(&config, buckets.bucket_for(rows).unwrap()).unwrap());
    }
    ordinary(buckets.verification_plan(&config).unwrap().1);
    ordinary(DensePlan::with_device_routing(&config, Default::default()).unwrap());
    ordinary(
        Buckets::new(2048, 256, 8)
            .unwrap()
            .with_prefill_kernels(|_| true)
            .plan(&config, 2048)
            .unwrap(),
    );
    let plan = buckets.plan(&config, 4096).unwrap();
    assert!(
        plan.nodes()
            .iter()
            .all(|node| !matches!(node.kind, NodeKind::MoeExpert(..) | NodeKind::MoeGroup(_)))
    );
    let at = |kind| plan.index_of(kind).unwrap();
    let nodes = plan.nodes();
    for layer in 0..config.text.num_layers as usize {
        let pack = at(NodeKind::MoePack(layer));
        let planning = at(NodeKind::MoePlan(layer));
        let finish = at(NodeKind::MoeIndexedFinish(layer));
        assert_eq!(nodes[pack].after, [at(NodeKind::Block(layer))]);
        assert_eq!(nodes[planning].completed, [at(NodeKind::MoeRoute(layer))]);
        for index in 0..256 {
            let reader = at(NodeKind::MoeIndexedExpert(layer, index));
            let fetch = at(NodeKind::MoeFetch(layer, index));
            assert_eq!(nodes[reader].after, [fetch, planning, pack]);
            assert!(nodes[reader].completed.is_empty());
            assert!(nodes[finish].after.contains(&reader));
        }
    }
    config.moe.intermediate_size = 1024;
    ordinary(buckets.plan(&config, 4096).unwrap());
}

#[test]
fn wider_prefill_buckets_share_the_pack_when_both_projections_resolve() {
    use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel;
    use euhedral_inference_edrl::Qwen4MoeStorage;

    use crate::flash::step::Buckets;

    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    config.moe.intermediate_size = 512;
    config.qwen4_moe = Some(Qwen4MoeStorage {
        source_revision: "test".to_owned(),
        draft_bf16: false,
        activation_scale_bits: vec![[1.0_f32.to_bits(); 2]; config.text.num_layers as usize],
        ple_scale_bits: 1.0_f32.to_bits(),
    });
    let has_pack = |buckets: Buckets, rows| {
        buckets
            .plan(&config, rows)
            .unwrap()
            .nodes()
            .iter()
            .any(|node| matches!(node.kind, NodeKind::MoePack(_)))
    };
    for rows in [4096, 4352, 7680, 7936] {
        let buckets = Buckets::new(rows, 256, 8).unwrap();
        let ready = buckets.with_prefill_kernels(|_| true);
        assert!(has_pack(ready, rows));
        assert!(!has_pack(ready, 16));
        assert!(!has_pack(ready, 1));
        for missing in [Qwen4Kernel::IndexedGateUp, Qwen4Kernel::IndexedMmaGateUp] {
            let fallback = buckets.with_prefill_kernels(|kernel| kernel != missing);
            assert!(!has_pack(fallback, rows));
        }
    }
}

#[test]
fn bank_consumers_wait_for_pack_descriptor_and_shared_without_fetching() {
    use crate::flash::step::Buckets;
    use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel::*;
    use euhedral_inference_edrl::Qwen4MoeStorage;
    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.moe.intermediate_size = 512;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    let ordinary = Buckets::new(7936, 256, 8).unwrap();
    let buckets = ordinary.with_prefill_kernels(|_| true);
    config.qwen4_moe = Some(Qwen4MoeStorage {
        draft_bf16: false,
        source_revision: "fixture".into(),
        activation_scale_bits: vec![[1f32.to_bits(); 2]; config.text.num_layers as usize],
        ple_scale_bits: 1f32.to_bits(),
    });
    let compact = buckets.plan(&config, 7936).unwrap();
    let fallback = |candidate: Buckets| {
        let plan = candidate.plan(&config, 7936).unwrap();
        assert_eq!(plan, compact);
        assert!(!candidate.uses_bank(7936, true, false).unwrap());
    };
    let unindexed = ordinary.with_resident_prefill(&config, true, true, false, |_| true);
    assert_eq!(
        unindexed.plan(&config, 7936).unwrap(),
        ordinary.plan(&config, 7936).unwrap()
    );
    assert!(!unindexed.uses_bank(7936, true, false).unwrap());
    fallback(buckets.with_resident_prefill(&config, false, true, false, |_| true));
    fallback(buckets.with_resident_prefill(&config, true, false, false, |_| true));
    fallback(buckets.with_resident_prefill(&config, true, true, true, |_| true));
    for missing in [
        BankCheck,
        BankGateMma,
        BankGateScalar,
        BankPackDown,
        BankDownMma,
        BankDownScalar,
    ] {
        fallback(buckets.with_resident_prefill(&config, true, true, false, |k| k != missing));
    }
    let resident = buckets.with_resident_prefill(&config, true, true, false, |_| true);
    assert_eq!(resident.sizes(), buckets.sizes());
    for size in [1, 16] {
        assert_eq!(
            resident.plan(&config, size).unwrap(),
            buckets.plan(&config, size).unwrap()
        );
    }
    assert_eq!(
        resident.verification_plan(&config).unwrap(),
        buckets.verification_plan(&config).unwrap()
    );
    assert!(resident.uses_bank(17, true, false).unwrap());
    assert!(resident.uses_bank(17, false, false).is_err());
    assert!(resident.uses_bank(17, true, true).is_err());
    assert!(!resident.uses_bank(1, false, false).unwrap());
    assert!(!resident.uses_bank(2, false, true).unwrap());
    assert!(!resident.uses_bank(16, true, false).unwrap());
    let plan = resident.plan(&config, 7936).unwrap();
    plan.spec(LaneId(0)).unwrap();
    for i in 0..config.text.num_layers as usize {
        let at = |kind| plan.index_of(kind).unwrap();
        assert_eq!(
            plan.nodes()[at(NodeKind::MoeIndexedFinish(i))].after,
            [
                at(NodeKind::MoeShared(i)),
                at(NodeKind::MoePlan(i)),
                at(NodeKind::MoePack(i))
            ]
        );
        assert_eq!(
            plan.nodes()[at(NodeKind::MoePlan(i))].completed,
            [at(NodeKind::MoeRoute(i))]
        );
        assert!(plan.index_of(NodeKind::MoeFetch(i, 0)).is_none());
        assert!(compact.index_of(NodeKind::MoeFetch(i, 0)).is_some());
    }
}
