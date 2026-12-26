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
