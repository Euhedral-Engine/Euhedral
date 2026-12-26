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
