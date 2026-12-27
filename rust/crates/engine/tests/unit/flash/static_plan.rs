use super::*;

#[test]
fn the_device_graph_submits_resident_experts_between_the_block_and_injection() {
    let config = tiny_config();
    let plan = DensePlan::with_device_routing(&config, Default::default()).expect("device graph");
    plan.spec(LaneId(0)).expect("valid dependency graph");
    for layer in 0..config.text.num_layers as usize {
        let at = |kind| plan.index_of(kind).expect("graph stage");
        let block = at(NodeKind::Block(layer));
        let experts = at(NodeKind::MoeDeviceRoute(layer));
        assert_eq!(plan.nodes()[experts].after, [block]);
        assert!(plan.nodes()[experts].completed.is_empty());
        assert_eq!(plan.nodes()[at(NodeKind::End(layer))].after, [experts]);
        assert!(plan.index_of(NodeKind::MoeShared(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoeFinish(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoeRoute(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoePlan(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoeFetchAll(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoeFetch(layer, 0)).is_none());
    }
}
