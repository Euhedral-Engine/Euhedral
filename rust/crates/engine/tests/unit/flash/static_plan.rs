use super::*;

#[test]
fn the_device_graph_finishes_after_the_routed_and_shared_gpu_branches() {
    let config = tiny_config();
    let plan = DensePlan::with_device_routing(&config).expect("device graph");
    plan.spec(LaneId(0)).expect("valid dependency graph");
    for layer in 0..config.text.num_layers as usize {
        let at = |kind| plan.index_of(kind).expect("graph stage");
        let block = at(NodeKind::Block(layer));
        let route = at(NodeKind::MoeDeviceRoute(layer));
        let shared = at(NodeKind::MoeShared(layer));
        let finish = at(NodeKind::MoeFinish(layer));
        assert_eq!(plan.nodes()[route].after, [block]);
        assert_eq!(plan.nodes()[shared].after, [block]);
        assert_eq!(plan.nodes()[finish].after, [shared, route]);
        assert_eq!(plan.nodes()[at(NodeKind::End(layer))].after, [finish]);
        assert!(plan.index_of(NodeKind::MoeRoute(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoePlan(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoeFetchAll(layer)).is_none());
        assert!(plan.index_of(NodeKind::MoeFetch(layer, 0)).is_none());
    }
}
