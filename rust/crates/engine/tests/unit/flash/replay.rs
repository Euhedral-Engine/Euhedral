use euhedral_inference_edrl::tiny_flash::tiny_config;

use super::*;
use crate::flash::plan::{DensePlan, NodeKind};

fn kinds() -> Vec<FlashLayerType> {
    (0..LAYERS)
        .map(|layer| {
            if layer % 4 == 3 {
                FlashLayerType::SparseAttention
            } else {
                FlashLayerType::GatedDeltaNet
            }
        })
        .collect()
}

#[test]
fn the_static_schedule_survives_short_host_or_runtime_reserves() {
    let kinds = kinds();
    let runtime = DEFAULT_RUNTIME_RESERVE_BYTES;
    let full = Layers::admit(&kinds, runtime, u64::MAX, false, 1);
    assert_eq!(full.count(), 30);
    let host = full.host_bytes();
    assert_eq!(Layers::admit(&kinds, runtime, host, false, 8), full);
    for plan in [
        Layers::admit(&kinds, runtime, host - 1, false, 1),
        Layers::admit(&kinds, runtime - 1, host, false, 1),
        Layers::admit(&kinds, runtime, host, true, 1),
        Layers::admit(&kinds[1..], runtime, host, false, 1),
    ] {
        assert_eq!(plan.count(), 0);
        assert_eq!(plan.host_bytes(), 0);
    }
}

#[test]
fn disabling_capture_keeps_the_original_static_schedule_and_reserves_no_recordings() {
    let mut config = tiny_config();
    config.text.layer_types = kinds();
    config.text.num_layers = LAYERS as u32;
    let layers = Layers::admit(
        &config.text.layer_types,
        DEFAULT_RUNTIME_RESERVE_BYTES,
        u64::MAX,
        false,
        0,
    );
    assert_eq!(layers.host_bytes(), 0);
    let plan = DensePlan::with_device_routing(&config, layers).unwrap();
    plan.spec(LaneId(0)).unwrap();
    let at = |kind| plan.index_of(kind).unwrap();
    for index in 0..LAYERS {
        let route = at(NodeKind::MoeDeviceRoute(index));
        assert_eq!(plan.nodes()[route].after, [at(NodeKind::Block(index))]);
        assert_eq!(plan.nodes()[at(NodeKind::End(index))].after, [route]);
    }
}

#[test]
fn only_gdn_groups_the_block_experts_and_injection_in_the_resident_graph() {
    let mut config = tiny_config();
    config.text.layer_types = kinds();
    config.text.num_layers = LAYERS as u32;
    let layers = Layers::admit(
        &config.text.layer_types,
        DEFAULT_RUNTIME_RESERVE_BYTES,
        u64::MAX,
        false,
        1,
    );
    let plan = DensePlan::with_device_routing(&config, layers).unwrap();
    plan.spec(LaneId(0)).unwrap();
    let at = |kind| plan.index_of(kind).unwrap();
    let mut last = at(NodeKind::Embed);
    for index in 0..LAYERS {
        let block = at(NodeKind::Block(index));
        if config.ple.layers.contains(&(index as i32)) {
            let ple = at(NodeKind::Ple);
            assert!(plan.nodes()[ple].after.contains(&last));
            last = ple;
        }
        assert_eq!(plan.nodes()[block].after, [last]);
        if index % 4 == 3 {
            let route = at(NodeKind::MoeDeviceRoute(index));
            last = at(NodeKind::End(index));
            assert_eq!(plan.nodes()[route].after, [block]);
            assert_eq!(plan.nodes()[last].after, [route]);
        } else {
            assert!(plan.index_of(NodeKind::MoeDeviceRoute(index)).is_none());
            assert!(plan.index_of(NodeKind::End(index)).is_none());
            last = block;
        }
    }
    assert_eq!(plan.nodes()[at(NodeKind::FinalMix)].after, [last]);
}
