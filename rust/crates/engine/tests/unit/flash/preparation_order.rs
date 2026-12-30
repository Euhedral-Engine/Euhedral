use euhedral_inference_edrl::Qwen4MoeStorage;
use euhedral_inference_edrl::tiny_flash::tiny_config;

use super::*;

#[test]
fn all_flash_block_paths_follow_the_owner_lanes_preparation_marker() {
    let mut config = tiny_config();
    config.qwen4_moe = Some(Qwen4MoeStorage {
        draft_bf16: false,
        source_revision: "test".into(),
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; config.text.num_layers as usize],
        ple_scale_bits: 1.0f32.to_bits(),
    });

    for plan in [
        DensePlan::from_config(&config).unwrap(),
        DensePlan::with_moe(&config, 8).unwrap(),
        DensePlan::with_grouped_moe(&config, 8).unwrap(),
        DensePlan::with_indexed_moe(&config, 16).unwrap(),
        DensePlan::with_resident_prefill(&config).unwrap(),
        DensePlan::with_device_routing(&config, Layers::default()).unwrap(),
        DensePlan::with_verification_moe(&config, 8).unwrap(),
    ] {
        let embed = plan.index_of(NodeKind::Embed).unwrap();
        let mut waits_for_embed = vec![false; plan.nodes().len()];
        for (index, node) in plan.nodes().iter().enumerate() {
            waits_for_embed[index] = index == embed
                || node
                    .after
                    .iter()
                    .chain(&node.completed)
                    .any(|prior| waits_for_embed[*prior]);
            match node.kind {
                NodeKind::Block(_) => assert!(waits_for_embed[index], "{:?} has no preparation dependency", node.kind),
                NodeKind::PleIds | NodeKind::PleGather(_) => assert!(!waits_for_embed[index]),
                _ => {}
            }
        }
    }
}
