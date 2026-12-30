use super::*;

use euhedral_inference_edrl::tiny_flash::tiny_config;

#[test]
fn compact_prompts_require_an_indexed_maximum_and_serve_every_tail() {
    use euhedral_inference_edrl::Qwen4MoeStorage;

    let mut config = tiny_config();
    config.qwen4_moe = Some(Qwen4MoeStorage {
        source_revision: "synthetic-fixture".into(),
        draft_bf16: true,
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; 2],
        ple_scale_bits: 1.0f32.to_bits(),
    });
    config.text.hidden_size = 2048;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    config.moe.intermediate_size = 512;

    for width in [2048, 4095, 4097, 7168] {
        let buckets = Buckets::for_graph(width, &config, true, true, false, |_| true).unwrap();
        assert!(buckets.compact_prompts().is_err(), "{width}");
    }
    for width in [4096, 6656, 6912] {
        let buckets = Buckets::for_graph(width, &config, true, true, false, |_| true)
            .unwrap()
            .compact_prompts()
            .unwrap();
        for tail in [1, 2, 16, 17, width] {
            assert!(
                buckets.uses_bank(tail, true, false).unwrap(),
                "{width} with tail {tail}"
            );
        }
    }
}
