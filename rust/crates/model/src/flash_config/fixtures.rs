//! A small Flash-Next configuration the artifact reader accepts.

use euhedral_inference_edrl::{
    AttentionConfig, FlashConfig, FlashLayerType, GdnConfig, HyperConnectionConfig, MoeConfig, MtpConfig, NgramConfig,
    PleConfig, QsaConfig, TextConfig, VisionConfig,
};

/// A small configuration the artifact reader accepts: two text layers, one of each mixer, 3 routed experts per
/// layer of which 2 serve a token.
pub fn flash_config() -> FlashConfig {
    FlashConfig {
        qwen4_moe: None,
        text: TextConfig {
            vocab_size: 32,
            hidden_size: 128,
            num_layers: 2,
            max_position_embeddings: 4096,
            rms_norm_epsilon: 1e-6,
            hidden_activation: "silu".into(),
            tie_word_embeddings: false,
            bos_token_id: 1,
            eos_token_id: 2,
            layer_types: vec![FlashLayerType::GatedDeltaNet, FlashLayerType::SparseAttention],
        },
        attention: AttentionConfig {
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10000.0,
            mrope_section: vec![1, 1, 1],
            mrope_interleaved: true,
            output_gate: "sigmoid".into(),
            full_attention_interval: 2,
        },
        gdn: GdnConfig {
            num_key_heads: 1,
            num_value_heads: 2,
            key_head_dim: 16,
            value_head_dim: 64,
            conv_kernel_dim: 4,
            ssm_dtype: "float32".into(),
        },
        qsa: QsaConfig {
            indexer_budget: 8,
            compress_ratio: 4,
            head_dim: 16,
            kv_heads: 1,
            num_heads: 2,
        },
        moe: MoeConfig {
            num_experts: 3,
            experts_per_token: 2,
            intermediate_size: 128,
            shared_expert_intermediate_size: 128,
        },
        hyper_connection: HyperConnectionConfig { count: 2, lowrank: 4 },
        ngram: NgramConfig {
            size: 2,
            vocab_size_base: 100,
            heads_per_ngram: 2,
            vocab_divisible_by: 1,
            split_parts: 2,
            shard_rows: 16,
            layer_multipliers: vec![3, 5],
            heads_offsets: vec![0, 10],
            heads_vocab_sizes: vec![10, 12],
        },
        ple: PleConfig {
            layers: vec![1],
            embed_dim: 64,
            conv_kernel_size: 4,
        },
        mtp: MtpConfig {
            num_layers: 1,
            hybrid: true,
            layer_types: vec![FlashLayerType::GatedDeltaNet],
            rope_theta: 10000.0,
            use_dedicated_embeddings: false,
            use_hidden_state_from_layer: -1,
        },
        vision: VisionConfig {
            depth: 1,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            in_channels: 3,
            patch_size: 2,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 24,
            num_position_embeddings: 8,
            hidden_activation: "gelu".into(),
            deepstack_visual_indexes: vec![0],
            image_token_id: 3,
            video_token_id: 4,
            start_token_id: 5,
            end_token_id: 6,
        },
    }
}
