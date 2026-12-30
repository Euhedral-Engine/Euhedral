use super::fixtures::flash_config;
use super::*;
use euhedral_inference_settings::KvFormat;

#[test]
fn the_dimensions_are_the_metadata_s_and_the_layer_split_is_counted() {
    let flash = flash_config();
    let config = FlashModelConfig::from_metadata(&flash.to_metadata()).unwrap();
    assert_eq!(config, FlashModelConfig::from_flash(&flash).unwrap());
    assert_eq!(config.num_layers, 2);
    assert_eq!(config.sparse_attention_layers, 1);
    assert_eq!(config.gdn_layers(), 1);
    assert_eq!(config.gdn_convolution_channels(), Some(2 * 16 + 2 * 64));
    assert_eq!((config.num_experts, config.experts_per_token), (3, 2));
}

#[test]
fn metadata_the_reader_refuses_is_refused_by_the_key_it_names() {
    let mut metadata = flash_config().to_metadata();
    metadata.remove("moe.experts_per_token").unwrap();
    let PlanError::Config(why) = FlashModelConfig::from_metadata(&metadata).unwrap_err() else {
        panic!("a missing key is a malformed configuration");
    };
    assert!(why.contains("moe.experts_per_token"), "{why}");
}

#[test]
fn a_kv_row_that_is_not_whole_nvfp4_rows_is_refused_with_its_width() {
    let mut flash = flash_config();
    flash.attention.head_dim = 64;
    let PlanError::Unsupported(why) = FlashModelConfig::from_flash(&flash).unwrap_err() else {
        panic!("an unsupported geometry");
    };
    assert!(why.contains("64 values") && why.contains("256"), "{why}");
}

#[test]
fn a_geometry_whose_sizes_overflow_is_refused_before_a_plan_wraps() {
    let mut flash = flash_config();
    flash.text.max_position_embeddings = u32::MAX;
    flash.attention.num_kv_heads = 1 << 30;
    flash.attention.num_heads = 1 << 30;
    flash.attention.head_dim = 1 << 30;
    let PlanError::Unsupported(why) = FlashModelConfig::from_flash(&flash).unwrap_err() else {
        panic!("an unsupported geometry");
    };
    assert!(why.contains("overflows"), "{why}");
}

#[test]
fn indexer_and_convolution_dimensions_the_sizing_divides_by_are_refused_at_zero() {
    let mut ratio = flash_config();
    ratio.qsa.compress_ratio = 0;
    assert!(matches!(
        FlashModelConfig::from_flash(&ratio),
        Err(PlanError::Unsupported(why)) if why.contains("compress ratio")
    ));
    let mut taps = flash_config();
    taps.gdn.conv_kernel_dim = 1;
    assert!(matches!(
        FlashModelConfig::from_flash(&taps),
        Err(PlanError::Unsupported(why)) if why.contains("1 taps")
    ));
}

#[test]
fn a_zero_routed_expert_width_is_refused_naming_it() {
    let mut flash = flash_config();
    flash.moe.intermediate_size = 0;
    assert!(matches!(
        FlashModelConfig::from_flash(&flash),
        Err(PlanError::Unsupported(why)) if why.contains("0 routed")
    ));
}

/// Two layers (one GDN, one sparse), hidden 128, 2 streams, KV 1 x 256, indexer 1 x 16 per 4 tokens, GDN 2 value
/// heads of 16 x 64 with a 4-tap convolution, 3 experts of which 2 serve a token, vocabulary 32.
fn config() -> FlashModelConfig {
    FlashModelConfig::from_flash(&flash_config()).unwrap()
}

#[test]
fn the_kv_cache_is_whole_pages_of_two_rows_per_kv_head_in_every_sparse_layer() {
    let config = config();
    let state = SequenceState::new(&config);
    // 1 sparse layer x 1 page x 256 tokens x (K + V) x 144 bytes x 1 row.
    assert_eq!(state.kv_bytes(1, KvFormat::Nvfp4), Some(256 * 2 * 144 + 16));
    assert_eq!(state.kv_bytes(256, KvFormat::Nvfp4), Some(256 * 2 * 144 + 16));
    assert_eq!(state.kv_bytes(257, KvFormat::Nvfp4), Some(2 * 256 * 2 * 144 + 48));
    assert_eq!(state.kv_bytes(0, KvFormat::Nvfp4), Some(0));
}

#[test]
fn the_indexer_keeps_one_bf16_key_per_complete_block_and_two_raw_tails() {
    let config = config();
    let state = SequenceState::new(&config);
    // 10 / 4 = 2 keys and two tails of 3 keys, of 1 head x 16 values x 2 bytes.
    assert_eq!(state.indexer_bytes(10), Some((2 + 6) * 16 * 2));
    // Fewer tokens than a block still keep one key.
    assert_eq!(state.indexer_bytes(1), Some((1 + 6) * 16 * 2));
}

#[test]
fn the_gdn_state_does_not_grow_with_the_context() {
    let config = config();
    let state = SequenceState::new(&config);
    // 1 layer: 2 value heads x 16 x 64 x 4 bytes, plus (2 x 16 + 2 x 64) channels x 3 inputs x 2 bytes.
    assert_eq!(state.gdn_state_bytes(), Some(2 * 16 * 64 * 4 + 160 * 3 * 2));
    assert_eq!(
        state.context_bytes(256, KvFormat::Nvfp4),
        Some(
            state.kv_bytes(256, KvFormat::Nvfp4).unwrap()
                + state.indexer_bytes(256).unwrap()
                + state.gdn_state_bytes().unwrap()
        )
    );
}

#[test]
fn the_workspace_counts_every_row_of_the_chunk_and_the_small_workspaces_and_the_logits() {
    let config = config();
    let state = SequenceState::new(&config);
    let stream = 2 * 128 * 2;
    // GDN: 160 channels + 2 x 2 x 64 = 416; attention: 2 x 2 x 256 + 2 x 1 x 256 = 1536; the wider, doubled twice.
    let mixer = 2 * 1536 * 2;
    let experts = 2 * (2 * 128 + 128) * 2 + 3 * 4 + 2 * 8;
    let per_token = 3 * stream + mixer + experts + 4 * 128 * 2;
    let logits = 8 * 32 * 4;
    assert_eq!(state.workspace_bytes(512), Some((512 + 17) * per_token + logits));
    assert_eq!(state.workspace_bytes(0), Some(17 * per_token + logits));
}

#[test]
fn a_shared_expert_whose_width_is_a_multiple_of_256_needs_no_padding_and_another_does() {
    let mut config = config();
    config.shared_expert_intermediate_size = 256;
    assert_eq!(SequenceState::new(&config).shared_down_padding_bytes(4096), Some(0));
    config.shared_expert_intermediate_size = 128;
    let state = SequenceState::new(&config);
    assert_eq!(state.padded_shared_width(), 256);
    // Per layer: scales 128 x 256 / 2 = 16384; plus 128 x 256 / 16 = 2048 aligned to 256 is 18432; plus the global
    // of 4 bytes, aligned again, is 18688. Two layers, and 4096 rows of 128 padded values in BF16.
    assert_eq!(state.shared_down_padding_bytes(4096), Some(2 * 18688 + 4096 * 128 * 2));
}

#[test]
fn a_size_that_overflows_is_none_not_a_wrapped_number() {
    let mut config = config();
    config.sparse_attention_layers = u64::MAX;
    assert_eq!(SequenceState::new(&config).kv_bytes(1 << 20, KvFormat::Nvfp4), None);
}

#[test]
fn the_calibrated_plan_reserves_gathered_bf16_rows_and_packed_scratch_for_each_pair() {
    let uncalibrated = config();
    let calibrated = FlashModelConfig {
        calibrated_experts: true,
        ..uncalibrated.clone()
    };
    let rows = 64;
    let legacy = SequenceState::new(&uncalibrated).workspace_bytes(rows).unwrap();
    let w4a4 = SequenceState::new(&calibrated).workspace_bytes(rows).unwrap();
    let packed_width = calibrated.hidden_size.max(calibrated.expert_intermediate_size);
    let bytes_per_pair = 2 * calibrated.hidden_size + packed_width / 2 + packed_width / 16;
    assert_eq!(
        w4a4 - legacy,
        (64 + 16 + 1) * calibrated.experts_per_token * bytes_per_pair
    );
}
