use super::*;
use crate::config::ModelConfig;

pub(crate) fn words() -> Vec<i32> {
    vec![
        1,
        5,
        5120,
        17408,
        32,
        8,
        128,
        8,
        248070,
        2,
        16,
        16,
        256,
        2048,
        248320,
        1e-6f32.to_bits() as i32,
        1e7f32.to_bits() as i32,
        5,
        5,
        19,
        33,
        47,
        61,
    ]
}

pub(crate) fn bytes(words: &[i32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn target() -> ModelConfig {
    ModelConfig {
        vocab_size: 248320,
        hidden_size: 5120,
        num_hidden_layers: 64,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        attention_head_dim: 1,
        intermediate_size: 1,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        linear_conv_kernel_dim: 1,
        rms_norm_epsilon: 1.0,
        rope_theta: 1.0,
        partial_rotary_factor: 1.0,
        max_position_embeddings: 1,
        layer_kinds: Vec::new(),
        num_experts: 0,
        tie_word_embeddings: false,
        attention_output_gate: true,
        mtp_layer_count: 0,
        draft_depth: None,
        dflash2: None,
    }
}

#[test]
fn the_artifacts_words_give_the_drafter() {
    let config = Dflash2Config::parse(&bytes(&words())).unwrap();
    assert_eq!(config.taps, [5, 19, 33, 47, 61]);
    assert_eq!(config.tap_width(), 5 * 5120);
    assert_eq!(config.conv_projection_width(), 2 * 2 * 320);
    assert_eq!(config.drafts_per_block(), 7);
    assert_eq!(config.mask_token, 248070);
}

#[test]
fn a_malformed_object_is_refused_with_what_it_holds() {
    let refused = |words: Vec<i32>| Dflash2Config::parse(&bytes(&words)).unwrap_err().to_string();
    assert!(refused(words()[..10].to_vec()).contains("10 words"));
    let mut bad_version = words();
    bad_version[0] = 2;
    assert!(refused(bad_version).contains("version 2"));
    let mut short_taps = words();
    short_taps.pop();
    assert!(refused(short_taps).contains("4 taps") || refused(words()[..22].to_vec()).contains("5 taps"));
    let mut small_block = words();
    small_block[7] = 1;
    assert!(refused(small_block).contains("block size 1"));
    let mut no_taps = words()[..18].to_vec();
    no_taps[17] = 0;
    assert!(refused(no_taps).contains("0 taps"));
    let mut odd_group = words();
    odd_group[10] = 7;
    assert!(refused(odd_group).contains("groups of 7"));
    assert!(
        Dflash2Config::parse(&[1, 2, 3])
            .unwrap_err()
            .to_string()
            .contains("3 bytes")
    );
}

#[test]
fn a_drafter_the_target_or_kernels_cannot_run_is_refused() {
    let target = target();
    let refused = |edit: &dyn Fn(&mut Dflash2Config)| {
        let mut config = Dflash2Config::parse(&bytes(&words())).unwrap();
        edit(&mut config);
        target.check_drafter(&config).unwrap_err().to_string()
    };
    assert!(
        target
            .check_drafter(&Dflash2Config::parse(&bytes(&words())).unwrap())
            .is_ok()
    );
    assert!(refused(&|c| c.taps[4] = 64).contains("layer 64"));
    assert!(refused(&|c| c.taps = vec![19, 5]).contains("increasing"));
    assert!(refused(&|c| c.hidden = 4096).contains("4096"));
    assert!(refused(&|c| c.head_dim = 64).contains("head dimension is 64"));
    assert!(refused(&|c| c.sliding_window = 4096).contains("window is 4096"));
    assert!(refused(&|c| c.block_size = 17).contains("attention tile"));
    assert!(refused(&|c| c.selector_rank = 2048).contains("rank"));
}
