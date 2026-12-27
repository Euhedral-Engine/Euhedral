use euhedral_inference_settings::{ModelSettings, SingleTermMask};

use super::*;

/// The container magic every artifact starts with.
const MAGIC: u32 = 0x5157_454E;

fn head(version: u32, architecture: u32) -> [u8; DETECT_BYTES] {
    let mut bytes = [0u8; DETECT_BYTES];
    bytes[..4].copy_from_slice(&MAGIC.to_be_bytes());
    bytes[4..8].copy_from_slice(&version.to_be_bytes());
    bytes[8..].copy_from_slice(&architecture.to_be_bytes());
    bytes
}

#[test]
fn a_flash_next_head_selects_its_family_and_an_unknown_architecture_is_refused_by_value() {
    assert_eq!(family_of(&head(3, 1)).expect("flash"), ModelFamily::FlashNextV3);
    let refused = family_of(&head(3, 7)).expect_err("unknown architecture").to_string();
    assert!(refused.contains("architecture 7"), "{refused}");
}

#[test]
fn an_int8_output_head_can_start_when_speculation_is_disabled() {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.qwen4_int8_output_head = Some("head.int8".into());
    let reason = check_settings(&settings)
        .expect_err("artifact speculation requested")
        .to_string();
    assert!(reason.contains("requires speculation.mode=none"), "{reason}");
    settings.speculation.mode = SpeculationMode::None;
    check_settings(&settings).expect("ordinary decoding is accepted");
}

#[test]
fn a_flash_next_start_refuses_a_single_term_mask_naming_it() {
    let mut kernels = KernelSettings::default();
    no_single_term(&kernels).expect("none is accepted");
    kernels.nvfp4_single_term = SingleTermMask::parse("mlp@22-63").expect("mask");
    let refused = no_single_term(&kernels).expect_err("a mask").to_string();
    assert!(
        refused.contains("`mlp@22-63`") && refused.contains("no single-term kernels"),
        "{refused}"
    );
}

#[test]
fn a_flash_next_start_refuses_the_chunked_recurrence_naming_the_setting() {
    let mut settings = Settings::with_model(ModelSettings::default());
    check_settings(&settings).expect("an unset route is accepted");
    settings.kernels.gdn_prompt_recurrence = Auto::Value(GdnPromptRecurrence::Rows);
    check_settings(&settings).expect("rows is accepted");
    settings.kernels.gdn_prompt_recurrence = Auto::Value(GdnPromptRecurrence::Chunked);
    let refused = check_settings(&settings).expect_err("chunked").to_string();
    assert!(
        refused.contains("kernels.gdn-prompt-recurrence") && refused.contains("`chunked`"),
        "{refused}"
    );
}

#[test]
fn flash_next_accepts_stated_prefill_widths_the_kernels_can_serve() {
    let mut settings = Settings::with_model(ModelSettings::default());
    for rows in [1, 2048, 4096, 4352, 7936] {
        settings.batching.prefill_chunk_tokens = Auto::Value(rows);
        check_settings(&settings).expect("a supported width");
    }
    for rows in [0, 4097, 8192] {
        settings.batching.prefill_chunk_tokens = Auto::Value(rows);
        let error = check_settings(&settings).expect_err("an unsupported width").to_string();
        assert!(
            error.contains(&format!("batching.prefill-chunk-tokens is {rows}")),
            "{error}"
        );
    }
}

#[test]
fn each_family_has_its_own_name() {
    assert_eq!(family_name(ModelFamily::DenseV2), "dense");
    assert_eq!(family_name(ModelFamily::FlashNextV3), "flash-next");
}

#[test]
fn a_foreign_version_or_magic_is_refused_naming_it() {
    let version = family_of(&head(9, 0)).expect_err("version").to_string();
    assert!(version.contains("version 9"), "{version}");
    let mut foreign = head(3, 1);
    foreign[0] ^= 0xff;
    assert!(
        family_of(&foreign)
            .expect_err("magic")
            .to_string()
            .contains("not an EDRL file")
    );
}

#[test]
fn automatic_sequences_are_one_and_more_than_one_is_refused_not_clamped() {
    let mut settings = Settings::with_model(ModelSettings::default());
    for stated in [0, 1] {
        settings.batching.max_sequences = stated;
        assert_eq!(one_sequence(&settings.batching).expect("one"), 1);
    }
    settings.batching.max_sequences = 4;
    let refused = one_sequence(&settings.batching).expect_err("refused").to_string();
    assert!(refused.contains("batching.max-sequences is 4"), "{refused}");
}

#[test]
fn settings_a_flash_engine_cannot_serve_are_refused_naming_the_setting_and_the_streams_are_returned() {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.memory.weight_streaming.gpu_streams = 3;
    assert_eq!(check_settings(&settings).expect("served"), (3, KvFormat::Nvfp4));
    settings.memory.weight_streaming.gpu_streams = 0;
    let streams = check_settings(&settings).expect_err("no streams").to_string();
    assert!(streams.contains("gpu-streams is 0"), "{streams}");
    settings.memory.weight_streaming.gpu_streams = 3;
    settings.batching.max_sequences = 2;
    let sequences = check_settings(&settings).expect_err("two sequences").to_string();
    assert!(sequences.contains("max-sequences is 2"), "{sequences}");
    settings.batching.max_sequences = 1;
    settings.context.kv_cache_format = Auto::Value(KvFormat::Nvfp4);
    assert_eq!(check_settings(&settings).unwrap().1, KvFormat::Nvfp4);
    settings.context.kv_cache_format = Auto::Value(KvFormat::Fp8);
    assert_eq!(check_settings(&settings).unwrap().1, KvFormat::Fp8);
    settings.context.kv_cache_format = Auto::Value(KvFormat::Bf16);
    let cache = check_settings(&settings).expect_err("BF16 cache").to_string();
    for value in ["kv-cache-format", "bf16", "auto", "nvfp4", "fp8"] {
        assert!(cache.contains(value), "{cache}");
    }
}
