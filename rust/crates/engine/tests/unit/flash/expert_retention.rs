use super::*;

#[test]
fn flash_teardown_frees_expert_backing_only_after_confirmed_device_writes() {
    let unconfirmed = Release::from_close(Ok(()), None, || true).after_teardown(|| false);
    assert!(matches!(
        unconfirmed,
        Release::Keep("the device did not confirm every expert write")
    ));

    let retired = Release::from_close(Ok(()), None, || true).after_teardown(|| true);
    assert!(matches!(retired, Release::Free));
}

#[test]
fn late_disk_quarantine_prevents_confirmed_model_release() {
    let before_close = Release::from_close(Ok(()), None, || true).after_teardown(|| true);
    assert_eq!(
        before_close.after_disk_teardown(|| false),
        Release::Keep("the disk did not return every prepared PLE slot")
    );
    assert_eq!(before_close.after_disk_teardown(|| true), Release::Free);
    let earlier = Release::Keep("the earlier failure remains visible");
    assert_eq!(earlier.after_disk_teardown(|| panic!("already refused")), earlier);
}

#[test]
fn the_mapped_fixed_arena_counts_only_against_process_pinned_headroom() {
    let fixed = 1_017_118_720;
    let extra_pool_users = 18_374_656;
    let pinned = fixed + 28_377_088;
    let pool = 257_852_400;
    assert_eq!(
        ple_pinned_headroom(2 << 30, pool, pinned, fixed, extra_pool_users),
        211_100_656
    );
    let tight_process = pinned + extra_pool_users + 19;
    assert_eq!(
        ple_pinned_headroom(tight_process, pool, pinned, fixed, extra_pool_users),
        19
    );
    assert_eq!(ple_pinned_headroom(2 << 30, 20, pinned, fixed, extra_pool_users), 0);
}

#[test]
fn lookahead_is_ineligible_when_only_a_resident_prefill_symbol_is_missing() {
    use euhedral_inference_edrl::Qwen4MoeStorage;

    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.moe.intermediate_size = 512;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    config.qwen4_moe = Some(Qwen4MoeStorage {
        draft_bf16: false,
        source_revision: "fixture".into(),
        activation_scale_bits: vec![[1f32.to_bits(); 2]; config.text.num_layers as usize],
        ple_scale_bits: 1f32.to_bits(),
    });
    let rows = MAX_INDEXED_PREFILL_CHUNK_TOKENS as u32;
    let missing_prefill = |kernel| kernel != Qwen4Kernel::BankGateMma;
    assert!(indexed_prefill_kernels(missing_prefill));
    assert!(supports_lookahead_prefill(&config, rows, true, true, false, |_| true));
    assert!(!supports_lookahead_prefill(
        &config,
        rows,
        true,
        true,
        false,
        missing_prefill
    ));
}
