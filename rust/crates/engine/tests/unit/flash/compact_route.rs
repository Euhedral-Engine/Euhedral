use super::prefill_restore_arguments;

#[test]
fn a_compact_prefill_restore_receives_the_resolved_wave_and_both_status_words() {
    let resolved = 0x1_0000_0000;
    let status = 0x2_0000_0000;
    let args = prefill_restore_arguments(resolved, 7, status).arguments();
    assert_eq!(args.words(), &[resolved, 7, status, status + 4]);
    assert_eq!(args.sizes(), &[8, 4, 8, 8]);
}
