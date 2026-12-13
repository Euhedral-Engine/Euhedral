use super::*;

#[test]
fn a_head_row_costs_its_codes_and_scales() {
    // 256 E4M3 codes and 16 scale bytes.
    assert_eq!(head_row_bytes(KvFormat::Fp8), 256 + 16);
    // 128 packed code bytes and 16 scale bytes.
    assert_eq!(head_row_bytes(KvFormat::Nvfp4), 128 + 16);
    assert_eq!(head_row_bytes(KvFormat::Bf16), 512);
}

#[test]
fn a_plane_page_is_its_tokens_times_the_rows_of_every_kv_head() {
    // Four KV heads of 256 values.
    assert_eq!(plane_page_bytes(1024, KvFormat::Fp8), PAGE_TOKENS * 272 * 4);
    assert!(plane_page_bytes(1024, KvFormat::Nvfp4) < plane_page_bytes(1024, KvFormat::Fp8));
    assert!(plane_page_bytes(1024, KvFormat::Fp8) < plane_page_bytes(1024, KvFormat::Bf16));
}
