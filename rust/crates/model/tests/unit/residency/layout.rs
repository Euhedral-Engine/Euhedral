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

#[test]
fn a_flash_cache_bound_covers_pages_and_previous_table_generations() {
    for pages in [1u64, 2, 3, 128, 129, 512] {
        let layers = 10;
        let width = 512;
        let slots = pages.next_power_of_two();
        let live_tables: u64 = (0..=slots.ilog2()).map(|power| 16u64 << power).sum();
        for format in [KvFormat::Bf16, KvFormat::Fp8, KvFormat::Nvfp4] {
            let pages_bytes = pages * 2 * plane_page_bytes(width, format);
            assert_eq!(
                flash_kv_device_bytes(layers, width, pages * PAGE_TOKENS - 1, format),
                Some(layers * (pages_bytes + live_tables))
            );
        }
    }
}
