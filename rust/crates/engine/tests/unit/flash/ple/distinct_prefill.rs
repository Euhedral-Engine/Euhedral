use super::*;

#[test]
fn only_widened_fp8_rows_share_reads_on_the_resident_gather_path() {
    let fp8 = NgramEncoding::Fp8 { scale: 0.5 };
    assert!(matches!(wide_prefill_reads(7936, fp8), GatherReads::Distinct));
    for rows in [1, 512, 868, 4096] {
        assert!(matches!(wide_prefill_reads(rows, fp8), GatherReads::Direct));
    }
    assert!(matches!(
        wide_prefill_reads(7936, NgramEncoding::Nvfp4),
        GatherReads::Direct
    ));
}
