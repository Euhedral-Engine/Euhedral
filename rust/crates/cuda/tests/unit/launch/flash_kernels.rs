use super::*;

#[test]
fn every_kernel_is_the_catalogs_entry_at_its_index() {
    for kernel in Qwen4Kernel::ALL {
        let entry = &qwen4_table()[kernel.index() as usize];
        assert_eq!(entry.name, kernel.symbol(), "table index {}", kernel.index());
    }
}
