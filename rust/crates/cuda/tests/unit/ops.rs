use super::*;

#[test]
fn a_range_starts_at_its_offset_and_may_end_at_the_end() {
    let base = 0x1000 as *mut u8;
    assert_eq!(range_start(base, 64, 0, 64, "buffer").unwrap() as usize, 0x1000);
    assert_eq!(range_start(base, 64, 16, 48, "buffer").unwrap() as usize, 0x1010);
    assert_eq!(range_start(base, 64, 64, 0, "buffer").unwrap() as usize, 0x1040);
}

#[test]
fn a_range_past_the_end_or_overflowing_is_refused() {
    let base = 0x1000 as *mut u8;
    assert!(matches!(
        range_start(base, 64, 16, 49, "buffer"),
        Err(CudaError::Argument(_))
    ));
    assert!(matches!(
        range_start(base, 64, 65, 0, "buffer"),
        Err(CudaError::Argument(_))
    ));
    assert!(matches!(
        range_start(base, 64, usize::MAX, 2, "buffer"),
        Err(CudaError::Argument(_))
    ));
}
