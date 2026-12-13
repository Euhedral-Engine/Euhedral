use euhedral_inference_cuda::DevicePtr;

use super::*;

/// A region of 1024 bytes at the device address 4096.
fn region() -> ScratchRegion {
    ScratchRegion {
        ptr: DevicePtr::NULL.offset(4096),
        bytes: 1024,
    }
}

fn refusal(result: Result<ScratchRegion, StageError>) -> String {
    match result {
        Err(StageError::Fatal(message)) => message,
        other => panic!("expected a fatal refusal, got {other:?}"),
    }
}

#[test]
fn a_region_holding_the_needed_bytes_is_taken_whole() {
    assert_eq!(scratch_of(Some(region()), 512, "w", 512), Ok(region()));
    assert_eq!(scratch_of(Some(region()), 1024, "w", 512), Ok(region()));
}

#[test]
fn a_linear_that_needs_nothing_takes_no_scratch() {
    assert_eq!(scratch_of(None, 0, "w", 512), Ok(ScratchRegion::NONE));
}

#[test]
fn a_region_smaller_than_the_need_is_refused_with_both_sizes() {
    let message = refusal(scratch_of(Some(region()), 2048, "w", 512));
    assert!(message.contains("2048") && message.contains("1024"), "{message}");
}

#[test]
fn an_absent_region_is_refused_for_a_linear_that_needs_scratch_with_both_sizes() {
    let message = refusal(scratch_of(None, 2048, "w", 512));
    assert!(message.contains("2048") && message.contains("holds 0"), "{message}");
}
