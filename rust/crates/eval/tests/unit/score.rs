use super::{DEFAULT_BATCH, batch_for};

#[test]
fn the_default_batch_is_held_by_the_chunks_and_the_sequences() {
    assert_eq!(batch_for(None, 32, 100), Ok(DEFAULT_BATCH));
    assert_eq!(batch_for(None, 2, 100), Ok(2));
    assert_eq!(batch_for(None, 32, 3), Ok(3));
    assert_eq!(batch_for(None, 1, 1), Ok(1));
    assert_eq!(batch_for(None, 32, 0), Ok(1));
}

#[test]
fn a_requested_batch_is_clamped_to_the_chunks_and_refused_over_the_sequences() {
    assert_eq!(batch_for(Some(8), 32, 100), Ok(8));
    assert_eq!(batch_for(Some(8), 32, 5), Ok(5));
    assert!(batch_for(Some(33), 32, 100).is_err());
    assert!(batch_for(Some(0), 32, 100).is_err());
}
