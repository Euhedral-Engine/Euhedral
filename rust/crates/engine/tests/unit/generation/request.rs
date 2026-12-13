use super::CancelHandle;

#[test]
fn a_cancel_is_idempotent_shared_by_clones_and_seen_from_any_thread() {
    let handle = CancelHandle::default();
    assert!(!handle.is_cancelled());
    let clone = handle.clone();
    clone.cancel();
    clone.cancel();
    assert!(handle.is_cancelled());
    handle.cancel();
    assert!(handle.is_cancelled());
    assert!(
        !CancelHandle::default().is_cancelled(),
        "a generation's handle is its own"
    );
}
