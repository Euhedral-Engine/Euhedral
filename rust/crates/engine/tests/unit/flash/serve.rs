use std::sync::atomic::AtomicU32;

use super::*;

/// A runtime stand-in that counts its drops.
struct Counted(Arc<AtomicU32>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

#[test]
fn a_runtime_nobody_else_holds_is_handed_back_with_its_owner_and_nothing_is_closed() {
    let drops = Arc::new(AtomicU32::new(0));
    let mut closed = 0;
    let runtime = Arc::new(Counted(Arc::clone(&drops)));
    let (back, owner) = sole(runtime, 7, |_| closed += 1).expect("the only handle");
    assert_eq!((owner, closed, drops.load(Ordering::Acquire)), (7, 0, 0));
    drop(back);
    assert_eq!(drops.load(Ordering::Acquire), 1);
}

#[test]
fn a_runtime_another_handle_holds_closes_the_owner_once_and_is_never_dropped() {
    let drops = Arc::new(AtomicU32::new(0));
    let mut closed = 0;
    let runtime = Arc::new(Counted(Arc::clone(&drops)));
    let other = Arc::clone(&runtime);
    assert!(sole(runtime, 7, |owner| closed += owner).is_err());
    assert_eq!(closed, 7, "the owner closes the lattice");
    // The other handle was the last holder: its drop must not free the runtime.
    drop(other);
    assert_eq!(
        drops.load(Ordering::Acquire),
        0,
        "the runtime was dropped by its last holder"
    );
}
