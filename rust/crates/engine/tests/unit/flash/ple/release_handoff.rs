use super::*;
use std::{cell::Cell, sync::Arc};

#[test]
fn an_accepted_start_arms_only_after_the_inline_start_returns() {
    let inside = Cell::new(false);
    let armed = Cell::new(false);
    let installed = Cell::new(false);
    let started = || {
        inside.set(true);
        assert!(!armed.get());
        inside.set(false);
        Ok::<(), ()>(())
    };
    let accepted = AcceptedStart::after(started()).unwrap();
    installed.set(true);
    accepted.arm(|| {
        assert!(!inside.get());
        assert!(installed.get());
        assert!(!armed.replace(true));
    });
    assert!(armed.get());
}

#[test]
fn a_refused_start_returns_its_loan_for_later_drain_without_arming() {
    let loan = Arc::new(());
    let pending = Arc::downgrade(&loan);
    let refused = AcceptedStart::after(Err::<(), _>(loan));
    let quarantined = match refused {
        Err(loan) => loan,
        Ok(_) => panic!("refused launch armed"),
    };
    assert!(pending.upgrade().is_some());
    drop(quarantined);
    assert!(pending.upgrade().is_none());
}
