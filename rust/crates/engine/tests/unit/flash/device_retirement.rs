use std::cell::Cell;
use std::rc::Rc;

use euhedral_graph::QueueId;

use super::*;

struct Loan {
    bytes: Rc<Cell<[u8; 2]>>,
    available: Rc<Cell<bool>>,
}

impl Drop for Loan {
    fn drop(&mut self) {
        self.available.set(true);
        self.bytes.set([99, 99]);
    }
}

#[test]
fn an_admission_refusal_keeps_both_upload_sources_through_the_preparation_fence() {
    for record_failed in [true, false] {
        let marker = Marker::new(QueueId::next(), LaneId(0), 2);
        let table = Rc::new(Cell::new([1, 2]));
        let token = Rc::new(Cell::new([3, 4]));
        let available = Rc::new(Cell::new(false));
        let take = |bytes: &Rc<_>| Loan {
            bytes: Rc::clone(bytes),
            available: Rc::clone(&available),
        };
        let loans = [take(&table), take(&token)];
        let mut held = if record_failed {
            Unsettled::after_submit_error(true, || Some(marker), loans)
        } else {
            Some(Unsettled::new(Some(marker), loans))
        };
        let gate = Cell::new(false);
        let confirm = |seen| seen == marker && gate.get();
        assert!(!Unsettled::reap(&mut held, confirm));
        assert!(!available.get());

        assert_eq!([table.get(), token.get()], [[1, 2], [3, 4]]);
        gate.set(true);
        assert!(Unsettled::reap(&mut held, confirm));
        assert!(available.get());
        assert!(!Unsettled::reap(&mut held, confirm));
    }
}

#[test]
fn unreported_repair_work_stays_owned_until_its_lane_confirms_the_matching_marker() {
    let marker = Marker::new(QueueId::next(), LaneId(0), 3);
    let available = Rc::new(Cell::new(false));
    let mut held = Some(Unsettled::new(
        Some(marker),
        Loan {
            bytes: Rc::new(Cell::new([1, 2])),
            available: Rc::clone(&available),
        },
    ));
    assert!(!Unsettled::reap(&mut held, |seen| seen.value == 2));
    assert!(!available.get());
    assert!(Unsettled::reap(&mut held, |seen| seen == marker));
    assert!(available.get());
}

#[test]
fn a_failed_marker_record_without_replacement_quarantines_the_sources() {
    let available = Rc::new(Cell::new(false));
    let mut held = Unsettled::after_submit_error(
        true,
        || None,
        Loan {
            bytes: Rc::new(Cell::new([1, 2])),
            available: Rc::clone(&available),
        },
    );
    assert!(!Unsettled::reap(&mut held, |_| true));
    assert!(!available.get());
    // This fake lane is now terminal; disarm the test keeper without leaking the fake loan.
    drop(held.as_mut().unwrap().held.take());
    assert!(available.get());
}

#[test]
fn a_busy_lane_that_never_called_preparation_needs_no_replacement_fence() {
    let available = Rc::new(Cell::new(false));
    let loan = Loan {
        bytes: Rc::new(Cell::new([1, 2])),
        available: Rc::clone(&available),
    };
    assert!(Unsettled::after_submit_error(false, || panic!("work never ran"), loan).is_none());
    assert!(available.get());
}
