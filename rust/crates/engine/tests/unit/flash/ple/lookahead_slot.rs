use super::LookaheadSlot;
use crate::flash::ple::prepared::tests::offer_with_cancel;

#[test]
fn a_published_offer_is_taken_once_without_cancelling_its_reads() {
    let slot = LookaheadSlot::new(7936);
    slot.publish(offer_with_cancel(slot.cancel.clone()));
    assert!(slot.consume(7936).is_some());
    assert!(!slot.cancel.is_cancelled());
    assert!(slot.offer.is_abandoned());
}

#[test]
fn consuming_without_an_offer_cancels_a_later_publication_in_the_same_request() {
    let slot = LookaheadSlot::new(7936);
    let late_cancel = crate::generation::CancelHandle::default();
    let late = offer_with_cancel(late_cancel.clone());
    assert!(slot.consume(7936).is_none());
    assert!(slot.cancel.is_cancelled());
    slot.publish(late);
    assert!(late_cancel.is_cancelled());
    assert!(!slot.offer.is_set());
    let later = LookaheadSlot::new(15872);
    assert!(!later.offer.is_abandoned());
}

#[test]
fn closing_or_consuming_the_wrong_position_cancels_an_already_published_offer() {
    for wrong_position in [true, false] {
        let slot = LookaheadSlot::new(7936);
        let close_cancel = crate::generation::CancelHandle::default();
        slot.publish(offer_with_cancel(close_cancel.clone()));
        if wrong_position {
            assert!(slot.consume(15872).is_none());
        } else {
            slot.close();
        }
        assert!(slot.cancel.is_cancelled());
        assert!(close_cancel.is_cancelled());
        assert!(slot.offer.is_abandoned());
    }
}
