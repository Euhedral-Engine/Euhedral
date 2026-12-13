// The admission count's lifecycle: open, closed with frames live, drained; and the one call that reports the drain.

use super::*;

#[test]
fn a_close_with_no_frame_live_drains_and_later_admissions_are_refused() {
    let admissions = Admissions::default();
    assert!(admissions.close(), "the close of an empty count drains it");
    assert!(!admissions.admit(), "a drained count admits nothing");
    assert!(!admissions.close(), "a second close does not report the drain again");
}

#[test]
fn a_closed_count_admits_while_a_frame_is_live_and_the_last_retire_drains_it_once() {
    let admissions = Admissions::default();
    assert!(admissions.admit(), "an open count admits");
    assert!(
        !admissions.close(),
        "the close of a count with a live frame does not drain it"
    );
    assert!(
        admissions.admit(),
        "a closed count admits the follow-up of a live frame"
    );
    assert!(!admissions.retire(), "a retire that leaves a frame live does not drain");
    assert!(admissions.retire(), "the last retire drains the closed count");
    assert!(!admissions.admit(), "a drained count admits nothing");
    assert!(!admissions.close(), "a close after the drain does not report it again");
}

#[test]
fn retires_before_the_close_never_drain_an_open_count() {
    let admissions = Admissions::default();
    assert!(admissions.admit(), "an open count admits");
    assert!(
        !admissions.retire(),
        "the last retire of an open count does not drain it"
    );
    assert!(admissions.admit(), "an open count with no frame live admits");
    assert!(
        !admissions.close(),
        "the close of a count with a live frame does not drain it"
    );
    assert!(admissions.retire(), "the last retire after the close drains it");
}
