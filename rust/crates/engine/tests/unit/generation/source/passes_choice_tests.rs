use super::*;

#[test]
fn a_sink_behind_with_nothing_in_flight_leaves() {
    assert_eq!(passes_choice(Some(true), false, 0), PassesChoice::Leave);
}

#[test]
fn a_sink_behind_with_a_step_in_flight_stays() {
    assert_eq!(passes_choice(Some(true), false, 1), PassesChoice::Offer);
}

#[test]
fn no_next_step_with_nothing_in_flight_leaves() {
    assert_eq!(passes_choice(Some(false), true, 0), PassesChoice::Leave);
}

#[test]
fn no_next_step_with_a_step_in_flight_stays() {
    assert_eq!(passes_choice(Some(false), true, 2), PassesChoice::Offer);
}

#[test]
fn a_sink_that_keeps_up_with_a_next_step_offers() {
    assert_eq!(passes_choice(Some(false), false, 0), PassesChoice::Offer);
}

#[test]
fn a_request_without_a_hidden_sink_never_leaves() {
    for ended in [false, true] {
        assert_eq!(passes_choice(None, ended, 0), PassesChoice::Offer);
    }
}
