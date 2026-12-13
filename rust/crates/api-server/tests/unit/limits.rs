use super::*;

fn capped(cap: Option<usize>) -> Limits {
    Limits {
        max_stream_tx_bytes: cap,
        ..Limits::default()
    }
}

#[test]
fn a_cap_below_one_event_is_refused_naming_the_value_and_the_minimum() {
    let error = capped(Some(MIN_STREAM_TX_BYTES - 1)).validate().expect_err("a refusal");
    assert!(error.contains(&(MIN_STREAM_TX_BYTES - 1).to_string()), "{error}");
    assert!(error.contains(&MIN_STREAM_TX_BYTES.to_string()), "{error}");
}

#[test]
fn no_cap_and_a_cap_of_one_event_or_more_are_accepted() {
    assert_eq!(capped(None).validate(), Ok(()));
    assert_eq!(capped(Some(MIN_STREAM_TX_BYTES)).validate(), Ok(()));
}

#[test]
fn the_cap_reaches_the_transport_as_it_was_given() {
    assert_eq!(capped(None).transport().max_stream_tx_bytes, None);
    assert_eq!(capped(Some(1 << 20)).transport().max_stream_tx_bytes, Some(1 << 20));
}
