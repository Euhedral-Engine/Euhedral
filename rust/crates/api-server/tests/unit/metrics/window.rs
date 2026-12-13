use super::*;

const MINUTE: i64 = WINDOW_MS;

#[test]
fn a_maximum_is_reported_until_its_windows_pass() {
    let max = WindowMax::new(0);
    max.record(5, 0);
    assert_eq!(max.poll(0), 5);
    assert_eq!(max.poll(3 * MINUTE - 1), 5);
    assert_eq!(max.poll(3 * MINUTE), 0);
}

#[test]
fn a_smaller_value_takes_over_when_the_larger_one_expires() {
    let max = WindowMax::new(0);
    max.record(5, 0);
    max.record(2, MINUTE + MINUTE / 2);
    assert_eq!(max.poll(MINUTE + MINUTE / 2), 5);
    assert_eq!(max.poll(3 * MINUTE - 1), 5);
    assert_eq!(max.poll(3 * MINUTE), 2);
    assert_eq!(max.poll(4 * MINUTE - 1), 2);
    assert_eq!(max.poll(4 * MINUTE), 0);
}

#[test]
fn windows_rotate_with_nothing_recorded() {
    let max = WindowMax::new(1_000);
    max.record(9, 1_000);
    // Polling every minute rotates one window at a time; the value is gone after three.
    assert_eq!(max.poll(1_000 + MINUTE), 9);
    assert_eq!(max.poll(1_000 + 2 * MINUTE), 9);
    assert_eq!(max.poll(1_000 + 3 * MINUTE), 0);
    // A long silence clears everything at once and keeps the windows aligned to the start.
    max.record(4, 1_000 + 3 * MINUTE);
    assert_eq!(max.poll(1_000 + 100 * MINUTE + 5), 0);
    max.record(6, 1_000 + 100 * MINUTE + 5);
    assert_eq!(max.poll(1_000 + 103 * MINUTE - 1), 6);
    assert_eq!(max.poll(1_000 + 103 * MINUTE), 0);
}

#[test]
fn a_clock_that_goes_backwards_rotates_nothing() {
    let max = WindowMax::new(10 * MINUTE);
    max.record(7, 10 * MINUTE);
    assert_eq!(max.poll(0), 7);
    max.record(3, 5 * MINUTE);
    assert_eq!(max.poll(5 * MINUTE), 7);
    // The windows still end three minutes after they began, by the clock that began them.
    assert_eq!(max.poll(13 * MINUTE - 1), 7);
    assert_eq!(max.poll(13 * MINUTE), 0);
}
