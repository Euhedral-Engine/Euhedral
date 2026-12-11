//! The hand-off: one value from any sender to one taker, released exactly once.

#[allow(clippy::disallowed_types, reason = "the test lines two threads up so that they race")]
use std::sync::Barrier;
use std::sync::atomic::AtomicUsize;
use std::thread;

use super::*;

const BOUND: Duration = Duration::from_secs(5);

#[test]
fn a_value_sent_is_taken_once() {
    let handoff = Handoff::new();
    assert!(!handoff.is_set());
    handoff.send(7);
    assert!(handoff.is_set());
    assert_eq!(handoff.take(), Some(7));
    assert_eq!(handoff.take(), None);
    assert!(!handoff.is_set());
}

#[test]
fn a_take_before_the_send_finds_nothing() {
    let handoff = Handoff::<u32>::new();
    assert_eq!(handoff.take(), None);
    handoff.send(1);
    assert_eq!(handoff.take(), Some(1));
}

#[test]
fn a_wait_ends_when_the_value_comes_from_another_thread() {
    let handoff = Handoff::new();
    let sender = Arc::clone(&handoff);
    let sending = thread::spawn(move || sender.send(42));
    assert_eq!(handoff.wait(BOUND), Ok(42));
    sending.join().unwrap();
}

#[test]
fn a_wait_with_no_sender_fails_at_its_deadline() {
    let handoff = Handoff::<u32>::new();
    assert_eq!(handoff.wait(Duration::from_millis(50)), Err(TimedOut));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "sent twice")]
fn a_second_send_panics_in_a_debug_build() {
    let handoff = Handoff::new();
    handoff.send(1);
    handoff.send(2);
}

#[test]
fn a_value_left_in_the_hand_off_is_dropped_once() {
    struct Counted(Arc<AtomicUsize>);
    impl Drop for Counted {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    let handoff = Handoff::new();
    handoff.send(Counted(Arc::clone(&dropped)));
    drop(handoff);
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}

struct Counted(Arc<AtomicUsize>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn a_value_that_arrives_after_the_abandon_is_released_once_by_its_sender() {
    let freed = Arc::new(AtomicUsize::new(0));
    let handoff = Handoff::new();
    assert!(handoff.abandon().is_none());
    assert!(handoff.abandon().is_none(), "abandoning twice changes nothing");
    let counted = Arc::clone(&freed);
    handoff.deliver(Counted(Arc::clone(&freed)), move |value| {
        // The sender frees it: a count of frees by the release, apart from the drop.
        counted.fetch_add(100, Ordering::SeqCst);
        drop(value);
    });
    assert_eq!(freed.load(Ordering::SeqCst), 101);
    assert!(!handoff.is_set());
    assert!(handoff.take().is_none());
    drop(handoff);
    assert_eq!(freed.load(Ordering::SeqCst), 101, "nothing is freed again");
}

#[test]
fn a_value_that_arrived_before_the_abandon_comes_back_from_it() {
    let freed = Arc::new(AtomicUsize::new(0));
    let handoff = Handoff::new();
    handoff.send(Counted(Arc::clone(&freed)));
    let value = handoff.abandon();
    assert!(value.is_some());
    drop(value);
    drop(handoff);
    assert_eq!(freed.load(Ordering::SeqCst), 1);
}

#[test]
#[allow(clippy::disallowed_types, reason = "the test lines two threads up so that they race")]
fn a_race_between_the_abandon_and_the_arrival_frees_exactly_once() {
    for _ in 0..500 {
        let freed = Arc::new(AtomicUsize::new(0));
        let handoff = Handoff::new();
        let sender = Arc::clone(&handoff);
        let released = Arc::clone(&freed);
        let gate = Arc::new(Barrier::new(2));
        let arrival_gate = Arc::clone(&gate);
        let arriving = thread::spawn(move || {
            arrival_gate.wait();
            sender.deliver(Counted(Arc::clone(&released)), |value| {
                released.fetch_add(100, Ordering::SeqCst);
                drop(value);
            });
        });
        // The abandoning side frees what it gets back.
        gate.wait();
        let got = handoff.abandon();
        let gave = got.is_some();
        drop(got);
        arriving.join().unwrap();
        drop(handoff);
        let count = freed.load(Ordering::SeqCst);
        assert_eq!(count, if gave { 1 } else { 101 }, "freed {count} times");
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "only a thread outside it may wait")]
fn a_wait_inside_a_hot_scope_panics_in_a_debug_build() {
    let handoff = Handoff::<u32>::new();
    let _hot = HotScope::enter();
    let _ = handoff.wait(Duration::from_millis(1));
}
