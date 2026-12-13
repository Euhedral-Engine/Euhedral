use super::*;

#[test]
fn a_quantum_is_in_flight_until_its_guard_is_dropped() {
    let flight = Arc::new(Flight::default());
    assert_eq!(flight.count(), 0);
    let first = flight.begin();
    let second = first.clone();
    assert_eq!(
        flight.count(),
        2,
        "a clone of the references is the same quantum, counted again"
    );
    drop(first);
    assert_eq!(flight.count(), 1);
    drop(second);
    assert_eq!(flight.count(), 0, "the owner may free the caches");
}

#[test]
fn an_owner_that_asks_while_a_quantum_flies_is_woken_once_by_the_last_drop() {
    let flight = Arc::new(Flight::default());
    let woken = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&woken);
    assert!(
        flight
            .wake
            .set(Box::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
            }))
            .is_ok()
    );
    let first = flight.begin();
    let second = flight.begin();
    assert!(!flight.settled(), "two quanta fly");
    drop(first);
    assert_eq!(woken.load(Ordering::SeqCst), 0, "one still flies");
    drop(second);
    assert_eq!(woken.load(Ordering::SeqCst), 1, "the last drop woke the owner");
    assert!(flight.settled());
    let third = flight.begin();
    drop(third);
    assert_eq!(woken.load(Ordering::SeqCst), 1, "nobody asked: nobody is woken");
}

#[test]
fn an_owner_that_asks_with_nothing_in_flight_is_not_woken_later() {
    let flight = Arc::new(Flight::default());
    let woken = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&woken);
    assert!(
        flight
            .wake
            .set(Box::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
            }))
            .is_ok()
    );
    assert!(flight.settled());
    drop(flight.begin());
    assert_eq!(woken.load(Ordering::SeqCst), 0);
}
