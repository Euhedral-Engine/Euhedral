use std::sync::atomic::AtomicUsize;
use std::thread;

use super::*;

/// Counts a producer as finished when it returns or unwinds, so a panic fails the test instead of hanging it.
struct CountOnDrop<'a>(&'a AtomicUsize);

impl Drop for CountOnDrop<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn a_first_burst_over_the_limit_counts_each_buffer_the_pool_had_no_room_for() {
    let ledger = Ledger::new(8192);
    ledger.released(4096, true);
    ledger.released(4096, true);
    assert_eq!(
        ledger.gauges(),
        PoolGauges {
            held_bytes: 8192,
            overflows: 0
        },
        "at the limit is room"
    );
    ledger.released(4096, true);
    assert_eq!(
        ledger.gauges(),
        PoolGauges {
            held_bytes: 12288,
            overflows: 1
        }
    );
}

#[test]
fn cycling_a_buffer_after_the_burst_counts_nothing() {
    let ledger = Ledger::new(4096);
    ledger.released(4096, true);
    ledger.released(4096, true);
    assert_eq!(ledger.gauges().overflows, 1);
    for _ in 0..10 {
        ledger.taken(4096);
        ledger.released(4096, false);
    }
    assert_eq!(ledger.gauges().overflows, 1, "a reused buffer is not counted again");
}

#[test]
fn a_buffer_reused_from_the_pool_and_released_above_the_limit_counts_nothing() {
    let ledger = Ledger::new(4096);
    ledger.released(8192, false);
    assert_eq!(
        ledger.gauges(),
        PoolGauges {
            held_bytes: 8192,
            overflows: 0
        }
    );
}

#[test]
fn a_class_hands_out_in_release_order() {
    let class = Class::<u32>::new();
    assert_eq!(class.take(), None);
    for value in 0..200 {
        class.give(value).unwrap();
    }
    for value in 0..200 {
        assert_eq!(class.take(), Some(value));
    }
    assert_eq!(class.take(), None);
}

#[test]
fn buffers_released_while_others_acquire_are_each_taken_once_and_none_is_lost() {
    const PRODUCERS: usize = 4;
    const CONSUMERS: usize = 4;
    const EACH: usize = 2000;
    let class = Class::<usize>::new();
    let taken_total = AtomicUsize::new(0);
    let producers_done = AtomicUsize::new(0);
    let mut seen = vec![0u8; PRODUCERS * EACH];
    thread::scope(|scope| {
        for producer in 0..PRODUCERS {
            let (class, done) = (&class, &producers_done);
            scope.spawn(move || {
                let _counted = CountOnDrop(done);
                for index in 0..EACH {
                    class.give(producer * EACH + index).unwrap();
                    if index % 7 == 0 {
                        thread::yield_now();
                    }
                }
            });
        }
        let consumers: Vec<_> = (0..CONSUMERS)
            .map(|_| {
                let (class, done, total) = (&class, &producers_done, &taken_total);
                scope.spawn(move || {
                    let mut mine = Vec::new();
                    // Stops once every producer is done and a take finds the class empty; the second take
                    // after the last `done` sees every release, which happened before it.
                    loop {
                        let finished = done.load(Ordering::SeqCst) == PRODUCERS;
                        match class.take() {
                            Some(item) => {
                                mine.push(item);
                                total.fetch_add(1, Ordering::Relaxed);
                            }
                            None if finished => break,
                            None => thread::yield_now(),
                        }
                    }
                    mine
                })
            })
            .collect();
        for consumer in consumers {
            for item in consumer.join().unwrap() {
                seen[item] += 1;
            }
        }
    });
    assert_eq!(taken_total.load(Ordering::Relaxed), PRODUCERS * EACH);
    assert!(seen.iter().all(|&count| count == 1), "a buffer was lost or taken twice");
    assert_eq!(class.take(), None);
}

#[test]
fn abandoned_startup_loans_leave_the_pool_free_to_release_reusable_buffers() {
    let pool = Arc::new(());
    let released = Arc::downgrade(&pool);
    let mut loan = PoolOwner::Loan(Arc::clone(&pool));
    loan.release_ownership();
    assert!(released.upgrade().is_some());
    drop(pool);
    assert!(released.upgrade().is_none());
    drop(loan);
}
