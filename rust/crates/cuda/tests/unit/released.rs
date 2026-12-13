use std::sync::Arc;
use std::thread;

use super::*;

#[test]
fn items_from_several_producers_are_each_taken_once() {
    const PRODUCERS: usize = 4;
    const EACH: usize = 500;
    let released = Arc::new(Released::<usize>::new());
    let workers: Vec<_> = (0..PRODUCERS)
        .map(|producer| {
            let released = Arc::clone(&released);
            thread::spawn(move || {
                for index in 0..EACH {
                    released.give(producer * EACH + index);
                }
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(released.waiting(), (PRODUCERS * EACH) as u64);
    let mut seen = vec![0u8; PRODUCERS * EACH];
    let taken = released.drain(|item| seen[item] += 1);
    assert_eq!(taken, (PRODUCERS * EACH) as u64);
    assert!(seen.iter().all(|&count| count == 1));
    assert!(released.is_empty());
    assert_eq!(released.drain(|_| panic!("nothing is left")), 0);
}

#[test]
fn items_given_between_two_drains_are_taken_by_the_second() {
    let released = Released::<u32>::new();
    released.give(1);
    released.give(2);
    let mut first = Vec::new();
    released.drain(|item| first.push(item));
    released.give(3);
    let mut second = Vec::new();
    released.drain(|item| second.push(item));
    assert_eq!((first, second), (vec![1, 2], vec![3]));
}

#[test]
fn dropping_the_queue_drops_what_waits() {
    let witness = Arc::new(());
    let released = Released::<Arc<()>>::new();
    released.give(Arc::clone(&witness));
    drop(released);
    assert_eq!(Arc::strong_count(&witness), 1);
}
