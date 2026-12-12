//! The seeded generators: a seed gives the same draws, and a bounded draw stays in its bound.

use super::*;

const SEED: u64 = 20_260_925;

fn draws(bound: i32) -> Vec<i32> {
    let mut random = SplittableRandom::new(SEED);
    (0..16).map(|_| random.next_int_bounded(bound).unwrap()).collect()
}

/// How many of each value in `0..bound` come up in `count` draws.
fn histogram(bound: i32, count: usize) -> Vec<usize> {
    let mut random = SplittableRandom::new(SEED);
    let mut seen = vec![0; bound as usize];
    for _ in 0..count {
        seen[random.next_int_bounded(bound).unwrap() as usize] += 1;
    }
    seen
}

#[test]
fn the_same_seed_gives_the_same_draws_and_another_seed_other_ones() {
    assert_eq!(draws(1000), draws(1000));
    let mut other = SplittableRandom::new(SEED + 1);
    let others: Vec<i32> = (0..16).map(|_| other.next_int_bounded(1000).unwrap()).collect();
    assert_ne!(draws(1000), others);
    let mut first = SplittableRandom::new(SEED);
    let mut second = SplittableRandom::new(SEED);
    for _ in 0..64 {
        assert_eq!(first.next_int(), second.next_int());
    }
}

#[test]
fn a_bounded_draw_is_in_range_for_every_kind_of_bound() {
    for bound in [1, 2, 3, 10, 64, 1000, 1 << 30, (1 << 30) + 1, i32::MAX] {
        let mut random = SplittableRandom::new(SEED);
        for _ in 0..2000 {
            let drawn = random.next_int_bounded(bound).unwrap();
            assert!((0..bound).contains(&drawn), "bound {bound}: {drawn}");
        }
    }
}

#[test]
fn bounded_draws_reach_every_value_about_equally() {
    // 64 is a power of two and 10 is not: both reach every value, none far from its fair share.
    for (bound, count) in [(64, 64_000), (10, 20_000), (7, 14_000)] {
        let seen = histogram(bound, count);
        let share = count / bound as usize;
        for (value, times) in seen.iter().enumerate() {
            assert!(
                times * 10 > share * 8 && times * 10 < share * 12,
                "bound {bound}: {value} came up {times} times, a fair share is {share}"
            );
        }
    }
}

#[test]
fn the_draws_of_a_stream_do_not_repeat_and_use_both_signs() {
    let mut random = SplittableRandom::new(SEED);
    let drawn: Vec<i32> = (0..1000).map(|_| random.next_int()).collect();
    assert!(drawn.iter().any(|value| *value < 0) && drawn.iter().any(|value| *value > 0));
    let mut sorted = drawn.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert!(sorted.len() > 990, "{} distinct of 1000", sorted.len());
}

#[test]
fn a_bound_that_is_not_positive_draws_nothing() {
    let mut random = SplittableRandom::new(SEED);
    assert_eq!(random.next_int_bounded(0), None);
    assert_eq!(random.next_int_bounded(-3), None);
    // No draw was consumed.
    let mut untouched = SplittableRandom::new(SEED);
    assert_eq!(random.next_int(), untouched.next_int());
}
