use std::rc::Rc;

use super::fake::{FakePool, Loan, acquire, claim_of, counts};
use super::*;

fn needs_of(steps: &[&[u64]]) -> StagingNeeds {
    let mut needs = StagingNeeds::new();
    for step in steps {
        needs.step(step.iter().copied()).unwrap();
    }
    needs
}

#[test]
fn a_step_needs_its_size_classes_and_a_class_counts_the_most_one_step_holds() {
    let needs = needs_of(&[&[1, 4096, 5000], &[4096, 5000, 5000, 9000], &[100]]);
    assert_eq!(
        needs.buffers().collect::<Vec<_>>(),
        vec![4096, 4096, 8192, 8192, 16384],
        "two of 4096 (the first step), two of 8192 (the second), one of 16384"
    );
    assert_eq!(needs.bytes(), 2 * 4096 + 2 * 8192 + 16384);
    assert_eq!(StagingNeeds::new().bytes(), 0);
    assert_eq!(StagingNeeds::new().buffers().count(), 0);
}

#[test]
fn lanes_together_hold_each_class_of_their_largest_objects_summed() {
    let objects = [
        needs_of(&[&[4096, 4096, 20_000]]),
        needs_of(&[&[4096], &[100_000]]),
        needs_of(&[&[1, 2, 3]]),
    ];
    // Two lanes: the two largest counts of each class, whichever objects they come from.
    assert_eq!(
        counts(&StagingNeeds::together(&objects, 2)),
        vec![(4096, 5), (32_768, 1), (131_072, 1)]
    );
    // More lanes than objects: every object at once.
    assert_eq!(
        counts(&StagingNeeds::together(&objects, 5)),
        vec![(4096, 6), (32_768, 1), (131_072, 1)]
    );
    assert_eq!(StagingNeeds::together(&objects, 0), StagingNeeds::new());
    assert_eq!(StagingNeeds::together(&[], 3), StagingNeeds::new());
}

#[test]
fn a_holding_at_another_time_raises_a_class_only_to_its_own_count() {
    let mut needs = needs_of(&[&[4096, 4096, 20_000]]);
    needs.cover(&needs_of(&[&[4096, 100_000, 100_000]]));
    assert_eq!(counts(&needs), vec![(4096, 2), (32_768, 1), (131_072, 2)]);
    let before = needs.clone();
    needs.cover(&StagingNeeds::new());
    assert_eq!(needs, before);
}

#[test]
fn a_size_no_class_holds_is_refused_and_adds_nothing() {
    let mut needs = needs_of(&[&[4096]]);
    let before = needs.clone();
    assert!(matches!(needs.step([4096, u64::MAX]), Err(MemoryError::Refused(_))));
    assert_eq!(needs, before);
}

#[test]
fn the_prewarm_acquires_exactly_the_classes_the_steps_need_and_leaves_them_in_the_pool() {
    let needs = needs_of(&[&[4096, 4096, 20_000], &[70_000]]);
    let (_planner, mut claim) = claim_of(needs.bytes());
    let pool = Rc::new(FakePool::default());
    warm(&needs, &mut claim, |class| acquire(&pool, class)).unwrap();
    let mut allocated = pool.allocated.borrow().clone();
    allocated.sort_unstable();
    assert_eq!(allocated, vec![4096, 4096, 32_768, 131_072]);
    let mut held = pool.held.borrow().clone();
    held.sort_unstable();
    assert_eq!(held, allocated, "every buffer is back in the pool");

    // The first step then takes its buffers from the pool: nothing is allocated.
    let loans: Vec<Loan> = [4096u64, 4096, 20_000]
        .into_iter()
        .map(|bytes| acquire(&pool, PinnedPool::class_bytes(bytes as usize).unwrap()).unwrap())
        .collect();
    assert_eq!(pool.allocated.borrow().len(), 4, "the step allocated nothing");
    drop(loans);
}

#[test]
fn a_prewarm_without_a_claim_that_covers_it_acquires_nothing() {
    let needs = needs_of(&[&[4096, 8192]]);
    let pool = Rc::new(FakePool::default());
    assert!(matches!(
        warm(&needs, &mut None, |class| acquire(&pool, class)),
        Err(MemoryError::Refused(_))
    ));
    let (_planner, mut small) = claim_of(needs.bytes() - 1);
    assert!(matches!(
        warm(&needs, &mut small, |class| acquire(&pool, class)),
        Err(MemoryError::Refused(_))
    ));
    assert!(pool.allocated.borrow().is_empty());
}

#[test]
fn a_failed_acquisition_ends_the_prewarm_with_its_error() {
    let needs = needs_of(&[&[4096, 8192]]);
    let (_planner, mut claim) = claim_of(needs.bytes());
    let mut calls = 0;
    let result = warm(&needs, &mut claim, |_| {
        calls += 1;
        Err::<(), _>(MemoryError::Refused("the pool is out".to_string()))
    });
    assert!(matches!(result, Err(MemoryError::Refused(text)) if text == "the pool is out"));
    assert_eq!(calls, 1);
}
