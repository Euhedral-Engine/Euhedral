use super::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

const THINK_END: u32 = 9;
const EOS: u32 = 8;
const VOCABULARY: usize = 12;

/// An answer that allows the ids of its set and counts what it was told.
struct Only(Vec<u32>, Vec<u32>, Arc<AtomicU32>);

impl TokenFilter for Only {
    fn allows(&self, id: u32) -> bool {
        self.0.contains(&id)
    }
}

impl TokenConstraint for Only {
    fn prepare(&mut self) -> Result<(), ConstraintError> {
        self.2.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn accept(&mut self, id: u32) -> Result<(), ConstraintError> {
        if !self.allows(id) {
            return Err(ConstraintError::new("not allowed"));
        }
        self.1.push(id);
        Ok(())
    }
}

fn accept_all(constraint: &mut ReasoningConstraint, ids: &[u32]) {
    for &id in ids {
        assert!(constraint.allows(id), "token {id} rejected");
        constraint.accept(id).unwrap();
    }
}

#[test]
fn reasoning_is_free_then_the_answer_follows_its_constraint() {
    let answer = Only(vec![1, 2, EOS], Vec::new(), Arc::default());
    let mut constraint = ReasoningConstraint::new(THINK_END, vec![EOS], None, Some(Box::new(answer)));
    let reasoning = [3, 4, 5, 6, 7];
    accept_all(&mut constraint, &reasoning);
    assert!(!constraint.allows(EOS), "no terminator before an answer exists");
    let mut row = vec![0.0f32; VOCABULARY];
    constraint.mask_disallowed(&mut row);
    assert_eq!(row[EOS as usize], f32::NEG_INFINITY);
    assert_eq!(row[THINK_END as usize], 0.0);
    assert!(constraint.allows(THINK_END));
    constraint.accept(THINK_END).unwrap();
    assert!(!constraint.allows(3), "the answer follows its constraint");
    accept_all(&mut constraint, &[1, 2]);
    assert!(constraint.allows(EOS));
    assert_eq!(constraint.reasoning_tokens(), reasoning.len() as u32);
}

#[test]
fn the_budget_forces_the_end_of_reasoning() {
    let mut constraint = ReasoningConstraint::new(THINK_END, vec![EOS], Some(3), None);
    accept_all(&mut constraint, &[1, 2, 3]);
    assert!(!constraint.allows(4));
    assert!(!constraint.allows(EOS));
    assert!(constraint.accept(4).is_err());
    let mut row = vec![0.0f32; VOCABULARY];
    constraint.mask_disallowed(&mut row);
    for (id, logit) in row.iter().enumerate() {
        let expected = if id as u32 == THINK_END { 0.0 } else { f32::NEG_INFINITY };
        assert_eq!(*logit, expected, "id {id}");
    }
    constraint.accept(THINK_END).unwrap();
    assert!(constraint.allows(4), "the answer is free without a constraint");
    assert!(constraint.allows(EOS));
}

#[test]
fn without_an_answer_a_terminator_may_end_the_reasoning() {
    let constraint = ReasoningConstraint::new(THINK_END, vec![EOS], Some(10), None);
    assert!(constraint.allows(EOS));
    let mut row = vec![0.0f32; VOCABULARY];
    constraint.mask_disallowed(&mut row);
    assert!(row.iter().all(|logit| *logit == 0.0), "nothing is masked");
}

#[test]
fn the_answer_prepares_only_once_it_decides() {
    let prepared = Arc::new(AtomicU32::new(0));
    let answer = Only(vec![1], Vec::new(), Arc::clone(&prepared));
    let mut constraint = ReasoningConstraint::new(THINK_END, vec![EOS], None, Some(Box::new(answer)));
    constraint.prepare().unwrap();
    constraint.accept(THINK_END).unwrap();
    assert_eq!(
        prepared.load(Ordering::SeqCst),
        0,
        "still thinking: the answer is not asked"
    );
    constraint.prepare().unwrap();
    assert_eq!(prepared.load(Ordering::SeqCst), 1, "answering: the answer prepares");
    constraint.accept(1).unwrap();
    assert!(
        constraint.accept(2).is_err(),
        "the answer's refusal is the constraint's"
    );
}
