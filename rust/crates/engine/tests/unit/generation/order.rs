//! The workspace slots of the owner: each orders its own sequences and none waits for another.

use std::sync::atomic::AtomicU64;

use super::tests::Fake;
use super::*;

const A: SequenceId = SequenceId(0);
const B: SequenceId = SequenceId(1);
const C: SequenceId = SequenceId(2);

/// An owner of the sequences `slots` names the workspace slot of.
fn owner_in(slots: &[usize]) -> (WorkspaceOwner<Fake>, Arc<Fake>, Arc<[AtomicU64]>) {
    let replies: Arc<[Reply]> = slots.iter().map(|_| Box::new(|_, _: StartError| {}) as Reply).collect();
    let queue = MpscQueue::<Message>::new(INBOX_CHUNK);
    let count = slots.iter().max().map_or(1, |last| last + 1);
    let gates: Arc<[AtomicU64]> = (0..count).map(|_| AtomicU64::new(NONE)).collect();
    let ended: Arc<[AtomicU64]> = slots.iter().map(|_| AtomicU64::new(NONE)).collect();
    let owner = WorkspaceOwner::new(
        queue.consumer(),
        replies,
        Arc::clone(&gates),
        slots.to_vec().into(),
        ended,
        &PassCaps::new(64, 8).unwrap(),
        Arc::default(),
    );
    // The queue's producing end is not needed: the tests tell the owner through `retire`.
    mem::forget(queue);
    (owner, Arc::new(Fake::default()), gates)
}

fn admit(owner: &mut WorkspaceOwner<Fake>, fake: &Arc<Fake>, sequence: SequenceId, job: u64, more: bool) {
    owner
        .admit(sequence, Arc::clone(fake), job, Arc::default(), true, more)
        .expect("the admission is taken");
}

fn retire(owner: &mut WorkspaceOwner<Fake>, serial: u64) {
    owner.retire(serial);
    owner.flush();
}

#[test]
fn a_slot_gated_on_its_last_quantum_holds_back_only_its_own_sequences() {
    let (mut owner, fake, gates) = owner_in(&[0, 1, 0]);
    // A ends its chain on slot 0: the slot is gated on quantum 1, and nothing of slot 0 starts before it retired.
    admit(&mut owner, &fake, A, 1, false);
    assert_eq!(gates[0].load(Ordering::Acquire), 1);
    admit(&mut owner, &fake, C, 2, true);
    assert_eq!(
        fake.starts().len(),
        1,
        "a sequence of the gated slot started before the gate opened"
    );
    // B is on slot 1, which nothing gates: it starts at once, behind nothing.
    admit(&mut owner, &fake, B, 3, true);
    assert_eq!(
        fake.starts()[1],
        (3, vec![]),
        "a sequence of another slot waited for the gated one"
    );
    assert_eq!(gates[1].load(Ordering::Acquire), NONE);
    // The retirement of quantum 1 opens slot 0 only: C starts, with no edge to it.
    retire(&mut owner, 1);
    assert_eq!(fake.starts()[2], (2, vec![]));
}

#[test]
fn the_sequences_of_one_slot_start_behind_the_last_quantum_of_the_slot_and_those_of_two_slots_do_not() {
    let (mut owner, fake, _gates) = owner_in(&[0, 0, 1]);
    admit(&mut owner, &fake, A, 1, true);
    admit(&mut owner, &fake, B, 2, true);
    admit(&mut owner, &fake, C, 3, true);
    let starts = fake.starts();
    assert_eq!(
        starts[1],
        (2, vec![1]),
        "a sequence of the slot did not start behind its last quantum"
    );
    assert_eq!(
        starts[2],
        (3, vec![]),
        "a sequence of another slot started behind the first slot's quantum"
    );
}

#[test]
fn a_pass_forms_among_the_sequences_of_one_slot_while_another_slot_is_gated() {
    let (mut owner, fake, gates) = owner_in(&[0, 1]);
    admit(&mut owner, &fake, A, 1, false);
    assert_eq!(gates[0].load(Ordering::Acquire), 1);
    owner
        .offer(B, Arc::clone(&fake), 2, Arc::default())
        .expect("the offer is taken");
    assert_eq!(
        fake.starts().iter().map(|start| start.0).collect::<Vec<_>>(),
        vec![1, 2],
        "the pass of the other slot waited for the gated slot"
    );
}

#[test]
fn an_order_refuses_slots_that_do_not_match_its_sequences() {
    let refused = Order::<Fake>::new(
        vec![Box::new(|_, _| {})],
        vec![0, 0],
        1,
        2,
        PassCaps::new(64, 8).unwrap(),
        Box::new(|_| false),
    );
    assert!(refused.is_err());
}

/// The refusal of an order of `slots` over `workspaces` workspaces.
fn slots_refusal(slots: Vec<usize>, workspaces: usize) -> String {
    let replies: Vec<Reply> = slots.iter().map(|_| Box::new(|_, _: StartError| {}) as Reply).collect();
    Order::<Fake>::new(
        replies,
        slots,
        workspaces,
        2,
        PassCaps::new(64, 8).unwrap(),
        Box::new(|_| false),
    )
    .expect_err("the slots are refused")
}

#[test]
fn an_order_refuses_a_slot_at_or_above_the_workspaces_naming_the_slot_and_the_limit() {
    let refused = slots_refusal(vec![0, 2], 2);
    assert!(
        refused.contains("slot 2") && refused.contains("2 workspaces"),
        "the refusal does not name the slot and the limit: {refused}"
    );
}

#[test]
fn an_order_refuses_the_largest_slot_instead_of_overflowing_or_sizing_a_table_by_it() {
    let refused = slots_refusal(vec![usize::MAX], 1);
    assert!(
        refused.contains(&usize::MAX.to_string()),
        "the refusal does not name the slot: {refused}"
    );
}

#[test]
fn the_retirement_an_order_is_told_opens_the_slot_of_the_sequence() {
    let order = Order::<Fake>::new(
        vec![Box::new(|_, _| {}), Box::new(|_, _| {}), Box::new(|_, _| {})],
        vec![0, 1, 0],
        2,
        2,
        PassCaps::new(64, 8).unwrap(),
        Box::new(|_| false),
    )
    .expect("the slots match");
    let fake = Arc::new(Fake::default());
    order.admit(A, &fake, 1u64, Arc::default(), true, false).unwrap();
    order.admit(C, &fake, 2u64, Arc::default(), true, true).unwrap();
    order.admit(B, &fake, 3u64, Arc::default(), true, true).unwrap();
    assert_eq!(
        fake.starts().len(),
        2,
        "the gated slot's second quantum started, or the other slot's did not"
    );
    // The other slot's sequence tells a retirement of the number the gate names: not its gate, so nothing opens.
    order.retired(B, 1);
    assert_eq!(fake.starts().len(), 2);
    order.retired(A, 1);
    assert_eq!(fake.starts().len(), 3);
}
