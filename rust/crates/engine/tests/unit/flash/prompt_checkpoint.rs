use super::*;
use crate::generation::Mailbox;

fn begin_scoped(rig: &mut Rig, server: &Arc<()>, cancel: CancelHandle) {
    let request = request(rig, &[1, 2, 3], 0, &[]);
    rig.owner
        .begin_scoped(request, cancel, Some(Arc::clone(server)))
        .unwrap();
}

fn pending(rig: &Rig) -> u64 {
    rig.device.lock().unwrap().copy.as_ref().unwrap().0
}

fn copy_event(id: u64, confirmed: bool) -> TaggedRetirement {
    TaggedRetirement::Checkpoint(CheckpointRetired {
        id,
        confirmed,
        result: Ok(()),
    })
}

fn retire_copy(rig: &mut Rig, event: TaggedRetirement) {
    rig.retirements.offer(event).unwrap();
    rig.owner.capture_turn_inputs();
    rig.owner.turn();
}

fn count_cached(rig: &mut Rig) -> usize {
    let finished = rig.owner.take_finished();
    let [Finished::Outcome(_, outcome)] = finished.as_slice() else {
        panic!("expected one request outcome")
    };
    outcome.cached_prompt_tokens
}

#[test]
fn only_the_same_server_restores_a_confirmed_checkpoint_through_the_tagged_inbox() {
    let mut rig = rig(2, 64);
    rig.device.lock().unwrap().checkpoint = Some(Key::new(vec![0; 2].into()));
    let server = Arc::new(());
    let other_server = Arc::new(());
    begin_scoped(&mut rig, &server, CancelHandle::default());
    rig.retire(&[11]);
    let captured = pending(&rig);
    retire_copy(&mut rig, copy_event(captured, true));
    assert_eq!(rig.begun().last().unwrap().tokens, [3]);
    rig.retire(&[12]);
    assert_eq!(count_cached(&mut rig), 0);

    begin_scoped(&mut rig, &server, CancelHandle::default());
    let restoring = pending(&rig);
    let submitted = rig.submitted();
    retire_copy(&mut rig, copy_event(captured, true));
    assert_eq!(rig.submitted(), submitted);
    assert_eq!(pending(&rig), restoring);
    assert!(rig.owner.take_finished().is_empty());

    retire_copy(&mut rig, copy_event(restoring, true));
    let suffix = rig.begun().pop().unwrap();
    assert_eq!(suffix.tokens, [3]);
    assert!(!suffix.fresh);
    rig.retire(&[12]);
    assert_eq!(count_cached(&mut rig), 2);

    begin_scoped(&mut rig, &other_server, CancelHandle::default());
    assert_eq!(rig.begun().last().unwrap().tokens, [1, 2]);
    assert!(rig.begun().last().unwrap().fresh);
}

#[test]
fn stop_while_restoring_keeps_the_owner_until_confirmation_and_never_counts_cached_rows() {
    let mut rig = rig(2, 64);
    let scope = Arc::new(());
    let mut key = Key::new(vec![1, 2].into());
    key.publish(&scope);
    rig.device.lock().unwrap().checkpoint = Some(key);
    begin_scoped(&mut rig, &scope, CancelHandle::default());
    let id = pending(&rig);
    let offered = rig.retirements.clone();
    let mailbox = Arc::new(Mailbox::new(rig.owner, rig.producer, Box::new(|_| true)));

    let idle = mailbox.stopping().unwrap();
    mailbox.drive();
    assert!(idle.take().is_none());
    assert!(rig.log.lock().unwrap().is_empty());
    assert!(rig.device.lock().unwrap().begun.is_empty());

    offered.offer(copy_event(id, true)).unwrap();
    mailbox.drive();
    assert!(idle.take().is_some());
    assert_eq!(*rig.log.lock().unwrap(), ["finished Cancelled 0"]);
    assert!(rig.device.lock().unwrap().begun.is_empty());
}

#[test]
fn cancellation_before_capture_confirmation_leaves_the_next_request_cold() {
    let mut rig = rig(2, 64);
    rig.device.lock().unwrap().checkpoint = Some(Key::new(vec![0; 2].into()));
    let scope = Arc::new(());
    let cancel = CancelHandle::default();
    begin_scoped(&mut rig, &scope, cancel.clone());
    rig.retire(&[11]);
    let id = pending(&rig);
    cancel.cancel();
    retire_copy(&mut rig, copy_event(id, true));
    assert_eq!(count_cached(&mut rig), 0);
    begin_scoped(&mut rig, &scope, CancelHandle::default());
    assert_eq!(rig.begun().last().unwrap().tokens, [1, 2]);
}

#[test]
fn unconfirmed_restore_finishes_without_publishing_a_cache_hit() {
    let mut rig = rig(2, 64);
    let scope = Arc::new(());
    let mut key = Key::new(vec![1, 2].into());
    key.publish(&scope);
    rig.device.lock().unwrap().checkpoint = Some(key);
    begin_scoped(&mut rig, &scope, CancelHandle::default());
    let id = pending(&rig);
    retire_copy(&mut rig, copy_event(id, false));
    assert_eq!(count_cached(&mut rig), 0);
    assert!(rig.begun().is_empty());
}

#[test]
fn canceling_a_restore_never_advertises_a_hit_and_the_next_request_can_restore() {
    let mut rig = rig(2, 64);
    let scope = Arc::new(());
    let mut key = Key::new(vec![1, 2].into());
    key.publish(&scope);
    rig.device.lock().unwrap().checkpoint = Some(key);
    let cancel = CancelHandle::default();
    begin_scoped(&mut rig, &scope, cancel.clone());
    let cancelled = pending(&rig);
    cancel.cancel();
    retire_copy(&mut rig, copy_event(cancelled, true));
    assert_eq!(count_cached(&mut rig), 0);
    assert!(rig.begun().is_empty());

    begin_scoped(&mut rig, &scope, CancelHandle::default());
    let current = pending(&rig);
    retire_copy(&mut rig, copy_event(cancelled, true));
    assert_eq!(pending(&rig), current);
    assert!(rig.begun().is_empty());
    retire_copy(&mut rig, copy_event(current, true));
    assert_eq!(rig.begun().last().unwrap().tokens, [3]);
    rig.retire(&[12]);
    assert_eq!(count_cached(&mut rig), 2);
}

#[test]
fn a_confirmed_failed_restore_restarts_at_the_first_prompt_token() {
    let mut rig = rig(2, 64);
    let scope = Arc::new(());
    let mut key = Key::new(vec![1, 2].into());
    key.publish(&scope);
    rig.device.lock().unwrap().checkpoint = Some(key);
    begin_scoped(&mut rig, &scope, CancelHandle::default());
    let id = pending(&rig);
    retire_copy(
        &mut rig,
        TaggedRetirement::Checkpoint(CheckpointRetired {
            id,
            confirmed: true,
            result: Err("copy refused".into()),
        }),
    );
    assert_eq!(rig.begun().last().unwrap().tokens, [1, 2]);
    assert!(rig.begun().last().unwrap().fresh);
    rig.retire(&[11]);
    assert_eq!(rig.begun().last().unwrap().tokens, [3]);
    rig.retire(&[12]);
    assert_eq!(count_cached(&mut rig), 0);
}

#[test]
fn a_prompt_with_an_earlier_first_chunk_prefills_from_zero() {
    let rows = 7936;
    let mut rig = rig(rows, 8192);
    let scope = Arc::new(());
    {
        let mut device = rig.device.lock().unwrap();
        device.checkpoint_rows = Some(rows as usize);
        device.checkpoint = Some(Key::new(vec![0; rows as usize].into()));
    }
    let seed = request(&rig, &vec![1; 7953], 0, &[]);
    rig.owner
        .begin_scoped(seed, CancelHandle::default(), Some(Arc::clone(&scope)))
        .unwrap();
    assert_eq!(rig.begun().last().unwrap().tokens.len(), rows as usize);
    rig.retire(&[11]);
    let captured = pending(&rig);
    retire_copy(&mut rig, copy_event(captured, true));
    rig.retire(&[12]);
    assert_eq!(count_cached(&mut rig), 0);

    let shorter = request(&rig, &vec![1; 7937], 0, &[]);
    rig.owner
        .begin_scoped(shorter, CancelHandle::default(), Some(scope))
        .unwrap();
    assert!(rig.device.lock().unwrap().copy.is_none());
    let first = rig.begun().pop().unwrap();
    assert_eq!(first.tokens.len(), 7680);
    assert!(first.fresh);
}

#[test]
fn a_matching_checkpoint_skips_only_an_unscored_first_chunk() {
    for rows in [2048, 4096, 7936] {
        for suffix in [0, 17] {
            let mut rig = rig(rows, 8192);
            let scope = Arc::new(());
            let mut key = Key::new(vec![1; rows as usize].into());
            key.publish(&scope);
            {
                let mut device = rig.device.lock().unwrap();
                device.checkpoint_rows = Some(rows as usize);
                device.checkpoint = Some(key);
            }
            let prompt = request(&rig, &vec![1; rows as usize + suffix], 1, &[]);
            rig.owner
                .begin_scoped(prompt, CancelHandle::default(), Some(scope))
                .unwrap();
            if suffix > 0 {
                let id = pending(&rig);
                assert!(rig.begun().is_empty());
                retire_copy(&mut rig, copy_event(id, true));
            }
            let scored = rig.begun().pop().unwrap();
            assert_ne!(scored.score, Score::None);
            assert_eq!(scored.fresh, suffix == 0);
            assert_eq!(scored.tokens.len(), if suffix == 0 { rows as usize } else { suffix });
        }
    }
}
