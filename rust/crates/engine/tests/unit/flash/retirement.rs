use super::*;

#[test]
fn abandonment_keeps_the_sequence_owned_until_the_active_quantum_retires() {
    let mut rig = rig(8, 64);
    rig.start(request(&rig, &[1], 1, &[]));

    assert!(rig.owner.abandon("the turn panicked").is_empty());
    assert_eq!(rig.device.lock().unwrap().discarded, 0);
    assert_eq!(rig.refusal(request(&rig, &[2], 1, &[])), Some(AdmissionError::Busy));

    rig.retire(&[31]);
    assert_eq!(rig.told(), ["finished Failed(\"the turn panicked\") 0"]);
    assert_eq!(rig.device.lock().unwrap().discarded, 1);
    assert!(rig.device.lock().unwrap().committed.is_empty());

    rig.select(7);
    rig.start(request(&rig, &[2], 1, &[]));
    rig.retire(&[32]);
    assert_eq!(rig.device.lock().unwrap().committed, [vec![32]]);
    assert_eq!(rig.told().last().unwrap(), "finished Length 1");
}

#[test]
fn shutdown_discards_a_successful_in_flight_quantum_without_emitting_its_token() {
    let mut rig = rig(8, 64);
    rig.select(7);
    rig.start(request(&rig, &[1], 1, &[7]));
    rig.owner.shut(Handoff::new());

    assert!(rig.told().is_empty());
    rig.retire(&[31]);

    assert_eq!(rig.told(), ["finished Cancelled 0"]);
    let device = rig.device.lock().unwrap();
    assert!(device.committed.is_empty());
    assert_eq!(device.discarded, 1);
}

#[test]
fn a_duplicate_retirement_cannot_commit_rows_of_the_next_quantum() {
    let mut rig = rig(2, 64);
    rig.select(7);
    rig.start(request(&rig, &[1, 2, 3], 1, &[]));
    let first = rig.submitted()[0];

    rig.retire(&[11]);
    let second = rig.submitted()[1];
    assert_ne!(first, second);
    rig.retire_with_id(first, Ok(Box::new([99])));

    assert_eq!(rig.device.lock().unwrap().committed, [vec![11]]);
    assert_eq!(rig.told(), ["quantum Prefill 2 at 0"]);
    rig.retire_with_id(second, Ok(Box::new([12])));
    assert_eq!(rig.device.lock().unwrap().committed, [vec![11], vec![12]]);
    assert_eq!(rig.told().last().unwrap(), "finished Length 1");
}

#[test]
fn late_retirement_from_an_abandoned_request_cannot_release_the_new_request() {
    let mut rig = rig(8, 64);
    rig.start(request(&rig, &[1], 1, &[]));
    let prior = rig.submitted()[0];
    assert!(rig.owner.abandon("the turn panicked").is_empty());

    rig.retire_with_id(prior, Err("the quantum was cancelled".into()));
    let told = rig.told();
    assert_eq!(told, ["finished Failed(\"the turn panicked\") 0"]);
    rig.select(7);
    rig.start(request(&rig, &[2], 1, &[]));
    let current = rig.submitted()[1];
    rig.retire_with_id(prior, Err("the old quantum was cancelled".into()));
    assert_eq!(rig.told(), told);

    rig.retire_with_id(current, Ok(Box::new([23])));
    assert_eq!(rig.device.lock().unwrap().committed, [vec![23]]);
    assert_eq!(rig.told().last().unwrap(), "finished Length 1");
}

#[test]
fn queued_shutdown_wins_over_a_successful_retirement_in_the_same_turn() {
    use crate::generation::Mailbox;

    let mut rig = rig(8, 64);
    rig.select(7);
    rig.start(request(&rig, &[1], 1, &[7]));
    rig.owner.run.as_mut().unwrap().flight.as_mut().unwrap().id = None;
    let inbox = rig.producer.clone();
    let mailbox = Arc::new(Mailbox::new(rig.owner, rig.producer, Box::new(|_| true)));
    let idle = mailbox.stopping().unwrap();
    assert!(
        inbox
            .offer(Message::Retired(Retired {
                at: Instant::now(),
                result: Ok(Box::new([31])),
            }))
            .is_ok()
    );
    assert!(rig.log.lock().unwrap().is_empty());

    mailbox.drive();

    assert_eq!(*rig.log.lock().unwrap(), ["finished Cancelled 0"]);
    assert!(idle.take().is_some());
    assert!(rig.device.lock().unwrap().committed.is_empty());
}

#[test]
fn a_panic_before_acceptance_releases_the_sequence() {
    let mut rig = rig(8, 64);
    rig.device.lock().unwrap().panic_submission = Some(false);
    rig.start(request(&rig, &[1], 1, &[]));
    assert_eq!(rig.told(), ["finished Failed(\"Flash quantum submission panicked\") 0"]);
    assert!(rig.owner.idle());
    rig.device.lock().unwrap().panic_submission = None;
    rig.start(request(&rig, &[2], 0, &[]));
    rig.retire(&[2]);
    assert_eq!(rig.device.lock().unwrap().committed, [vec![2]]);
}

#[test]
fn a_panic_after_acceptance_retains_the_sequence_until_its_quantum_retires() {
    let mut rig = rig(8, 64);
    rig.device.lock().unwrap().panic_submission = Some(true);
    rig.start(request(&rig, &[1], 1, &[]));
    assert!(rig.told().is_empty());
    assert_eq!(rig.refusal(request(&rig, &[2], 1, &[])), Some(AdmissionError::Busy));
    assert_eq!(rig.device.lock().unwrap().discarded, 0);
    rig.retire(&[31]);
    assert_eq!(rig.told(), ["finished Failed(\"Flash quantum submission panicked\") 0"]);
    assert_eq!(rig.device.lock().unwrap().discarded, 1);
}

#[test]
fn an_inline_retirement_observes_the_accepted_flight_before_the_next_request_starts() {
    use crate::generation::Mailbox;

    let rig = rig(8, 64);
    rig.select(7);
    let first = request(&rig, &[1], 1, &[]);
    let second = request(&rig, &[2], 1, &[]);
    let address = Address::new();
    let device = Arc::clone(&rig.device);
    let mailbox = Arc::new(Mailbox::new(
        rig.owner,
        rig.producer,
        Box::new(|work| {
            work();
            true
        }),
    ));
    address.set(&mailbox);
    device.lock().unwrap().inline_retirement = Some((Arc::clone(&address), rig.retirements.clone()));

    assert!(matches!(
        mailbox.try_with(|owner| owner.begin(first, CancelHandle::default())),
        Ok(Some(Ok(())))
    ));
    assert_eq!(device.lock().unwrap().committed, [vec![12]]);
    assert!(rig.log.lock().unwrap().iter().any(|event| event == "finished Length 1"));

    device.lock().unwrap().inline_retirement = Some((address, rig.retirements));
    assert!(matches!(
        mailbox.try_with(|owner| owner.begin(second, CancelHandle::default())),
        Ok(Some(Ok(())))
    ));
    assert_eq!(device.lock().unwrap().committed, [vec![12], vec![12]]);
}
