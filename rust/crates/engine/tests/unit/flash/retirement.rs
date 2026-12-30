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
    let first = rig.begun()[0].id;

    rig.retire(&[11]);
    let second = rig.begun()[1].id;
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
    let prior = rig.begun()[0].id;
    assert!(rig.owner.abandon("the turn panicked").is_empty());

    rig.retire_with_id(prior, Err("the quantum was cancelled".into()));
    let told = rig.told();
    assert_eq!(told, ["finished Failed(\"the turn panicked\") 0"]);
    rig.select(7);
    rig.start(request(&rig, &[2], 1, &[]));
    let current = rig.begun()[1].id;
    rig.retire_with_id(prior, Err("the old quantum was cancelled".into()));
    assert_eq!(rig.told(), told);

    rig.retire_with_id(current, Ok(Box::new([23])));
    assert_eq!(rig.device.lock().unwrap().committed, [vec![23]]);
    assert_eq!(rig.told().last().unwrap(), "finished Length 1");
}
