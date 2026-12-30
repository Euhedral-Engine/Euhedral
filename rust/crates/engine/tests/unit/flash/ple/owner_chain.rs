use super::*;

#[test]
fn owner_passes_the_exact_successor_on_two_consecutive_handoffs() {
    let mut rig = rig(2, 64);
    rig.start(request(&rig, &[0, 1, 2, 3, 4, 5], 0, &[]));
    assert_eq!(rig.device.lock().unwrap().successors, [Some((2, vec![2, 3]))]);
    rig.retire(&[0, 1]);
    assert_eq!(
        rig.device.lock().unwrap().successors,
        [Some((2, vec![2, 3])), Some((4, vec![4, 5]))]
    );
    rig.retire(&[2, 3]);
    assert_eq!(
        rig.device.lock().unwrap().successors,
        [Some((2, vec![2, 3])), Some((4, vec![4, 5])), None]
    );
    rig.retire(&[4, 5]);
    let device = rig.device.lock().unwrap();
    assert_eq!(device.committed, [vec![0, 1], vec![2, 3], vec![4, 5]]);
    assert_eq!(device.finished, 1);
}

#[test]
fn canceled_current_finishes_without_handing_on_a_successor() {
    let mut rig = rig(2, 64);
    let cancel = CancelHandle::default();
    assert!(
        rig.owner
            .begin(request(&rig, &[0, 1, 2, 3], 0, &[]), cancel.clone())
            .is_ok()
    );
    cancel.cancel();
    rig.retire(&[0, 1]);
    let device = rig.device.lock().unwrap();
    assert_eq!(device.successors, [Some((2, vec![2, 3]))]);
    assert!(device.committed.is_empty());
    assert_eq!(device.discarded, 1);
    assert_eq!(device.finished, 1);
}

#[test]
fn a_cancel_during_successor_refusal_reports_cancellation_and_discards_once() {
    let mut rig = rig(2, 64);
    rig.start(request(&rig, &[0, 1, 2, 3], 0, &[]));
    {
        let mut device = rig.device.lock().unwrap();
        device.refuse_begin = Some("prepared start refused".to_owned());
        device.cancel_on_refusal = true;
    }
    rig.retire(&[0, 1]);
    let device = rig.device.lock().unwrap();
    assert_eq!(device.begun.len(), 1);
    assert_eq!(device.discarded, 1);
    assert_eq!(device.finished, 1);
    drop(device);
    assert_eq!(rig.told().last().unwrap(), "finished Cancelled 0");
}
