use super::*;

#[test]
fn a_refused_or_cancelled_device_decode_preserves_the_previous_token_and_allows_a_fresh_request() {
    for cancelled in [false, true] {
        let mut rig = rig(8, 64);
        let cancel = CancelHandle::default();
        let asked = request(&rig, &[1], 3, &[]);
        assert!(rig.owner.begin(asked, cancel.clone()).is_ok());
        rig.select(7);
        rig.retire(&[1]);
        assert_eq!(rig.begun().len(), 2);
        assert!(!rig.begun()[1].prefill);

        if cancelled {
            cancel.cancel();
        }
        let error = "device expert routing refused layer 3 with status 2";
        rig.select(8);
        rig.fail(error);
        let told = rig.told();
        let tokens: Vec<_> = told.iter().filter(|entry| entry.starts_with("token ")).collect();
        assert_eq!(tokens, ["token 7"]);
        let finish = if cancelled {
            "finished Cancelled 1".to_owned()
        } else {
            format!("finished Failed({error:?}) 1")
        };
        assert!(told.contains(&finish));
        assert!(!told.iter().any(|entry| entry.starts_with("quantum Decode")));
        assert_eq!(rig.begun().len(), 2);
        assert_eq!(rig.device.lock().unwrap().committed, [vec![1]]);

        rig.start(request(&rig, &[2], 1, &[]));
        assert!(rig.begun()[2].fresh);
        rig.select(9);
        rig.retire(&[2]);
        assert!(rig.told().contains(&"finished Length 1".to_owned()));
        assert!(rig.told().contains(&"token 9".to_owned()));
    }
}

#[test]
fn a_cancelled_prefill_publishes_no_output_and_the_next_request_starts_at_zero() {
    for join_failed in [false, true] {
        let mut rig = rig(7936, 8192);
        let cancel = CancelHandle::default();
        let prompt = vec![1; 7936];
        assert!(rig.owner.begin(request(&rig, &prompt, 1, &[]), cancel.clone()).is_ok());
        assert_eq!(rig.begun()[0].tokens.len(), 7936);
        assert!(rig.begun()[0].prefill);
        rig.select(7);

        cancel.cancel();
        rig.owner.turn();
        assert!(
            rig.told().is_empty(),
            "the owner must wait for the in-flight prefill to retire"
        );
        if join_failed {
            rig.fail("the indexed combine was refused after weighting");
        } else {
            rig.retire(&[1]);
        }
        assert_eq!(rig.told(), ["finished Cancelled 0"]);
        let device = rig.device.lock().unwrap();
        assert!(device.committed.is_empty());
        assert_eq!(device.discarded, 1);
        drop(device);

        rig.start(request(&rig, &[2], 1, &[]));
        assert!(rig.begun()[1].fresh);
        rig.select(3);
        rig.retire(&[2]);
        assert_eq!(rig.device.lock().unwrap().committed, [vec![2]]);
        assert_eq!(
            rig.told(),
            [
                "finished Cancelled 0",
                "quantum Prefill 1 at 0",
                "prefill",
                "token 3",
                "finished Length 1"
            ]
        );
    }
}

#[test]
fn an_unscored_prefill_failure_stops_before_the_next_prompt_chunk() {
    let mut rig = rig(7936, 8192);
    let prompt = vec![1; 8176];
    rig.start(request(&rig, &prompt, 1, &[]));
    let first = &rig.begun()[0];
    assert_eq!(first.score, Score::None);
    assert!(first.prefill && first.tokens.len() > 16);
    let error = "device expert routing refused layer 39 with status 1";
    rig.fail(error);
    assert_eq!(rig.begun().len(), 1);
    assert_eq!(rig.told(), [format!("finished Failed({error:?}) 0")]);
    let device = rig.device.lock().unwrap();
    assert!(device.committed.is_empty());
    assert_eq!(device.discarded, 1);
    drop(device);

    rig.start(request(&rig, &[2], 1, &[]));
    assert!(rig.begun()[1].fresh);
    rig.select(3);
    rig.retire(&[2]);
    assert_eq!(rig.device.lock().unwrap().committed, [vec![2]]);
}
