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
