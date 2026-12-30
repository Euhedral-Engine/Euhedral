use super::*;
use crate::flash::{
    device::post_retirement,
    ple::{NgramIds, PleIdsStage, PleRows},
};
use crate::generation::{Address, Mailbox};
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn inline_owner_hand_on_follows_ple_row_release_for_retirement_and_cancel() {
    for canceled in [false, true] {
        let mut rig = rig(2, 64);
        let cancel = CancelHandle::default();
        assert!(
            rig.owner
                .begin(request(&rig, &[1, 2, 3, 4], 0, &[]), cancel.clone())
                .is_ok()
        );
        if canceled {
            cancel.cancel();
        }
        let ids = NgramIds::new(3, 1, &[3, 5, 7], &[100, 100], &[0, 100], -1).unwrap();
        let rows = Arc::new(PleRows::new(ids.fresh_context()));
        PleIdsStage::new(Arc::new(ids)).hash(&rows, &[1, 2], 2).unwrap();
        let prior = Arc::downgrade(&rows);
        let seen = Arc::new(AtomicUsize::new(0));
        let inline = Arc::clone(&seen);
        let id = rig.submitted()[0];
        let mailbox = Arc::new(Mailbox::new(
            rig.owner,
            rig.producer,
            Box::new(move |work| {
                assert!(
                    prior.upgrade().is_none(),
                    "inline owner woke while the row lease remained"
                );
                inline.fetch_add(1, Ordering::Relaxed);
                work();
                true
            }),
        ));
        let address = Address::new();
        address.set(&mailbox);
        post_retirement(&address, &rig.retirements, rows, |rows| {
            TaggedRetirement::Quantum(
                id,
                Retired {
                    result: Ok(rows.next_context().unwrap().into()),
                    at: Instant::now(),
                },
            )
        });
        assert!(seen.load(Ordering::Relaxed) > 0);
        let device = rig.device.lock().unwrap();
        assert_eq!(device.begun.len(), if canceled { 1 } else { 2 });
        assert_eq!(device.discarded, usize::from(canceled));
        if !canceled {
            assert_eq!(device.committed, [vec![1, 2]]);
        }
    }
}
