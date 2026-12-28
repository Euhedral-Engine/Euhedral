use super::*;
use crate::flash::{ple::PleRows, release_handoff::after_release};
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
        let rows = Arc::new(PleRows::new(vec![0, 0].into()));
        let prior = Arc::downgrade(&rows);
        let seen = Arc::new(AtomicUsize::new(0));
        let inline = Arc::clone(&seen);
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
        after_release(
            rows,
            Retired {
                result: Ok(vec![1, 2].into()),
                at: Instant::now(),
            },
            |event| {
                address.post_from_frame(Message::Retired(event));
            },
        );
        assert!(seen.load(Ordering::Relaxed) > 0);
        let device = rig.device.lock().unwrap();
        assert_eq!(device.begun.len(), if canceled { 1 } else { 2 });
        assert_eq!(device.discarded, usize::from(canceled));
    }
}
