use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use super::*;
use crate::flash::ple::{PleRows, finish_part};

fn finish(publication: &Arc<Publication>, part: usize, success: bool) {
    let rows = Arc::new(PleRows::new(Box::new([])));
    rows.hashed
        .set(crate::flash::ple::Hashed {
            ids: vec![],
            next_context: Box::new([1, 2]),
        })
        .unwrap();
    rows.publication.set(Arc::clone(publication)).unwrap();
    let state = Arc::downgrade(&rows);
    let result = if success {
        Ok(())
    } else {
        Err(crate::stages::fatal("refused"))
    };
    finish_part(
        rows,
        part,
        result,
        Box::new(move |_| {
            assert!(state.upgrade().is_none());
        }),
    );
}

#[test]
fn publication_wakes_once_when_armed_before_or_after_the_last_part() {
    for early in [false, true] {
        let publication = Arc::new(Publication::default());
        let seen = Arc::new(AtomicUsize::new(0));
        let held = Arc::clone(&seen);
        let inside = Arc::clone(&publication);
        let arm = || {
            publication.arm(
                AcceptedStart::after(Ok::<_, ()>(())).unwrap(),
                CancelHandle::default(),
                Box::new(move |context| {
                    assert_eq!(context, [1, 2]);
                    inside.part_published(0, Some(context));
                    held.fetch_add(1, Ordering::Relaxed);
                }),
            )
        };
        for part in 0..PARTS - 1 {
            finish(&publication, part, true);
        }
        finish(&publication, 0, true);
        assert_eq!(seen.load(Ordering::Relaxed), 0);
        if early {
            arm();
            assert_eq!(seen.load(Ordering::Relaxed), 0);
            finish(&publication, PARTS - 1, true);
        } else {
            finish(&publication, PARTS - 1, true);
            assert_eq!(seen.load(Ordering::Relaxed), 0);
            arm();
        }
        finish(&publication, PARTS - 1, true);
        assert_eq!(seen.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn refused_and_canceled_parts_leave_no_trigger() {
    for canceled in [false, true] {
        let publication = Arc::new(Publication::default());
        let cancel = CancelHandle::default();
        publication.arm(
            AcceptedStart::after(Ok::<_, ()>(())).unwrap(),
            cancel.clone(),
            Box::new(|_| {
                panic!("must not notify without live accepted publication");
            }),
        );
        for part in 0..PARTS - 1 {
            finish(&publication, part, true);
        }
        if canceled {
            cancel.cancel();
        }
        finish(&publication, PARTS - 1, canceled);
    }
}
