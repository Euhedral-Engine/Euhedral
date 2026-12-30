use super::*;

use std::io;

use euhedral_core::{generics::AbstractExecutor, impls::DefaultExecutor};

type Read = (Slot<Vec<u8>>, Continuation<IoDoneOwned<Slot<Vec<u8>>>>);
type Pending = ClaimCell<Vec<Read>>;
type Answer = OnceLock<Result<Vec<u8>, String>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    Refused,
    Short,
    Cancelled,
    Unrun,
    Broken,
}

fn deliver((mut slot, then): Read, fault: Fault) {
    let output = slot.output;
    // SAFETY: the fake owns this slot's checked, exclusive row write.
    unsafe { slot.as_mut_ptr().write_bytes(output as u8, WIDTH) };
    let frame = then(IoDoneOwned {
        buf: Some(slot),
        filled: WIDTH,
        result: Ok(if fault == Fault::Short { WIDTH - 1 } else { WIDTH }),
    });
    if fault != Fault::Unrun {
        DefaultExecutor::new().run(frame);
    }
}

fn held(count: usize, fault: Fault) -> (Arc<Pending>, Arc<Answer>, Arc<AtomicUsize>) {
    let trigger = CancelHandle::default();
    held_with_cancel(count, fault, trigger.clone(), trigger.into())
}

fn held_with_cancel(
    count: usize,
    fault: Fault,
    trigger: CancelHandle,
    read_cancel: ReadCancel,
) -> (Arc<Pending>, Arc<Answer>, Arc<AtomicUsize>) {
    let pending = Arc::new(Pending::new(Vec::new()));
    let answer = Arc::new(Answer::new());
    let issued = Arc::new(AtomicUsize::new(0));
    let (queue, send, accepted, cancel) = (
        Arc::clone(&pending),
        Arc::clone(&answer),
        Arc::clone(&issued),
        trigger.clone(),
    );
    split(
        vec![0xff; count * WIDTH],
        (0..count).map(|i| (0, i as u64)).collect(),
        Vec::new(),
        Vec::new(),
        read_cancel,
        move |_, index, slot, then| {
            assert_eq!(index as usize, accepted.load(Ordering::Relaxed));
            if index == 38 && fault == Fault::Refused {
                return Err("read refused".into());
            }
            accepted.fetch_add(1, Ordering::Relaxed);
            if index == 38 && fault == Fault::Cancelled {
                cancel.cancel();
            }
            let mut reads = queue.try_claim().unwrap();
            reads.push((slot, then));
            assert!(reads.len() <= WINDOW);
            Ok(())
        },
        Box::new(move |result| assert!(send.set(result).is_ok())),
    )
    .unwrap();
    (pending, answer, issued)
}

fn pop(pending: &Pending) -> Option<Read> {
    pending.try_claim().unwrap().pop()
}

#[test]
fn the_sixteenth_return_refills_the_window_and_the_final_partial_group_retires() {
    let (pending, answer, issued) = held(67, Fault::None);
    assert_eq!(issued.load(Ordering::Relaxed), 32);
    for _ in 0..15 {
        deliver(pop(&pending).unwrap(), Fault::None);
        assert_eq!(issued.load(Ordering::Relaxed), 32);
    }
    deliver(pop(&pending).unwrap(), Fault::None);
    assert_eq!(issued.load(Ordering::Relaxed), 48);
    assert!(answer.get().is_none());
    while let Some(read) = pop(&pending) {
        assert!(answer.get().is_none());
        deliver(read, Fault::None);
    }
    assert_eq!(issued.load(Ordering::Relaxed), 67);
    let output = answer.get().unwrap().as_ref().unwrap();
    assert_eq!(output.len(), 67 * WIDTH);
    for (i, row) in output.as_chunks::<WIDTH>().0.iter().enumerate() {
        assert_eq!(*row, [i as u8; WIDTH]);
    }
}

#[test]
fn synchronous_returns_do_not_reenter_the_active_issuer_or_publish_before_its_last_position() {
    let answer = Arc::new(Answer::new());
    let (send, notice) = (Arc::clone(&answer), Arc::clone(&answer));
    split(
        vec![0xff; 67 * WIDTH],
        (0..67).map(|i| (0, i)).collect(),
        Vec::new(),
        Vec::new(),
        CancelHandle::default(),
        move |_, index, slot, then| {
            assert_eq!(index as usize, slot.output);
            deliver((slot, then), Fault::None);
            assert!(notice.get().is_none());
            Ok(())
        },
        Box::new(move |result| assert!(send.set(result).is_ok())),
    )
    .unwrap();
    assert_eq!(answer.get().unwrap().as_ref().unwrap()[66 * WIDTH], 66);
}

#[test]
fn a_failed_or_cancelled_issue_drains_accepted_reads_and_retires_unissued_positions() {
    for (fault, accepted) in [
        (Fault::Refused, 38),
        (Fault::Cancelled, 39),
        (Fault::Short, 32),
        (Fault::Unrun, 32),
    ] {
        let (pending, answer, issued) = held(67, fault);
        for i in 0..16 {
            deliver(pop(&pending).unwrap(), if i == 3 { fault } else { Fault::None });
            assert!(answer.get().is_none());
        }
        assert_eq!(issued.load(Ordering::Relaxed), accepted);
        while let Some(read) = pop(&pending) {
            assert!(answer.get().is_none());
            deliver(read, Fault::None);
        }
        assert_eq!(issued.load(Ordering::Relaxed), accepted);
        assert!(answer.get().unwrap().is_err());
    }
}

#[test]
fn a_broken_ring_slot_keeps_the_loan_before_and_after_error_publication() {
    let (pending, answer, issued) = held(67, Fault::Broken);
    let (slot, then) = pop(&pending).unwrap();
    let owner = Arc::downgrade(&slot.owner);
    DefaultExecutor::new().run(then(IoDoneOwned {
        buf: None,
        filled: 0,
        result: Err(io::Error::other("broken ring")),
    }));
    assert!(answer.get().is_none());
    while let Some(read) = pop(&pending) {
        deliver(read, Fault::None);
    }
    assert_eq!(issued.load(Ordering::Relaxed), 32);
    assert!(answer.get().unwrap().is_err());
    assert_eq!(owner.strong_count(), 1);
    drop(slot);
    assert_eq!(owner.strong_count(), 0);
}

#[test]
fn either_prepared_cancel_stops_refills_and_waits_for_accepted_reads() {
    for cancel_request in [true, false] {
        let request = CancelHandle::default();
        let offer = CancelHandle::default();
        let read_cancel = ReadCancel::prepared(request.clone(), offer.clone());
        let (pending, answer, issued) = held_with_cancel(67, Fault::None, offer.clone(), read_cancel);
        assert_eq!(issued.load(Ordering::Relaxed), 32);
        if cancel_request {
            request.cancel();
        } else {
            offer.cancel();
        }
        for _ in 0..31 {
            deliver(pop(&pending).unwrap(), Fault::None);
            assert!(answer.get().is_none());
        }
        deliver(pop(&pending).unwrap(), Fault::None);
        assert_eq!(issued.load(Ordering::Relaxed), 32);
        assert!(answer.get().unwrap().is_err());
    }
}
