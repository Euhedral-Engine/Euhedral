use super::*;
use euhedral_core::{generics::AbstractExecutor, impls::DefaultExecutor};
use std::sync::Weak;
use std::{io, mem};

type Read = (Slot<Vec<u8>>, Continuation<IoDoneOwned<Slot<Vec<u8>>>>);
type Answer = Arc<OnceLock<Result<Vec<u8>, String>>>;

fn publisher(result: &Answer) -> Publish<Vec<u8>> {
    let result = Arc::clone(result);
    Box::new(move |answer| assert!(result.set(answer).is_ok()))
}

fn complete_read((mut slot, then): Read, filled: usize, result: io::Result<usize>) {
    // SAFETY: the fake is the only writer of this live, exclusively owned row.
    unsafe { slot.as_mut_ptr().write_bytes(slot.output as u8, filled) }
    DefaultExecutor::new().run(then(IoDoneOwned {
        buf: Some(slot),
        filled,
        result,
    }));
}

fn pending(cancel: CancelHandle) -> (Vec<Read>, Answer) {
    let mut held = Vec::new();
    let answer = Answer::default();
    split(
        vec![0xff; 4 * WIDTH],
        vec![(2, 128), (1, 0)],
        vec![0, 2],
        vec![0, 0, 1, 0],
        cancel,
        |_, _, slot, then| {
            held.push((slot, then));
            Ok(())
        },
        publisher(&answer),
    )
    .unwrap();
    (held, answer)
}

#[test]
fn reverse_arrivals_publish_only_after_copying_duplicates_from_first_outputs() {
    let (mut reads, answer) = pending(CancelHandle::default());
    assert_eq!(reads.len(), 2);
    assert_eq!([reads[0].0.output, reads[1].0.output], [0, 2]);
    complete_read(reads.pop().unwrap(), WIDTH, Ok(WIDTH));
    assert!(answer.get().is_none());
    complete_read(reads.pop().unwrap(), WIDTH, Ok(WIDTH));
    let loan = answer.get().unwrap().as_ref().unwrap();
    assert_eq!(loan.len(), 4 * WIDTH);
    for (row, expected) in loan.as_chunks::<WIDTH>().0.iter().zip([0, 0, 2, 0]) {
        assert_eq!(*row, [expected; WIDTH]);
    }
}

#[test]
fn synchronous_identity_reads_return_the_same_full_loan_after_the_issuer_finishes() {
    let answer = Answer::default();
    let loan = vec![0xff; MAX_RECORDS * WIDTH];
    let base = loan.as_ptr();
    let places = (0..MAX_RECORDS).map(|i| (0, (i * WIDTH) as u64)).collect();
    split(
        loan,
        places,
        vec![],
        vec![],
        CancelHandle::default(),
        |_, offset, slot, then| {
            assert_eq!(offset as usize, slot.output * WIDTH);
            assert_eq!(slot.pointer.as_ptr().cast_const(), base.wrapping_add(offset as usize));
            complete_read((slot, then), WIDTH, Ok(WIDTH));
            assert!(answer.get().is_none());
            Ok(())
        },
        publisher(&answer),
    )
    .unwrap();
    let returned = answer.get().unwrap().as_ref().unwrap();
    assert_eq!(returned.as_ptr(), base);
    for (i, row) in returned.as_chunks::<WIDTH>().0.iter().enumerate() {
        assert_eq!(*row, [i as u8; WIDTH]);
    }
}

#[test]
fn a_bad_map_or_loan_never_issues_a_pointer() {
    for (first, outputs, len) in [
        (vec![0, 0], vec![0, 0, 1], 3 * WIDTH),
        (vec![0, 3], vec![0, 0, 1], 3 * WIDTH),
        (vec![0, 2], vec![0, 1, 1], 3 * WIDTH),
        (vec![0, 1], vec![0, 1, 2], 3 * WIDTH),
        (vec![], vec![], 2 * WIDTH - 1),
    ] {
        assert!(
            split(
                vec![0u8; len],
                vec![(0, 0), (0, 128)],
                first,
                outputs,
                CancelHandle::default(),
                |_, _, _, _| panic!("issued a bad slot"),
                Box::new(|_| panic!("published a bad loan"))
            )
            .is_err()
        );
    }
}

fn fails_after_drain(fail: impl FnOnce(Read)) {
    let (mut reads, answer) = pending(CancelHandle::default());
    fail(reads.pop().unwrap());
    assert!(answer.get().is_none());
    complete_read(reads.pop().unwrap(), WIDTH, Ok(WIDTH));
    assert!(answer.get().unwrap().is_err());
}

#[test]
fn absent_and_short_reads_and_discarded_frames_drain_without_publication() {
    fails_after_drain(drop);
    fails_after_drain(|(slot, then)| {
        drop(then(IoDoneOwned {
            buf: Some(slot),
            filled: WIDTH,
            result: Ok(WIDTH),
        }))
    });
    fails_after_drain(|read| complete_read(read, WIDTH - 1, Ok(WIDTH - 1)));
    fails_after_drain(|read| complete_read(read, WIDTH - 1, Ok(WIDTH)));
    fails_after_drain(|read| complete_read(read, 0, Err(io::Error::other("read failed"))));
}

#[test]
fn a_broken_ring_retains_the_entire_loan_even_after_the_error_is_reported() {
    let mut retained = None;
    fails_after_drain(|(slot, then)| {
        retained = Some(slot);
        DefaultExecutor::new().run(then(IoDoneOwned {
            buf: None,
            filled: 0,
            result: Err(io::Error::other("ring failed")),
        }));
    });
    let owner: Weak<_> = Arc::downgrade(&retained.as_ref().unwrap().owner);
    assert_eq!(owner.strong_count(), 1);
    drop(retained);
    assert_eq!(owner.strong_count(), 0);
}

#[test]
fn the_wrong_slot_cannot_satisfy_an_arrival() {
    let (mut reads, answer) = pending(CancelHandle::default());
    let (first, rest) = reads.split_at_mut(1);
    mem::swap(&mut first[0].0, &mut rest[0].0);
    for read in reads {
        complete_read(read, WIDTH, Ok(WIDTH));
    }
    assert!(answer.get().unwrap().is_err());
}

#[test]
fn cancellation_and_refusal_stop_issuing_and_wait_for_accepted_reads() {
    for refuse in [true, false] {
        let cancel = CancelHandle::default();
        let answer = Answer::default();
        let mut held = Vec::new();
        let mut issued = 0;
        split(
            vec![0; 3 * WIDTH],
            vec![(0, 0), (0, 128), (0, 256)],
            vec![],
            vec![],
            cancel.clone(),
            |_, _, slot, then| {
                issued += 1;
                if issued == 2 {
                    if refuse {
                        return Err("read refused".into());
                    }
                    cancel.cancel();
                }
                held.push((slot, then));
                Ok(())
            },
            publisher(&answer),
        )
        .unwrap();
        assert_eq!(issued, 2);
        assert_eq!(held.len(), if refuse { 1 } else { 2 });
        for read in held {
            assert!(answer.get().is_none());
            complete_read(read, WIDTH, Ok(WIDTH));
        }
        assert!(answer.get().unwrap().is_err());
    }
}

#[test]
fn the_wide_geometry_includes_the_qualified_tail_and_bounds_every_part() {
    assert!(fits(7810, 7810 * 16));
    assert!(fits(7936, 7936 * 16));
    assert!(!fits(7937, 7937 * 16));
    assert!(!fits(7936, 7936 * 15));
}

#[cfg(unix)]
#[test]
fn only_file_backed_fp8_records_use_the_part_loan_and_fill_repeated_ids_in_place() {
    use super::super::{FileShard, MemoryShard, NgramRows};
    use euhedral_core::generics::LatticeSource;
    use euhedral_io::AsyncIo;
    use std::io::Write;
    use std::time::{Duration, Instant};

    let io = AsyncIo::open().unwrap();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&[7; WIDTH]).unwrap();
    file.write_all(&[5; WIDTH]).unwrap();
    let shard = Arc::new(FileShard::over(Arc::clone(&io), Arc::new(file.into()), 0, 2 * WIDTH as u64).unwrap());
    let other = Arc::new(MemoryShard(vec![0; 2 * WIDTH]));
    assert!(
        !NgramRows::fp8(vec![shard.clone(), other], 2, 4, 128, 1.0)
            .unwrap()
            .supports_split()
    );
    assert!(
        !NgramRows::fp8(vec![shard.clone()], 2, 2, 64, 1.0)
            .unwrap()
            .supports_split()
    );
    let table = NgramRows::fp8(vec![shard], 2, 2, 128, 1.0).unwrap();
    assert!(table.supports_split());
    let mut ids = vec![1; 128];
    ids[7] = 0;
    let answer = Answer::default();
    let loan = vec![0xff; ids.len() * WIDTH];
    let base = loan.as_ptr();
    Arc::new(table)
        .split_reads(&ids, 0..ids.len(), loan, CancelHandle::default(), publisher(&answer))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    while answer.get().is_none() {
        assert!(Instant::now() < deadline, "the file reads did not publish the part");
        io.reap();
        io.pull(&mut |frame| DefaultExecutor::new().run(frame), &mut |_| false, u64::MAX);
    }
    let returned = answer.get().unwrap().as_ref().unwrap();
    assert_eq!(returned.as_ptr(), base);
    for (row, id) in returned.as_chunks::<WIDTH>().0.iter().zip(ids) {
        assert_eq!(*row, [if id == 0 { 7 } else { 5 }; WIDTH]);
    }
}
