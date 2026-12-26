use std::sync::atomic::{AtomicUsize, Ordering};

use euhedral_core::generics::AbstractExecutor;
use euhedral_core::impls::DefaultExecutor;

use super::*;

fn ranges() -> Vec<ReadRange<Vec<u8>>> {
    (0..3)
        .map(|index| ReadRange {
            tensor: format!("range {index}"),
            skip: 0,
            memory: vec![index],
        })
        .collect()
}

fn places() -> Vec<(usize, u64)> {
    vec![(0, 0), (0, 1), (0, 2)]
}

struct Reports {
    outcome: Handoff<Result<Vec<Vec<u8>>, CheckpointError>>,
    count: AtomicUsize,
}

fn reported() -> (Arc<Reports>, Done<Vec<Vec<u8>>>) {
    let results = Arc::new(Reports {
        outcome: Handoff::empty(),
        count: AtomicUsize::new(0),
    });
    let captured = Arc::clone(&results);
    (
        results,
        Arc::new(move |result| {
            captured.count.fetch_add(1, Ordering::SeqCst);
            captured.outcome.send(result);
        }),
    )
}

fn complete_read(memory: Vec<u8>, then: ReadReply<Vec<u8>>) -> FrameBox {
    then(IoDoneOwned {
        buf: Some(memory),
        result: Ok(1),
        filled: 1,
    })
}

fn refused(memory: Vec<u8>, then: ReadReply<Vec<u8>>) -> Refused<ReadReply<Vec<u8>>, Vec<u8>> {
    Refused {
        error: IoError::other("the read offer was refused"),
        then,
        buf: memory,
    }
}

#[test]
fn a_last_read_that_completes_during_submission_publishes_once_from_its_frame() {
    let executor = DefaultExecutor::new();
    let (results, then) = reported();
    let mut terminal = None;
    submit_ranges(ranges(), places(), then, &Arc::new(()), |(_, offset), memory, then| {
        let frame = complete_read(memory, then);
        if offset == 2 {
            terminal = Some(frame);
        } else {
            executor.run(frame);
        }
        assert!(results.count.load(Ordering::SeqCst) == 0);
        Ok(())
    })
    .unwrap();

    assert!(
        results.count.load(Ordering::SeqCst) == 0,
        "submission published the outcome inline"
    );
    executor.run(terminal.expect("the last completion never supplied a frame"));
    assert_eq!(results.count.load(Ordering::SeqCst), 1);
    assert_eq!(
        results.outcome.take().unwrap().unwrap(),
        vec![vec![0], vec![1], vec![2]]
    );
}

#[test]
fn a_refused_last_offer_reports_one_error_after_the_earlier_reads_end() {
    let executor = DefaultExecutor::new();
    let (results, then) = reported();
    submit_ranges(ranges(), places(), then, &Arc::new(()), |(_, offset), memory, then| {
        if offset == 2 {
            return Err(refused(memory, then));
        }
        executor.run(complete_read(memory, then));
        Ok(())
    })
    .unwrap();

    assert_eq!(results.count.load(Ordering::SeqCst), 1);
    assert!(
        results
            .outcome
            .take()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("range 2")
    );
}

#[test]
fn a_partial_refusal_settles_once_after_accepted_reads_and_never_offers_the_tail() {
    let executor = DefaultExecutor::new();
    let (results, then) = reported();
    let mut accepted = None;
    submit_ranges(
        ranges(),
        places(),
        then,
        &Arc::new(()),
        |(_, offset), memory, then| match offset {
            0 => {
                accepted = Some((memory, then));
                Ok(())
            }
            1 => Err(refused(memory, then)),
            _ => panic!("submitted a range after refusal"),
        },
    )
    .unwrap();

    assert!(
        results.count.load(Ordering::SeqCst) == 0,
        "the accepted read still owns its range"
    );
    let (memory, then) = accepted.expect("the first range never started");
    executor.run(complete_read(memory, then));
    assert_eq!(results.count.load(Ordering::SeqCst), 1);
    assert!(
        results
            .outcome
            .take()
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("range 1")
    );
}
