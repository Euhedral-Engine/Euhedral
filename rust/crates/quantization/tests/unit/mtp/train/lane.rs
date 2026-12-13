#![allow(
    clippy::unwrap_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test: a failed unwrap is the failure, and a sink the test thread reads after the call ran"
)]

use std::sync::Mutex;

use super::*;

const ROWS: u32 = 8;
const HIDDEN: u32 = 4;
const DEPTHS: u32 = 2;

fn job(count: u32) -> Job {
    let (rows, depths) = (count as usize, DEPTHS as usize);
    Job {
        window: Window {
            a: 0,
            count,
            first_key: 0,
            labelled: true,
        },
        mode: Mode::Train,
        hidden: vec![0; rows * HIDDEN as usize * 2],
        ids: vec![0; depths * rows],
        labels: vec![0; depths * rows],
    }
}

fn check(job: &Job) -> Result<(), RunError> {
    check_window(job, ROWS, HIDDEN, DEPTHS)
}

#[test]
fn a_window_of_one_to_the_lanes_rows_with_its_inputs_whole_runs() {
    for count in [1, 5, ROWS] {
        check(&job(count)).unwrap();
    }
}

#[test]
fn a_window_of_no_rows_or_more_than_the_lane_has_is_refused() {
    assert!(check(&job(0)).is_err());
    assert!(check(&job(ROWS + 1)).is_err());
}

#[test]
fn a_window_whose_hidden_rows_ids_or_labels_are_the_wrong_length_is_refused() {
    let mut short = job(3);
    short.hidden.pop();
    let mut few_ids = job(3);
    few_ids.ids.pop();
    let mut few_labels = job(3);
    few_labels.labels.pop();
    for refused in [short, few_ids, few_labels] {
        assert!(matches!(check(&refused), Err(RunError::Broken(_))));
    }
}

#[test]
fn a_read_of_one_byte_to_a_chunk_runs_and_anything_else_is_refused() {
    check_read(1).unwrap();
    check_read(CHUNK_BYTES).unwrap();
    assert!(check_read(0).is_err());
    assert!(check_read(CHUNK_BYTES + 1).is_err());
}

#[test]
fn a_refused_call_gives_the_lane_back_to_its_done_with_the_error() {
    let seen = Arc::new(Mutex::new(None));
    let held = Arc::clone(&seen);
    refuse(
        7u8,
        RunError::Broken("no".to_owned()),
        Box::new(move |finished: Finished<u8, ()>| {
            *held.lock().unwrap() = Some((finished.lane, finished.result));
        }),
    );
    let (lane, result) = seen.lock().unwrap().take().unwrap();
    assert_eq!(lane, 7);
    assert!(matches!(result, Err(RunError::Broken(message)) if message == "no"));
}
