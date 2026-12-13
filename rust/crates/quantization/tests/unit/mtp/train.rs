#![allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]

use std::sync::atomic::{AtomicU32, Ordering};

use super::lane::{Done, Job, Outcome};
use super::progress::Update;
use super::wait::STALL;
use super::*;

/// A lane that only counts its closes.
struct Counting {
    closes: Arc<AtomicU32>,
    close_error: bool,
}

impl Lane for Counting {
    fn window(self, _: Job, _: Done<Self, Outcome>) {}
    fn update(self, _: Update, _: Done<Self, ()>) {}
    fn read(self, _: u64, _: usize, _: Done<Self, Vec<u8>>) {}
    fn close(self) -> Result<(), RunError> {
        self.closes.fetch_add(1, Ordering::SeqCst);
        if self.close_error {
            Err(RunError::Broken("the close failed".to_owned()))
        } else {
            Ok(())
        }
    }
}

fn summary() -> Summary {
    Summary {
        saves: 2,
        stopped: false,
        best: 0.5,
    }
}

fn drive_with(outcome: Result<Summary, RunError>, close_error: bool) -> (Result<Summary, RunError>, u32) {
    let closes = Arc::new(AtomicU32::new(0));
    let lane = Counting {
        closes: Arc::clone(&closes),
        close_error,
    };
    let result = drive(STALL, |reply| reply.send(Ok(Ended { lane, outcome })));
    (result, closes.load(Ordering::SeqCst))
}

#[test]
fn a_run_that_ends_gives_its_summary_and_its_lane_is_closed_once() {
    let (result, closes) = drive_with(Ok(summary()), false);
    assert_eq!(result.unwrap(), summary());
    assert_eq!(closes, 1);
}

#[test]
fn a_run_that_fails_closes_its_lane_and_reports_the_run_error_before_the_close_error() {
    let (result, closes) = drive_with(Err(RunError::Broken("the run failed".to_owned())), true);
    assert!(matches!(result, Err(RunError::Broken(message)) if message == "the run failed"));
    assert_eq!(closes, 1);
}

#[test]
fn a_close_that_fails_after_a_good_run_is_reported() {
    let (result, closes) = drive_with(Ok(summary()), true);
    assert!(matches!(result, Err(RunError::Broken(message)) if message == "the close failed"));
    assert_eq!(closes, 1);
}

#[test]
fn a_run_dropped_without_an_answer_fails_without_a_lane_to_close() {
    let result = drive::<Counting>(STALL, drop);
    assert!(matches!(result, Err(RunError::Broken(message)) if message.contains("without answering")));
}
