use std::cell::RefCell;

use super::{Counters, Reading, Settled, settled};

/// A reading that records which stage was read, in order.
struct Fake {
    counters: Counters,
    marking: bool,
    failed: bool,
    limit: usize,
    calls: RefCell<Vec<&'static str>>,
}

impl Reading for Fake {
    fn counters(&self) -> Counters {
        self.calls.borrow_mut().push("counters");
        self.counters
    }

    fn marking(&self) -> bool {
        self.calls.borrow_mut().push("marking");
        self.marking
    }

    fn late(&self) -> (bool, usize) {
        self.calls.borrow_mut().push("late");
        (self.failed, self.limit)
    }
}

/// Three chunks all started and concluded, the count recorded over the prefix of `prefix` chunks.
fn quiet(prefix: usize) -> Counters {
    Counters {
        next: 3,
        concluded: 3,
        recorded: prefix,
        prefix,
        broken: false,
    }
}

fn decide(counters: Counters, marking: bool, failed: bool, limit: usize) -> (Settled, Vec<&'static str>) {
    let fake = Fake {
        counters,
        marking,
        failed,
        limit,
        calls: RefCell::new(Vec::new()),
    };
    let outcome = settled(&fake);
    (outcome, fake.calls.into_inner())
}

#[test]
fn a_run_that_is_not_quiet_is_pending_and_reads_nothing_late() {
    let open = Counters {
        concluded: 2,
        ..quiet(1)
    };
    let lagging = Counters {
        recorded: 0,
        ..quiet(1)
    };
    for counters in [open, lagging] {
        assert_eq!(decide(counters, false, true, 3), (Settled::Pending, vec!["counters"]));
    }
    assert_eq!(
        decide(quiet(1), true, true, 3),
        (Settled::Pending, vec!["counters", "marking"])
    );
}

#[test]
fn the_stages_are_read_counters_then_marking_then_late() {
    let (_, calls) = decide(quiet(3), false, false, 3);
    assert_eq!(calls, vec!["counters", "marking", "late"]);
}

#[test]
fn a_failure_read_late_ends_the_run_with_the_error() {
    assert_eq!(decide(quiet(1), false, true, 3).0, Settled::Failed);
    assert_eq!(decide(quiet(0), false, true, 3).0, Settled::Failed);
}

#[test]
fn a_run_without_failure_is_done_with_the_recorded_count() {
    assert_eq!(decide(quiet(3), false, false, 3).0, Settled::Done { completed: 3 });
    let capped = Counters {
        next: 2,
        concluded: 2,
        ..quiet(2)
    };
    assert_eq!(decide(capped, false, false, 2).0, Settled::Done { completed: 2 });
}

#[test]
fn a_resume_past_the_limit_is_done() {
    // `stop_after` below the completed count: the first chunk to start is already past the limit.
    let resumed = Counters {
        next: 5,
        concluded: 5,
        ..quiet(5)
    };
    assert_eq!(decide(resumed, false, false, 2).0, Settled::Done { completed: 5 });
}

#[test]
fn a_failed_count_write_ends_the_run_with_its_error_though_the_count_lags() {
    let broken = Counters {
        broken: true,
        recorded: 1,
        prefix: 2,
        ..quiet(2)
    };
    assert_eq!(decide(broken, false, true, 3).0, Settled::Failed);
}

#[test]
fn a_run_without_failure_is_pending_while_more_chunks_are_to_start() {
    assert_eq!(decide(quiet(3), false, false, 4).0, Settled::Pending);
}
