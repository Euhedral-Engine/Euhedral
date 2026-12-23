#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test: a failed unwrap is the failure, and the reports are read after the chunks end"
)]
use std::sync::atomic::AtomicBool;
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::Duration;

use euhedral_inference_engine::generation::{FinishReason, GenerationOutcome};

use super::*;

const STEPS: usize = 7;
const GROUP: usize = 3;
/// The targets the fake lane treats specially: a group holding one fails when it ends, or is refused when it starts.
const FAILS: u32 = 1000;
const REFUSED: u32 = 1001;

type Verdict = Result<Vec<f64>, String>;

/// The verdicts of the chunks as they end, and the signal that one more has.
#[derive(Default)]
struct Verdicts {
    ended: Mutex<Vec<Verdict>>,
    arrived: Condvar,
}

type Reports = Arc<Verdicts>;

fn row(target: u32) -> ScoreRow {
    ScoreRow {
        logits: Vec::new(),
        record: Vec::new(),
        target,
    }
}

/// What the fake lane scored: the size of each group it took, and whether it was closed.
#[derive(Default)]
struct Ledger {
    groups: Mutex<Vec<usize>>,
    closed: AtomicBool,
}

/// A lane that scores a row as [`FIELDS`] copies of its target, one group at a time, ending each in a thread of its own.
struct FakeLane(Arc<Ledger>);

impl GroupLane for FakeLane {
    fn group(&self) -> usize {
        GROUP
    }

    fn score(
        self,
        rows: Vec<ScoreRow>,
        done: Box<dyn FnOnce(GroupEnd<Self>) + Send>,
    ) -> Result<(), Box<Refusal<Self>>> {
        self.0.groups.lock().unwrap().push(rows.len());
        if rows.iter().any(|row| row.target == REFUSED) {
            return Err(Box::new(Refusal {
                lane: self,
                why: "refused to start".to_owned(),
            }));
        }
        thread::spawn(move || {
            let result = if rows.iter().any(|row| row.target == FAILS) {
                Err("failed at the end".to_owned())
            } else {
                Ok(rows.iter().flat_map(|row| [f64::from(row.target); FIELDS]).collect())
            };
            done(GroupEnd {
                lane: self,
                result,
                held: Box::new(()),
            });
        });
        Ok(())
    }

    fn close(self) {
        self.0.closed.store(true, Ordering::SeqCst);
    }
}

fn chunk(reports: &Reports) -> Arc<ChunkScore> {
    let sink = Arc::clone(reports);
    let chunk = ChunkScore::new(
        STEPS,
        Arc::new(move |verdict| {
            sink.ended.lock().unwrap().push(verdict);
            sink.arrived.notify_all();
        }),
    );
    chunk.finished(GenerationOutcome {
        reason: FinishReason::Length,
        prompt_tokens: 0,
        generated: STEPS,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: 0,
    });
    chunk
}

/// Waits until `reports` holds `count` verdicts; the lattice runs the retirements.
fn await_verdicts(reports: &Reports, count: usize) {
    let ended = reports.ended.lock().unwrap();
    let (_ended, timeout) = reports
        .arrived
        .wait_timeout_while(ended, Duration::from_secs(60), |ended| ended.len() < count)
        .unwrap();
    assert!(
        !timeout.timed_out(),
        "the chunks never ended: a group's retirement did not arrive"
    );
}

#[test]
fn rows_from_two_threads_all_land_in_their_own_chunk_and_step_through_one_lane() {
    let ledger = Arc::new(Ledger::default());
    let scorer = Scorer::new(FakeLane(Arc::clone(&ledger)));
    let reports: Reports = Arc::default();
    let chunks = [chunk(&reports), chunk(&reports)];
    thread::scope(|scope| {
        for (which, chunk) in chunks.iter().enumerate() {
            let (scorer, chunk) = (&scorer, Arc::clone(chunk));
            scope.spawn(move || {
                for step in 0..STEPS {
                    scorer.submit(Job {
                        chunk: Arc::clone(&chunk),
                        step,
                        row: row((which * 100 + step) as u32),
                    });
                }
            });
        }
    });
    drop(chunks);
    await_verdicts(&reports, 2);

    let expected = |which: usize| -> Vec<f64> {
        (0..STEPS)
            .flat_map(|step| [(which * 100 + step) as f64; FIELDS])
            .collect()
    };
    let mut ended: Vec<Vec<f64>> = reports
        .ended
        .lock()
        .unwrap()
        .iter()
        .map(|verdict| verdict.clone().expect("every row scored"))
        .collect();
    ended.sort_by(|a, b| a[0].total_cmp(&b[0]));
    assert_eq!(ended, vec![expected(0), expected(1)]);
    let groups = ledger.groups.lock().unwrap();
    assert_eq!(groups.iter().sum::<usize>(), 2 * STEPS, "every row rode in a group");
    assert!(groups.iter().all(|&rows| (1..=GROUP).contains(&rows)), "{groups:?}");
    drop(groups);
    scorer.close();
    assert!(ledger.closed.load(Ordering::SeqCst), "the close reached the lane");
}

/// A row the lane cannot score fails its chunk, and the next row fails at once with the same reason.
fn poisons(bad: u32) {
    let scorer = Scorer::new(FakeLane(Arc::default()));
    let reports: Reports = Arc::default();
    let first = chunk(&reports);
    scorer.submit(Job {
        chunk: Arc::clone(&first),
        step: 0,
        row: row(bad),
    });
    drop(first);
    await_verdicts(&reports, 1);
    let refused = reports.ended.lock().unwrap()[0].clone().unwrap_err();
    let later = chunk(&reports);
    scorer.submit(Job {
        chunk: Arc::clone(&later),
        step: 0,
        row: row(5),
    });
    drop(later);
    await_verdicts(&reports, 2);
    assert_eq!(
        reports.ended.lock().unwrap()[1],
        Err(refused),
        "a poisoned scorer fails later rows with its reason"
    );
}

#[test]
fn a_group_that_fails_at_its_end_poisons_the_scorer() {
    poisons(FAILS);
}

#[test]
fn a_group_the_lane_refuses_to_start_poisons_the_scorer() {
    poisons(REFUSED);
}
