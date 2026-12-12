//! The row pipeline on a real lattice, without a GPU: rows are handed to a sink as the engine hands them, the reference
//! records are read with `AsyncIo`, and the steps are scored in `host` runtime frames.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, waiting call: a test thread waits on the hand-off for the frames it published, and writes its file"
)]

use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

use euhedral_inference_engine::generation::{FinishReason, GenerationOutcome, LogitsSink};
use euhedral_inference_eval::rows::{ReferenceRows, RowInput, RowSink, RowTask};
use euhedral_inference_quantization::kld::{self, Reference};
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

const FIELDS: usize = 2;
const CONTEXT: usize = 40;
const VOCABULARY: usize = 33;

fn bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// The logits of step `step`: a deterministic spread of values BF16 holds exactly.
fn logits(step: usize) -> Vec<u8> {
    bf16(
        &(0..VOCABULARY)
            .map(|token| ((token * 7 + step * 3) % 11) as f32 - 5.0)
            .collect::<Vec<_>>(),
    )
}

/// The record's log-probability of the forced token and the logits row's first value.
fn expected_fields(logits: &[u8], row: &kld::Row<'_>, forced: usize) -> [f64; FIELDS] {
    [
        row.log_p(forced),
        f64::from(f32::from_bits(
            u32::from(u16::from_le_bytes([logits[0], logits[1]])) << 16,
        )),
    ]
}

fn host() -> Arc<HostRuntime> {
    let mut settings = Settings::with_model(ModelSettings::default());
    // Two workers: a test host does not need a lattice worker per core, and starting and closing one does.
    settings.host.cpus = Auto::Value(CpuList::parse("0-1").expect("a CPU list"));
    Arc::new(HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _| drop(frame)).expect("the host starts"))
}

fn await_value<T>(handoff: &Handoff<T>) -> T {
    handoff.wait(Duration::from_secs(60)).expect("the hand-off was sent")
}

struct Scoring {
    rows: ReferenceRows,
}

impl RowTask for Scoring {
    fn fields(&self) -> usize {
        FIELDS
    }

    fn reference(&self) -> Option<&ReferenceRows> {
        Some(&self.rows)
    }

    fn compute(&self, input: &RowInput, out: &mut [f64]) {
        let row = kld::Row::new(&input.reference, VOCABULARY);
        out.copy_from_slice(&expected_fields(&input.logits, &row, input.forced as usize));
    }
}

#[test]
fn every_step_is_read_and_scored_in_frames_and_the_values_come_back_in_step_order() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("reference.kld");
    let tokens: Vec<Vec<u32>> = vec![(0..CONTEXT as u32).map(|i| i % VOCABULARY as u32).collect(); 2];
    let bytes = kld::encode(CONTEXT, VOCABULARY, &tokens, |chunk, step| {
        (
            1.0 / 16.0,
            -16.0,
            (0..VOCABULARY)
                .map(|token| (200 + 13 * ((token + step + chunk) % 17)) as u16)
                .collect(),
        )
    });
    fs::write(&path, &bytes).unwrap();

    let host = host();

    let reference = await_value(&Reference::read(host.io(), &path)).unwrap();
    let file = Arc::new(await_value(&kld::open_records(host.io(), &path)).unwrap());
    let steps = reference.records();
    assert_eq!(steps, 19);

    // Chunk 1: the reference's records of that chunk.
    let task = Arc::new(Scoring {
        rows: ReferenceRows {
            file: Arc::clone(&file),
            first_offset: reference.row_offset(1, 0),
            row_bytes: reference.row_bytes(),
        },
    });
    let (mut sink, engine, values) = RowSink::new(Arc::clone(&host), task, steps).unwrap();
    for step in 0..steps {
        sink.row(step, reference.forced(1)[step], &logits(step));
    }
    sink.finished(GenerationOutcome {
        reason: FinishReason::Length,
        prompt_tokens: reference.prefix_len(),
        generated: steps,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: 0,
    });
    drop(sink);
    assert_eq!(await_value(&engine).generated, steps);
    let scored = await_value(&values).expect("every step is scored");
    assert_eq!(scored.len(), steps * FIELDS);

    for step in 0..steps {
        let at = reference.row_offset(1, step) as usize;
        let row = kld::Row::new(&bytes[at..at + reference.row_bytes()], VOCABULARY);
        let expected = expected_fields(&logits(step), &row, reference.forced(1)[step] as usize);
        assert_eq!(&scored[step * FIELDS..(step + 1) * FIELDS], &expected, "step {step}");
    }

    host.close_gracefully(Instant::now() + Duration::from_secs(60));
}

#[test]
fn a_row_past_the_run_or_a_short_reference_record_fails_the_run_with_the_reason() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("short.bin");
    fs::write(&path, vec![0u8; 100]).unwrap();
    let host = host();

    let file = Arc::new(await_value(&kld::open_records(host.io(), &path)).unwrap());
    let task = Arc::new(Scoring {
        rows: ReferenceRows {
            file,
            first_offset: 0,
            row_bytes: 160,
        },
    });
    let (mut sink, _engine, values) = RowSink::new(Arc::clone(&host), task, 2).unwrap();
    sink.row(0, 1, &logits(0));
    sink.row(5, 1, &logits(1));
    drop(sink);
    let why = await_value(&values).expect_err("the run fails");
    assert!(
        why.contains("row 5 arrived in a run of 2 steps") || why.contains("reference record"),
        "{why}"
    );

    host.close_gracefully(Instant::now() + Duration::from_secs(60));
}

/// A task whose computation panics at one step.
struct PanicsAt(usize);

impl RowTask for PanicsAt {
    fn fields(&self) -> usize {
        1
    }

    fn compute(&self, input: &RowInput, out: &mut [f64]) {
        assert!(input.step != self.0, "the task fails at step {}", self.0);
        out[0] = 1.0;
    }
}

#[test]
fn a_panic_while_scoring_a_row_fails_the_run_naming_the_step_and_never_records_zeros() {
    let host = host();

    let (mut sink, _engine, values) = RowSink::new(Arc::clone(&host), Arc::new(PanicsAt(3)), 6).unwrap();
    for step in 0..6 {
        sink.row(step, 1, &logits(step));
    }
    drop(sink);
    let why = await_value(&values).expect_err("the run fails instead of reporting a zero for step 3");
    assert!(why.contains("step 3 has no values"), "{why}");

    host.close_gracefully(Instant::now() + Duration::from_secs(60));
}

/// A task with no reference records: each step's value is its forced token.
struct Forced;

impl RowTask for Forced {
    fn fields(&self) -> usize {
        1
    }

    fn compute(&self, input: &RowInput, out: &mut [f64]) {
        out[0] = f64::from(input.forced);
    }
}

fn outcome(steps: usize) -> GenerationOutcome {
    GenerationOutcome {
        reason: FinishReason::Length,
        prompt_tokens: 0,
        generated: steps,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: 0,
    }
}

/// A graceful close of the host waits for a run in flight: the rows that arrive while it is under way are still
/// computed, the run hands over its values, and only then does the host report its close.
#[test]
fn a_graceful_close_lets_a_run_in_flight_compute_its_rows_and_then_completes() {
    let host = host();
    let (mut sink, engine, values) = RowSink::new(Arc::clone(&host), Arc::new(Forced), 3).unwrap();
    let closed = Handoff::new();
    let sender = Arc::clone(&closed);
    assert!(host.on_complete(Box::new(move || sender.send(()))).is_ok());
    host.close_gracefully(Instant::now() + Duration::from_secs(60));
    assert!(!closed.is_set(), "the host closed while a run was in flight");

    for step in 0..3 {
        sink.row(step, 10 + step as u32, &logits(step));
    }
    sink.finished(outcome(3));
    drop(sink);
    assert_eq!(await_value(&engine).generated, 3);
    assert_eq!(await_value(&values).unwrap(), vec![10.0, 11.0, 12.0]);
    await_value(&closed);
}

/// A forced close of the host cuts a run off: the sink the engine lets go of reports the run failed, the values come
/// back as the failure, and nothing waits.
#[test]
fn a_forced_close_fails_a_run_in_flight_when_the_engine_lets_go_of_its_sink() {
    let host = host();
    let (mut sink, engine, values) = RowSink::new(Arc::clone(&host), Arc::new(Forced), 3).unwrap();
    sink.row(0, 10, &logits(0));
    host.close();
    drop(sink);
    assert!(matches!(await_value(&engine).reason, FinishReason::Failed(_)));
    await_value(&values).expect_err("the run did not compute every step");
}

/// A host that no longer takes work refuses the run before any row is taken.
#[test]
fn a_run_on_a_closed_host_is_refused() {
    let host = host();
    host.close();
    let refused = RowSink::new(Arc::clone(&host), Arc::new(Forced), 3).err();
    assert!(refused.is_some(), "a closed host took a run");
}
