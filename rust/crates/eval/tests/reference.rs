//! The reference writer on a real lattice, without a device: a stand-in for the engine forces each chunk from a thread
//! of its own, and the file the writer leaves is compared with the bytes the rows must make.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, waiting call: a test thread waits on the hand-off for the run it started, and reads its files"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use euhedral_inference_engine::generation::{FinishReason, GenerationOutcome, LogitsSink};
use euhedral_inference_eval::reference::{
    Forcer, Options, ReferenceError, Written, encode_record,
    partial::{Partial, partial_path},
    write,
};
use euhedral_inference_quantization::kld::{Reference, encode_head};
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

const CONTEXT: usize = 12;
const VOCABULARY: usize = 21;
const CHUNKS: usize = 3;
const HANG: Duration = Duration::from_secs(20);

struct World {
    host: Arc<HostRuntime>,
}

impl World {
    fn start() -> World {
        let mut settings = Settings::with_model(ModelSettings::default());
        // Two workers: a test host does not need a lattice worker per core, and starting and closing one does.
        settings.host.cpus = Auto::Value(CpuList::parse("0-1").expect("a CPU list"));
        let host =
            HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _| drop(frame)).expect("the host starts");
        World { host: Arc::new(host) }
    }

    fn run(
        &self,
        forcer: &Arc<impl Forcer + 'static>,
        out: &Path,
        tokens: Vec<Vec<u32>>,
        options: Options,
    ) -> Result<Written, ReferenceError> {
        let forcer: Arc<dyn Forcer> = Arc::clone(forcer) as Arc<dyn Forcer>;
        let reference = Reference {
            context: CONTEXT,
            vocabulary: VOCABULARY,
            tokens,
        };
        write(&self.host, forcer, out, reference, options)
            .wait(HANG)
            .expect("the run never ended")
    }

    fn finish(self) {
        self.host.close_gracefully(Instant::now() + HANG);
    }
}

fn tokens() -> Vec<Vec<u32>> {
    (0..CHUNKS)
        .map(|chunk| {
            (0..CONTEXT)
                .map(|i| ((chunk * 7 + i * 3) % VOCABULARY) as u32)
                .collect()
        })
        .collect()
}

/// The BF16 logits row that predicts step `step` of a chunk that starts with `first`.
fn logits(first: u32, step: usize) -> Vec<u8> {
    (0..VOCABULARY)
        .flat_map(|token| {
            let value = ((first as usize * 13 + step * 5 + token * 11) % 19) as f32 - 9.0;
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// What the engine does, said by a test: the rows come from `logits`; a call can be made to fail.
struct Fake {
    calls: AtomicUsize,
    /// The rows of a pass the last call was given.
    rows: AtomicUsize,
    /// The call (counting from 0) that ends with a failed outcome after one row, if any.
    fail_call: Option<usize>,
    /// The call that does not start.
    refuse_call: Option<usize>,
    /// Rows shorter than the vocabulary.
    short_rows: bool,
}

impl Fake {
    fn new() -> Arc<Fake> {
        Arc::new(Fake {
            calls: AtomicUsize::new(0),
            rows: AtomicUsize::new(0),
            fail_call: None,
            refuse_call: None,
            short_rows: false,
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

fn outcome(reason: FinishReason, generated: usize) -> GenerationOutcome {
    GenerationOutcome {
        reason,
        prompt_tokens: 0,
        generated,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: 0,
    }
}

impl Forcer for Fake {
    fn force(
        &self,
        prefix: Vec<u32>,
        forced: Vec<u32>,
        rows: usize,
        mut sink: Box<dyn LogitsSink>,
    ) -> Result<(), String> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        self.rows.store(rows, Ordering::SeqCst);
        if self.refuse_call == Some(call) {
            return Err("no sequence is free".to_owned());
        }
        let fail = self.fail_call == Some(call);
        let short = self.short_rows;
        thread::spawn(move || {
            for (step, token) in forced.iter().enumerate() {
                if fail && step == 1 {
                    sink.finished(outcome(FinishReason::Failed("the device failed".to_owned()), step));
                    return;
                }
                let mut row = logits(prefix[0], step);
                if short {
                    row.truncate(row.len() - 2);
                }
                sink.row(step, *token, &row);
            }
            sink.finished(outcome(FinishReason::Length, forced.len()));
        });
        Ok(())
    }
}

#[allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "a test fixture: a peer thread waits, under a deadline, for the arrival of the other chunks"
)]
mod gate {
    use std::sync::{Condvar, Mutex};

    use super::HANG;

    /// Counts the chunks that have ended.
    pub struct Gate {
        ended: Mutex<usize>,
        changed: Condvar,
    }

    impl Gate {
        pub fn ended(&self) {
            *self.ended.lock().unwrap() += 1;
            self.changed.notify_all();
        }

        /// Waits until `count` chunks have ended; a hang is the failure.
        pub fn wait_for(&self, count: usize) {
            let guard = self.ended.lock().unwrap();
            let (_guard, result) = self
                .changed
                .wait_timeout_while(guard, HANG, |ended| *ended < count)
                .unwrap();
            assert!(
                !result.timed_out(),
                "the other chunks never ended while one was held: the run does not force chunks at once"
            );
        }
    }

    impl Gate {
        pub fn new() -> Gate {
            Gate {
                ended: Mutex::new(0),
                changed: Condvar::new(),
            }
        }
    }
}

use gate::Gate;

/// A stand-in that holds one chunk until every other chunk has ended, so the chunks end out of order, and then ends it
/// whole or failed. The others can only end while the held one is in flight when the run forces several at once.
struct Ordered {
    calls: AtomicUsize,
    /// The call (counting from 0, which is the chunk when a run starts at the first) that is held.
    held: usize,
    fails: bool,
    gate: Arc<Gate>,
}

impl Ordered {
    fn new(held: usize, fails: bool) -> Arc<Ordered> {
        Arc::new(Ordered {
            calls: AtomicUsize::new(0),
            held,
            fails,
            gate: Arc::new(Gate::new()),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl Forcer for Ordered {
    fn force(
        &self,
        prefix: Vec<u32>,
        forced: Vec<u32>,
        _rows: usize,
        mut sink: Box<dyn LogitsSink>,
    ) -> Result<(), String> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let (held, fails, gate) = (call == self.held, self.fails, Arc::clone(&self.gate));
        thread::spawn(move || {
            if held {
                gate.wait_for(CHUNKS - 1);
                if fails {
                    sink.finished(outcome(FinishReason::Failed("the device failed".to_owned()), 0));
                    return;
                }
            }
            for (step, token) in forced.iter().enumerate() {
                sink.row(step, *token, &logits(prefix[0], step));
            }
            sink.finished(outcome(FinishReason::Length, forced.len()));
            if !held {
                gate.ended();
            }
        });
        Ok(())
    }
}

/// The finished file the rows must make.
fn expected(tokens: &[Vec<u32>]) -> Vec<u8> {
    let layout = Reference {
        context: CONTEXT,
        vocabulary: VOCABULARY,
        tokens: tokens.to_vec(),
    };
    let mut bytes = encode_head(CONTEXT, VOCABULARY, tokens);
    for ids in tokens {
        for step in 0..layout.records() {
            bytes.extend(encode_record(&logits(ids[0], step)));
        }
    }
    bytes
}

fn out_path(directory: &Path) -> PathBuf {
    directory.join("reference.kld")
}

#[test]
fn a_run_writes_the_file_the_rows_make_and_leaves_no_partial() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let fake = Fake::new();
    let written = world.run(&fake, &out, tokens(), Options::default()).unwrap();
    assert_eq!(
        written,
        Written {
            completed: CHUNKS,
            finished: true
        }
    );
    assert_eq!(fake.calls(), CHUNKS);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    assert!(!partial_path(&out).exists());
    world.finish();
}

/// A run stopped after one chunk and run again forces only the chunks left, and its file is byte for byte the file of
/// a run that was never stopped. Catches a resume that restarts at chunk 0 or leaves the count in the file.
#[test]
fn a_stopped_run_resumes_to_the_bytes_of_an_unstopped_run() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let fake = Fake::new();
    let stopped = world
        .run(
            &fake,
            &out,
            tokens(),
            Options {
                stop_after: Some(1),
                ..Options::default()
            },
        )
        .unwrap();
    assert_eq!(
        stopped,
        Written {
            completed: 1,
            finished: false
        }
    );
    assert!(!out.exists());
    let partial = partial_path(&out);
    let whole = expected(&tokens()).len() as u64 + 8;
    assert_eq!(fs::metadata(&partial).unwrap().len(), whole);
    assert_eq!(fake.calls(), 1);

    let resumed = world.run(&fake, &out, tokens(), Options::default()).unwrap();
    assert!(resumed.finished);
    assert_eq!(fake.calls(), CHUNKS, "only the two chunks left were forced");
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    assert!(!partial.exists());
    world.finish();
}

/// A chunk whose run fails is not recorded: the partial file keeps the count of the chunks before it, and a run that
/// starts again redoes that chunk. Catches a count recorded before the chunk's rows are whole.
#[test]
fn a_chunk_that_fails_is_redone_after_the_chunks_before_it() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let failing = Arc::new(Fake {
        calls: AtomicUsize::new(0),
        rows: AtomicUsize::new(0),
        fail_call: Some(1),
        refuse_call: None,
        short_rows: false,
    });
    let error = world.run(&failing, &out, tokens(), Options::default()).unwrap_err();
    assert!(error.to_string().contains("the device failed"), "{error}");
    assert!(!out.exists());
    let bytes = fs::read(partial_path(&out)).unwrap();
    assert_eq!(&bytes[bytes.len() - 8..], &1u64.to_le_bytes());

    let fake = Fake::new();
    let resumed = world.run(&fake, &out, tokens(), Options::default()).unwrap();
    assert!(resumed.finished);
    assert_eq!(fake.calls(), CHUNKS - 1);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    world.finish();
}

/// Catches a writer that takes up a partial file of other tokens, or touches it before it has checked.
#[test]
fn a_partial_file_of_other_tokens_is_refused_and_left_alone() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let fake = Fake::new();
    world
        .run(
            &fake,
            &out,
            tokens(),
            Options {
                stop_after: Some(1),
                ..Options::default()
            },
        )
        .unwrap();
    let before = fs::read(partial_path(&out)).unwrap();
    let mut other = tokens();
    other[2][5] = (other[2][5] + 1) % VOCABULARY as u32;
    let calls = fake.calls();
    let error = world.run(&fake, &out, other, Options::default()).unwrap_err();
    assert!(matches!(error, ReferenceError::Mismatch(_)), "{error}");
    assert_eq!(fake.calls(), calls);
    assert_eq!(fs::read(partial_path(&out)).unwrap(), before);
    world.finish();
}

/// Catches a writer that overwrites a finished reference.
#[test]
fn an_existing_output_is_refused_and_untouched() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    fs::write(&out, b"keep me").unwrap();
    let world = World::start();
    let fake = Fake::new();
    let error = world.run(&fake, &out, tokens(), Options::default()).unwrap_err();
    assert!(matches!(error, ReferenceError::Refused(_)), "{error}");
    assert_eq!(fs::read(&out).unwrap(), b"keep me");
    assert_eq!(fake.calls(), 0);
    assert!(!partial_path(&out).exists());
    world.finish();
}

/// Catches a run that waits for a chunk the engine never started, or reports success for it.
#[test]
fn an_engine_that_does_not_start_ends_the_run_with_its_reason() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let fake = Arc::new(Fake {
        calls: AtomicUsize::new(0),
        rows: AtomicUsize::new(0),
        fail_call: None,
        refuse_call: Some(1),
        short_rows: false,
    });
    let error = world.run(&fake, &out, tokens(), Options::default()).unwrap_err();
    assert!(error.to_string().contains("no sequence is free"), "{error}");
    assert!(!out.exists());
    world.finish();
}

/// Catches a row of the wrong size being written as a record.
#[test]
fn a_row_of_the_wrong_size_fails_the_chunk() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let fake = Arc::new(Fake {
        calls: AtomicUsize::new(0),
        rows: AtomicUsize::new(0),
        fail_call: None,
        refuse_call: None,
        short_rows: true,
    });
    let error = world.run(&fake, &out, tokens(), Options::default()).unwrap_err();
    assert!(error.to_string().contains("bytes"), "{error}");
    world.finish();
}

#[test]
fn stopping_before_the_end_at_the_last_chunk_still_finishes() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let fake = Fake::new();
    let written = world
        .run(
            &fake,
            &out,
            tokens(),
            Options {
                stop_after: Some(CHUNKS),
                ..Options::default()
            },
        )
        .unwrap();
    assert!(written.finished);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    world.finish();
}

/// A run killed after the seal cut the count off and before the rename leaves a complete file without its count. The
/// next run renames it and forces nothing, where a size check that only knows the whole size discards the work.
#[test]
fn a_file_sealed_but_not_renamed_is_renamed_without_forcing() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    fs::write(partial_path(&out), expected(&tokens())).unwrap();
    let world = World::start();
    let fake = Fake::new();
    let written = world.run(&fake, &out, tokens(), Options::default()).unwrap();
    assert!(written.finished);
    assert_eq!(fake.calls(), 0);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    assert!(!partial_path(&out).exists());
    world.finish();
}

fn count_in(partial: &Path) -> u64 {
    let bytes = fs::read(partial).unwrap();
    u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap())
}

/// A chunk that ends whole after the chunks behind it leaves the same bytes as an in-order run: the records sit at
/// fixed offsets. The held chunk can only end after the others, so the run must force them at once.
#[test]
fn chunks_that_end_out_of_order_make_the_same_file() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let ordered = Ordered::new(0, false);
    let written = world.run(&ordered, &out, tokens(), Options::default()).unwrap();
    assert!(written.finished);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    world.finish();
}

/// The count of complete chunks advances only over the prefix of whole chunks: chunks 1 and 2 are whole and durable
/// when chunk 0 fails, and the count stays 0, so a resume forces all three. Catches a count that names the chunks
/// that ended instead of the prefix.
#[test]
fn the_count_does_not_pass_a_chunk_that_is_not_whole() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let ordered = Ordered::new(0, true);
    let error = world.run(&ordered, &out, tokens(), Options::default()).unwrap_err();
    assert!(error.to_string().contains("the device failed"), "{error}");
    assert_eq!(count_in(&partial_path(&out)), 0);

    let fake = Fake::new();
    let resumed = world.run(&fake, &out, tokens(), Options::default()).unwrap();
    assert!(resumed.finished);
    assert_eq!(fake.calls(), CHUNKS);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    world.finish();
}

/// With chunk 1 failing after chunks 0 and 2 are whole, the count is 1, and the resume forces chunks 1 and 2, the
/// whole one included: a chunk after the gap is not trusted.
#[test]
fn a_resume_after_a_partial_group_forces_the_chunks_from_the_gap() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let ordered = Ordered::new(1, true);
    world.run(&ordered, &out, tokens(), Options::default()).unwrap_err();
    assert_eq!(ordered.calls(), CHUNKS);
    assert_eq!(count_in(&partial_path(&out)), 1);

    let fake = Fake::new();
    let resumed = world.run(&fake, &out, tokens(), Options::default()).unwrap();
    assert!(resumed.finished);
    assert_eq!(fake.calls(), CHUNKS - 1);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    world.finish();
}

/// The run feeds the engine the rows of a pass it was asked for, and with a batch of one forces the chunks one after
/// the other.
#[test]
fn the_rows_of_a_pass_reach_the_engine() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let fake = Fake::new();
    let options = Options {
        rows: 3,
        batch: 1,
        ..Options::default()
    };
    assert!(world.run(&fake, &out, tokens(), options).unwrap().finished);
    assert_eq!(fake.rows.load(Ordering::SeqCst), 3);
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
    world.finish();
}

#[allow(
    clippy::disallowed_types,
    reason = "a test fixture: the stand-in keeps the sinks it was given behind a lock until the test lets them go"
)]
mod held {
    use std::mem;
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    use euhedral_inference_engine::generation::LogitsSink;

    /// What the engine was asked for and has not answered: the prefix, the forced tokens and the sink of each call.
    pub type Pending = (Vec<u32>, Vec<u32>, Box<dyn LogitsSink>);

    #[derive(Default)]
    pub struct Held {
        calls: Mutex<Vec<Pending>>,
        asked: Condvar,
    }

    impl Held {
        pub fn keep(&self, call: Pending) {
            self.calls.lock().unwrap().push(call);
            self.asked.notify_all();
        }

        /// Waits until `count` calls are held; a hang is the failure.
        pub fn wait_for(&self, count: usize, hang: Duration) {
            let calls = self.calls.lock().unwrap();
            let (_calls, result) = self
                .asked
                .wait_timeout_while(calls, hang, |calls| calls.len() < count)
                .unwrap();
            assert!(!result.timed_out(), "the run never asked the engine for {count} chunks");
        }

        pub fn take(&self) -> Vec<Pending> {
            mem::take(&mut *self.calls.lock().unwrap())
        }
    }
}

/// A stand-in engine that answers nothing until the test says so.
#[derive(Default)]
struct Stalled {
    held: held::Held,
}

impl Forcer for Stalled {
    fn force(&self, prefix: Vec<u32>, forced: Vec<u32>, _rows: usize, sink: Box<dyn LogitsSink>) -> Result<(), String> {
        self.held.keep((prefix, forced, sink));
        Ok(())
    }
}

/// Starts a run on a stalled stand-in and returns once the engine has been asked for every chunk.
fn stalled_run(world: &World, out: &Path) -> (Arc<Stalled>, Arc<Handoff<Result<Written, ReferenceError>>>) {
    let stalled = Arc::new(Stalled::default());
    let reference = Reference {
        context: CONTEXT,
        vocabulary: VOCABULARY,
        tokens: tokens(),
    };
    let options = Options {
        batch: CHUNKS,
        ..Options::default()
    };
    let forcer: Arc<dyn Forcer> = Arc::clone(&stalled) as Arc<dyn Forcer>;
    let done = write(&world.host, forcer, out, reference, options);
    stalled.held.wait_for(CHUNKS, HANG);
    (stalled, done)
}

/// A graceful close of the host waits for a run in flight, and the run still writes its rows and renames its file
/// while the close is under way: it ends whole, and only then does the host report its close.
#[test]
fn a_graceful_close_lets_a_run_in_flight_finish_and_then_completes() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let (stalled, done) = stalled_run(&world, &out);
    let closed = Handoff::new();
    let sender = Arc::clone(&closed);
    assert!(world.host.on_complete(Box::new(move || sender.send(()))).is_ok());
    world.host.close_gracefully(Instant::now() + HANG);
    assert!(!closed.is_set(), "the host closed while a run was in flight");

    for (prefix, forced, mut sink) in stalled.held.take() {
        for (step, token) in forced.iter().enumerate() {
            sink.row(step, *token, &logits(prefix[0], step));
        }
        sink.finished(outcome(FinishReason::Length, forced.len()));
    }
    let written = done.wait(HANG).expect("the run never ended").unwrap();
    assert_eq!(
        written,
        Written {
            completed: CHUNKS,
            finished: true
        }
    );
    closed.wait(HANG).expect("the host never reported its close");
    assert_eq!(fs::read(&out).unwrap(), expected(&tokens()));
}

/// A forced close of the host ends a run whose engine answers nothing: once the engine lets go of its sinks, the run
/// reports a failure instead of leaving its caller waiting, and the file is not renamed.
#[test]
fn a_forced_close_ends_a_run_in_flight_with_a_failure() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let (stalled, done) = stalled_run(&world, &out);
    world.host.close();
    drop(stalled.held.take());
    let error = done.wait(HANG).expect("the run never ended").unwrap_err();
    assert!(matches!(error, ReferenceError::Engine(_)), "{error}");
    assert!(!out.exists());
}

/// A host that has drained takes no run: the refusal comes back as the run's error, with nothing started.
#[test]
fn a_run_on_a_closed_host_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    world.host.close();
    let fake = Fake::new();
    let error = world.run(&fake, &out, tokens(), Options::default()).unwrap_err();
    assert!(matches!(error, ReferenceError::Engine(_)), "{error}");
    assert_eq!(fake.calls(), 0);
}

/// Finishing a partial file whose I/O is closed returns the refusal of the durable rename to the caller and leaves the
/// partial file where it was.
#[test]
fn finishing_after_the_io_closed_returns_the_refusal_and_keeps_the_partial_file() {
    let directory = tempfile::tempdir().unwrap();
    let out = out_path(directory.path());
    let world = World::start();
    let reference = Reference {
        context: CONTEXT,
        vocabulary: VOCABULARY,
        tokens: tokens(),
    };
    let opened = Handoff::new();
    let sender = Arc::clone(&opened);
    Partial::open(
        world.host.io(),
        &out,
        reference,
        Box::new(move |partial| sender.send(partial)),
    );
    let mut partial = opened.wait(HANG).expect("the partial file never opened").unwrap();
    partial.set_completed(CHUNKS);
    world.host.close();
    let sealed = Handoff::new();
    let sender = Arc::clone(&sealed);
    partial.finish(Box::new(move |result| sender.send(result)));
    assert!(sealed.wait(HANG).expect("finish never answered").is_err());
    assert!(partial_path(&out).exists());
    assert!(!out.exists());
}
