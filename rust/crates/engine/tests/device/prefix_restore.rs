//! The prompt prefix cache in the engine, on a GPU with the RCO artifact: a request restores the checkpoints an earlier
//! one captured and then produces the tokens a cold run produces, bit for bit. `#[ignore]`d; run one at a time in a
//! memory-capped scope (each loads the 12 GB artifact), with the CUDA library named by `euhedral.cuda.library` and the
//! artifact by `euhedral.qwen.rco-artifact`; a test skips without them. Every wait is bounded.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(clippy::print_stdout, reason = "a test reports what it measured")]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the test thread waits for hand-offs against a deadline and shares a flag with the hook it gives the engine"
)]

use std::mem;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::common;

use common::Closer;
use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    AdmissionError, CancelHandle, FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, QuantumEvent,
    Speculation,
};
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, ByteSize, GdnPromptRecurrence, KvFormat, ModelSettings, Settings};

/// The longest a device test waits for one hand-off; past it the test fails.
const WAIT: Duration = Duration::from_secs(20 * 60);
/// The tokens each request generates.
const GENERATED: u32 = 24;
/// The prompts' length: checkpoints fall at 2048 (the interval) and 2560 (the last granule boundary before the end).
const LENGTH: usize = 2600;

struct Machine {
    artifact: PathBuf,
    library: PathBuf,
    /// The prompt recurrence the engines of a test run.
    route: Auto<GdnPromptRecurrence>,
}

fn machine() -> Option<Machine> {
    let library = PathBuf::from(test_support::require_property("euhedral.cuda.library")?);
    let artifact = PathBuf::from(test_support::require_property("euhedral.qwen.rco-artifact")?);
    if !artifact.is_file() {
        println!("skipped: euhedral.qwen.rco-artifact names no file");
        return None;
    }
    Some(Machine {
        artifact,
        library,
        route: Auto::Value(GdnPromptRecurrence::Rows),
    })
}

/// The settings of a test engine over an attention cache of `format`.
fn settings_in(machine: &Machine, sequences: u32, cache: ByteSize, format: Auto<KvFormat>) -> Settings {
    let mut settings = Settings::with_model(ModelSettings {
        artifact: machine.artifact.clone(),
        name: "test".to_string(),
    });
    settings.context.max_tokens = 4096;
    settings.context.kv_cache_format = format;
    settings.kernels.graphs.captures_per_view = 8;
    settings.batching.max_sequences = sequences;
    settings.prefix_cache.size = cache;
    settings.kernels.gdn_prompt_recurrence = machine.route;
    settings
}

/// The engine without a prefix cache, from the cache of engines: it holds nothing a test could find, so tests share it.
fn cold_in(machine: &Machine, format: Auto<KvFormat>) -> (common::Card, Arc<EngineRuntime>) {
    common::engine(&settings_in(machine, 1, ByteSize(0), format), &machine.library)
}

/// Starts an engine of its own with `sequences` sequences and a prefix cache of `cache` bytes (0: off).
fn start(machine: &Machine, sequences: u32, cache: ByteSize) -> (Closer, Arc<EngineRuntime>) {
    common::start_engine(&settings_in(machine, sequences, cache, Auto::Auto), &machine.library)
}

/// The tokens a request that holds a sequence for the length of a test may generate: the test ends it, so it never
/// reaches this budget.
const BUSY: u32 = 3000;

/// Ends the request that held a sequence all test long: it was still running, and the cancel is what ended it.
fn end_busy(stop: &CancelHandle, busy: Arc<Handoff<Recording>>) {
    stop.cancel();
    let busy = busy.wait(WAIT).expect("the long request reports");
    assert_eq!(
        busy.outcome.reason,
        FinishReason::Cancelled,
        "the long request was still running when the test ended it"
    );
    assert_eq!(
        busy.outcome.cached_prompt_tokens, 0,
        "a long request restored a checkpoint, so its restore could fire the hook meant for the target"
    );
}

/// A prompt of `LENGTH` tokens whose first `shared` tokens are those of every prompt of `seed` 0 and whose others
/// are `seed`'s own.
fn prompt(seed: u64, shared: usize) -> Vec<u32> {
    (0..LENGTH)
        .map(|index| {
            let owner = if index < shared { 0 } else { seed };
            let mixed =
                (index as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ owner.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            1000 + (mixed >> 33) as u32 % 50_000
        })
        .collect()
}

#[derive(Debug)]
struct Recording {
    tokens: Vec<u32>,
    outcome: GenerationOutcome,
}

struct Recorder {
    tokens: Vec<u32>,
    done: Option<Arc<Handoff<Recording>>>,
}

impl GenerationListener for Recorder {
    fn prefill_done(&mut self, _at: Instant) {}

    fn token(&mut self, id: u32, _at: Instant) {
        self.tokens.push(id);
    }

    fn quantum(&mut self, _event: QuantumEvent) {}

    fn finished(&mut self, outcome: GenerationOutcome) {
        let done = self.done.take().expect("a generation finishes once");
        done.send(Recording {
            tokens: mem::take(&mut self.tokens),
            outcome,
        });
    }
}

impl Drop for Recorder {
    /// A listener dropped before its generation finished reports it as failed, so the test fails at once.
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            done.send(Recording {
                tokens: mem::take(&mut self.tokens),
                outcome: GenerationOutcome {
                    reason: FinishReason::Failed("the listener was dropped before the generation ended".to_string()),
                    prompt_tokens: 0,
                    generated: 0,
                    elapsed: Duration::ZERO,
                    cached_prompt_tokens: 0,
                },
            });
        }
    }
}

/// Starts a request and returns the hand-off its listener reports on.
fn submit(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    sampling: SamplingConfig,
    cancel: &CancelHandle,
) -> Result<Arc<Handoff<Recording>>, AdmissionError> {
    let done = Handoff::new();
    runtime.generate_cancellable(
        GenerationRequest {
            prompt: prompt.to_vec(),
            max_tokens,
            stop_tokens: Vec::new(),
            speculation: Speculation::Off,
            sampling,
            constraint: None,
            listener: Box::new(Recorder {
                tokens: Vec::new(),
                done: Some(Arc::clone(&done)),
            }),
        },
        cancel.clone(),
    )?;
    Ok(done)
}

fn generate(runtime: &EngineRuntime, prompt: &[u32], sampling: SamplingConfig) -> Recording {
    submit(runtime, prompt, GENERATED, sampling, &CancelHandle::default())
        .expect("the request is admitted")
        .wait(WAIT)
        .expect("the generation reports")
}

fn sampled(seed: u64) -> SamplingConfig {
    SamplingConfig::new(1.0, 40, 1.0, seed, false).unwrap()
}

/// The prompts of the first test, with the sampling each is run with and the position a warm engine restores.
fn cases() -> Vec<(&'static str, Vec<u32>, SamplingConfig, usize)> {
    let a = prompt(0, LENGTH);
    let b = prompt(1, 2100);
    let c = prompt(2, 2100);
    let d = prompt(3, 1000);
    vec![
        ("A greedy, first time", a.clone(), SamplingConfig::greedy(0), 0),
        ("A greedy, again", a.clone(), SamplingConfig::greedy(0), 2560),
        ("A sampled", a, sampled(11), 2560),
        (
            "B greedy, sharing 2100 tokens",
            b.clone(),
            SamplingConfig::greedy(0),
            2048,
        ),
        ("B sampled, after B's own checkpoints", b, sampled(12), 2560),
        ("C sampled, sharing 2100 tokens", c, sampled(13), 2048),
        ("D greedy, sharing 1000 tokens", d, SamplingConfig::greedy(0), 0),
    ]
}

/// The captured checkpoint pages and the restore copy move the FP8 rows and scales whole.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_restored_prefix_gives_the_tokens_of_a_cold_run_over_an_fp8_cache() {
    restored_prefix_equals_cold(Auto::Value(KvFormat::Fp8), Auto::Value(GdnPromptRecurrence::Rows));
}

/// The checkpoints a prompt leaves lie on the chunked recurrence's grid: a prefix restored from them continues to the
/// tokens of the uncut cold run. The recurrence is left at `auto`, which is the chunked one: the cold engine is the one
/// the `mtp` tests share, and the warm one is theirs with a prefix cache.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_restored_prefix_gives_the_tokens_of_a_cold_run_under_the_chunked_recurrence() {
    restored_prefix_equals_cold(Auto::Auto, Auto::Auto);
}

fn restored_prefix_equals_cold(format: Auto<KvFormat>, route: Auto<GdnPromptRecurrence>) {
    let Some(mut machine) = machine() else { return };
    machine.route = route;
    // The cold references: the cache is off.
    let (card, runtime) = cold_in(&machine, format);
    let cold: Vec<Recording> = cases()
        .iter()
        .map(|(_, prompt, sampling, _)| generate(&runtime, prompt, *sampling))
        .collect();
    for recording in &cold {
        assert_eq!(recording.outcome.reason, FinishReason::Length);
        assert_eq!(recording.outcome.cached_prompt_tokens, 0, "no cache restores nothing");
        assert_eq!(recording.tokens.len(), GENERATED as usize);
    }
    drop(runtime);
    drop(card);

    let (_card, runtime) = common::engine(&settings_in(&machine, 1, ByteSize::gib(2), format), &machine.library);
    for ((name, prompt, sampling, restored), cold) in cases().iter().zip(&cold) {
        let warm = generate(&runtime, prompt, *sampling);
        assert_eq!(warm.outcome.reason, FinishReason::Length, "{name}");
        assert_eq!(
            warm.outcome.cached_prompt_tokens, *restored,
            "{name}: the restored position"
        );
        assert_eq!(
            warm.tokens, cold.tokens,
            "{name}: tokens after the restore equal the cold run's"
        );
        println!("{name}: restored {restored} tokens, tokens equal the cold run's");
    }
    println!("prefix cache after the cases: {:?}", runtime.prefix_cache_stats());
}

/// Where the request that runs on a fresh sequence is cancelled.
#[derive(Clone, Copy, Debug)]
enum Point {
    /// The restore's rows are reserved and the cache has not planned the copy.
    Reserved,
    /// The restore's job is admitted.
    JobAdmitted,
    /// The first chunk is admitted behind the restore.
    ChunkAdmitted,
}

/// The hook of one step, once it is installed.
type Slot<F> = Arc<Mutex<Option<F>>>;

/// The hooks of the engine are set once, so the engine gets one of each that dispatches to the cell of the step that runs.
#[derive(Default)]
struct Hooks {
    copy: Slot<Arc<dyn Fn(bool) + Send + Sync>>,
    reserved: Slot<Arc<dyn Fn() + Send + Sync>>,
    quantum: Slot<Arc<dyn Fn(u64) + Send + Sync>>,
}

impl Hooks {
    fn install(runtime: &EngineRuntime) -> Hooks {
        let hooks = Hooks::default();
        let cell = Arc::clone(&hooks.copy);
        runtime.on_copy_admitted_for_tests(move |restore| {
            let hook = cell.lock().unwrap().clone();
            if let Some(hook) = hook {
                hook(restore);
            }
        });
        let cell = Arc::clone(&hooks.reserved);
        runtime.on_restore_reserved_for_tests(move || {
            let hook = cell.lock().unwrap().clone();
            if let Some(hook) = hook {
                hook();
            }
        });
        let cell = Arc::clone(&hooks.quantum);
        runtime.on_quantum_admitted_for_tests(move |start| {
            let hook = cell.lock().unwrap().clone();
            if let Some(hook) = hook {
                hook(start);
            }
        });
        hooks
    }

    fn clear(&self) {
        *self.copy.lock().unwrap() = None;
        *self.reserved.lock().unwrap() = None;
        *self.quantum.lock().unwrap() = None;
    }
}

/// The seed of the next long request's prompt: none repeats, so no long request restores the checkpoint of an earlier
/// one and only the target of a round restores.
static BUSY_SEEDS: AtomicU64 = AtomicU64::new(1000);

/// What the hook of one cancel point saw: it cancels the target at the first call, and the round checks that it ran
/// exactly once and after the target was submitted.
#[derive(Default)]
struct Probe {
    submitted: AtomicBool,
    early: AtomicBool,
    fired: AtomicUsize,
}

impl Probe {
    fn fire(&self, cancel: &CancelHandle) {
        if !self.submitted.load(Ordering::Acquire) {
            self.early.store(true, Ordering::Release);
        }
        if self.fired.fetch_add(1, Ordering::AcqRel) == 0 {
            cancel.cancel();
        }
    }

    fn assert_fired_once(&self, what: &str) {
        assert!(
            !self.early.load(Ordering::Acquire),
            "{what}: the hook ran before the target was submitted"
        );
        assert_eq!(self.fired.load(Ordering::Acquire), 1, "{what}: the hook ran once");
    }
}

/// The long requests that hold the lowest `count` sequences until [`release`].
fn occupy(runtime: &EngineRuntime, count: usize) -> Vec<(CancelHandle, Arc<Handoff<Recording>>)> {
    (0..count)
        .map(|_| {
            let stop = CancelHandle::default();
            let busy = submit(
                runtime,
                &prompt(BUSY_SEEDS.fetch_add(1, Ordering::Relaxed), 0)[..600],
                BUSY,
                SamplingConfig::greedy(0),
                &stop,
            )
            .expect("the long request is admitted");
            (stop, busy)
        })
        .collect()
}

fn release(held: Vec<(CancelHandle, Arc<Handoff<Recording>>)>) {
    for (stop, busy) in held {
        end_busy(&stop, busy);
    }
}

/// Sequences of the lifecycle engine: the fresh ones the cancel points use, one each, and the one that captures.
const SEQUENCES: u32 = 5;

/// One request captures a prompt's checkpoints on the first sequence of an engine of several; then a request on another
/// sequence restores them, a request cancelled in the middle of its restore leaves its sequence clean, a request on a
/// sequence no request has used is cancelled at each of three points of its restore and leaves it clean too, and the
/// engine closes within its bound while a capture runs. The steps run in this order on one engine: the hooks are set once.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_restore_cancelled_at_any_point_leaves_its_sequence_clean_and_the_engine_closes_during_a_capture() {
    let Some(machine) = machine() else { return };
    let _card = common::card();
    let (owner, runtime) = start(&machine, SEQUENCES, ByteSize::gib(2));
    let hooks = Hooks::install(&runtime);
    let shared = prompt(0, LENGTH);
    let first = generate(&runtime, &shared, SamplingConfig::greedy(0));
    assert_eq!(first.outcome.cached_prompt_tokens, 0);
    let fresh = |index: usize| runtime.inspect_sequence_at(index, |sequence| sequence.kv.device_pages());
    assert_eq!(fresh(1), Some(0), "the second sequence is one no request has used");

    // A long decode takes the lowest idle sequence (the first, which captured the checkpoints); the next request runs on
    // the second, which restores what the first captured.
    let held = occupy(&runtime, 1);
    let second = generate(&runtime, &shared, SamplingConfig::greedy(0));
    assert_eq!(second.outcome.reason, FinishReason::Length);
    assert_eq!(
        second.outcome.cached_prompt_tokens, 2560,
        "restored from the other sequence's capture"
    );
    assert_eq!(second.tokens, first.tokens);
    release(held);

    // The hook cancels the request the moment its restore's job is in flight.
    {
        let cancel = CancelHandle::default();
        let probe = Arc::new(Probe::default());
        let fire = {
            let (probe, cancel) = (Arc::clone(&probe), cancel.clone());
            Arc::new(move |restore: bool| {
                if restore {
                    probe.fire(&cancel);
                }
            })
        };
        *hooks.copy.lock().unwrap() = Some(fire);
        probe.submitted.store(true, Ordering::Release);
        let cancelled = submit(&runtime, &shared, GENERATED, SamplingConfig::greedy(0), &cancel)
            .expect("the request is admitted")
            .wait(WAIT)
            .expect("the generation reports");
        hooks.clear();
        probe.assert_fired_once("the restore's job was admitted");
        assert_eq!(cancelled.outcome.reason, FinishReason::Cancelled);
        assert!(
            cancelled.tokens.is_empty(),
            "nothing was generated: {:?}",
            cancelled.tokens
        );
        // The lease came back with nothing in flight.
        let state = runtime
            .inspect_sequence(|sequence| sequence.in_flight())
            .expect("the sequence is idle once the request ended");
        assert_eq!(state, 0, "no quantum or copy still holds the sequence");
        // The next request on the sequence is unaffected: it restores the same checkpoint and generates the same tokens.
        let next = generate(&runtime, &shared, SamplingConfig::greedy(0));
        assert_eq!(next.outcome.cached_prompt_tokens, 2560);
        assert_eq!(next.tokens, first.tokens);
    }

    // A request that restores on a sequence no request has used (so its reservation grows the cache, and the page-table
    // upload reads pinned staging) is cancelled at `point`: the sequence the next request gets back is clean. The long
    // requests hold the sequences before it.
    for (index, point) in [Point::Reserved, Point::JobAdmitted, Point::ChunkAdmitted]
        .into_iter()
        .enumerate()
    {
        let fresh_index = index + 2;
        let held = occupy(&runtime, fresh_index);
        assert_eq!(
            fresh(fresh_index),
            Some(0),
            "{point:?}: the sequence is one no request has used"
        );
        let cancel = CancelHandle::default();
        let probe = Arc::new(Probe::default());
        let fire = {
            let (probe, cancel) = (Arc::clone(&probe), cancel.clone());
            Arc::new(move || probe.fire(&cancel))
        };
        match point {
            Point::Reserved => {
                *hooks.reserved.lock().unwrap() = Some(fire);
            }
            Point::JobAdmitted => {
                *hooks.copy.lock().unwrap() = Some(Arc::new(move |restore| {
                    if restore {
                        fire();
                    }
                }));
            }
            Point::ChunkAdmitted => {
                *hooks.quantum.lock().unwrap() = Some(Arc::new(move |start| {
                    if start == 2560 {
                        fire();
                    }
                }));
            }
        }
        probe.submitted.store(true, Ordering::Release);
        let cancelled = submit(&runtime, &shared, GENERATED, SamplingConfig::greedy(0), &cancel)
            .expect("the request is admitted")
            .wait(WAIT)
            .expect("the generation reports");
        hooks.clear();
        probe.assert_fired_once(&format!("{point:?}"));
        assert_eq!(cancelled.outcome.reason, FinishReason::Cancelled, "{point:?}");
        assert!(cancelled.tokens.is_empty(), "{point:?}: {:?}", cancelled.tokens);
        // The pinned staging of the reservation may be reused now: a request that runs on the same sequence (the long
        // ones still hold the others) restores the checkpoint and gives the cold run's tokens.
        let next = generate(&runtime, &shared, SamplingConfig::greedy(0));
        assert_eq!(next.outcome.cached_prompt_tokens, 2560, "{point:?}");
        assert_eq!(next.tokens, first.tokens, "{point:?}");
        release(held);
    }
    println!("prefix cache after the cancels: {:?}", runtime.prefix_cache_stats());

    // The close, last: the engine ends with a capture in flight.
    let started = Handoff::new();
    let once = Arc::new(AtomicBool::new(false));
    {
        let (started, once) = (Arc::clone(&started), Arc::clone(&once));
        *hooks.copy.lock().unwrap() = Some(Arc::new(move |restore| {
            if !restore && !once.swap(true, Ordering::AcqRel) {
                started.send(());
            }
        }));
    }
    let done = submit(
        &runtime,
        &prompt(31, 0),
        GENERATED,
        SamplingConfig::greedy(0),
        &CancelHandle::default(),
    )
    .expect("the request is admitted");
    started.wait(WAIT).expect("a capture was admitted");
    let window = Duration::from_secs(60);
    let closed = owner.shutdown_within(runtime, window);
    closed.expect("the engine shuts down clean with a capture in flight");
    // The request ended through its listener, once: with the engine's close, not a hang.
    let recording = done.wait(Duration::from_secs(30)).expect("the request was told");
    assert!(
        matches!(
            recording.outcome.reason,
            FinishReason::Cancelled | FinishReason::Length | FinishReason::Failed(_)
        ),
        "{:?}",
        recording.outcome.reason
    );
}
