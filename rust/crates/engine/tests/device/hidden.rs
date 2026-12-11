//! Hidden rows on a GPU: a generation hands the post-final-norm hidden state of every row it runs to a sink, with the
//! logits of the rows that select. The tests are `#[ignore]`d and run locally, one at a time (each loads the 12 GB
//! artifact), through the system arbiter:
//! `system-run --gpu shared:14 --mem 24G --est 300 --who <name> -- cargo test -p euhedral-inference-engine --test device -- --ignored hidden::`.
//!
//! The artifact comes from `euhedral.qwen.rco-artifact` and the library from `euhedral.cuda.library`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(clippy::print_stdout, reason = "a test reports what it measured")]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O and waiting calls: a test reads the device and waits on hand-offs"
)]

use std::env;
use std::iter;
use std::mem;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::common;

use common::Card;
use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    AdmissionError, CancelHandle, FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, HiddenSink,
    QuantumEvent, Speculation,
};
use euhedral_inference_engine::sampling::SamplingConfig;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, ByteSize, ModelSettings, Settings};

/// The longest a device test waits for one hand-off; past it the test fails.
const WAIT: Duration = Duration::from_secs(20 * 60);

/// Rows of a prompt chunk: a longer prompt takes several.
const CHUNK: u32 = 64;

struct Machine {
    artifact: PathBuf,
    library: PathBuf,
}

fn machine() -> Option<Machine> {
    let library = PathBuf::from(test_support::require_property("euhedral.cuda.library")?);
    let artifact = PathBuf::from(test_support::require_property("euhedral.qwen.rco-artifact")?);
    if !artifact.is_file() {
        println!("skipped: euhedral.qwen.rco-artifact names no file");
        return None;
    }
    Some(Machine { artifact, library })
}

/// The engine every test of this binary runs on, one at a time.
fn shared_engine(machine: &Machine) -> (Card, Arc<EngineRuntime>) {
    start(machine)
}

fn start(machine: &Machine) -> (Card, Arc<EngineRuntime>) {
    start_with(machine, 1)
}

/// An engine of `sequences` sequences.
fn start_with(machine: &Machine, sequences: usize) -> (Card, Arc<EngineRuntime>) {
    let mut settings = Settings::with_model(ModelSettings {
        artifact: machine.artifact.clone(),
        name: "test".to_string(),
    });
    settings.context.max_tokens = 512;
    settings.kernels.graphs.captures_per_view = 8;
    settings.batching.prefill_chunk_tokens = Auto::Value(CHUNK);
    // A chunk of this size is no multiple of the cache's granule, and the cache never ran here.
    settings.prefix_cache.size = ByteSize(0);
    settings.batching.max_sequences = sequences as u32;
    common::engine(&settings, &machine.library)
}

/// A prompt of `length` ordinary token ids.
fn prompt(length: usize) -> Vec<u32> {
    (0..length).map(|index| 1000 + (index as u32 * 37) % 5000).collect()
}

/// What a generation told its listener.
struct Recording {
    tokens: Vec<u32>,
    outcome: GenerationOutcome,
}

/// A door the test holds shut: the sink waits at it until a listener opens it.
#[derive(Default)]
struct Gate(AtomicBool);

impl Gate {
    fn open(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Waits on the calling thread (a worker of the engine's lattice, which `Handoff::wait` refuses) until it opens.
    fn pass(&self) {
        let start = Instant::now();
        while !self.0.load(Ordering::Acquire) {
            assert!(start.elapsed() < WAIT, "the gate was never opened");
            thread::yield_now();
        }
    }
}

struct Recorder {
    /// Cancels the generation once its prompt has prefilled, when set.
    cancel_after_prefill: Option<CancelHandle>,
    /// Cancels the generation once this many quanta have retired, when set.
    cancel_after_quanta: Option<(usize, CancelHandle)>,
    /// Opens the gate once this many quanta have retired, when set.
    open_after_quanta: Option<(usize, Arc<Gate>)>,
    quanta: usize,
    tokens: Vec<u32>,
    done: Option<Arc<Handoff<Recording>>>,
}

impl GenerationListener for Recorder {
    fn prefill_done(&mut self, _at: Instant) {
        if let Some(cancel) = &self.cancel_after_prefill {
            cancel.cancel();
        }
    }

    fn token(&mut self, id: u32, _at: Instant) {
        self.tokens.push(id);
    }

    fn quantum(&mut self, _event: QuantumEvent) {
        self.quanta += 1;
        if let Some((count, cancel)) = &self.cancel_after_quanta
            && self.quanta == *count
        {
            cancel.cancel();
        }
        if let Some((count, gate)) = &self.open_after_quanta
            && self.quanta == *count
        {
            gate.open();
        }
    }

    fn finished(&mut self, outcome: GenerationOutcome) {
        let done = self.done.take().expect("a generation finishes once");
        done.send(Recording {
            tokens: mem::take(&mut self.tokens),
            outcome,
        });
    }
}

/// The rows one call of the sink heard.
struct Delivered {
    first_position: u64,
    rows: usize,
    hidden: Vec<u8>,
    logits: Option<Vec<u8>>,
}

/// Keeps what it hears, and hands it over when the engine lets go of it at the generation's end.
struct Collector {
    /// The first call waits at this gate: a sink that holds the first rows it was given while the engine goes on.
    hold: Option<Arc<Gate>>,
    heard: Vec<Delivered>,
    done: Option<Arc<Handoff<Vec<Delivered>>>>,
}

impl HiddenSink for Collector {
    fn rows(&mut self, first_position: u64, rows: usize, hidden: &[u8], logits: Option<&[u8]>) {
        if let Some(gate) = self.hold.take() {
            gate.pass();
        }
        self.heard.push(Delivered {
            first_position,
            rows,
            hidden: hidden.to_vec(),
            logits: logits.map(<[u8]>::to_vec),
        });
    }
}

impl Drop for Collector {
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            done.send(mem::take(&mut self.heard));
        }
    }
}

fn request(
    prompt: &[u32],
    max_tokens: u32,
    speculation: Speculation,
    sampling: SamplingConfig,
    done: &Arc<Handoff<Recording>>,
) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.to_vec(),
        max_tokens,
        stop_tokens: Vec::new(),
        speculation,
        sampling,
        constraint: None,
        listener: Box::new(Recorder {
            cancel_after_prefill: None,
            cancel_after_quanta: None,
            open_after_quanta: None,
            quanta: 0,
            tokens: Vec::new(),
            done: Some(Arc::clone(done)),
        }),
    }
}

fn greedy() -> SamplingConfig {
    SamplingConfig::new(0.0, 0, 1.0, 0, true).unwrap()
}

fn sampled() -> SamplingConfig {
    SamplingConfig::new(0.8, 40, 0.95, 1234, false).unwrap()
}

/// A generation without a sink.
fn plain(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    speculation: Speculation,
    sampling: SamplingConfig,
) -> Recording {
    let done = Handoff::new();
    runtime
        .generate(request(prompt, max_tokens, speculation, sampling, &done))
        .expect("the request is admitted");
    done.wait(WAIT).expect("the generation reports")
}

/// A generation that hands its hidden rows to a collector; the rows heard by the time its end was reported.
fn hidden(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    sampling: SamplingConfig,
) -> (Recording, Vec<Delivered>) {
    hidden_held(runtime, prompt, max_tokens, sampling, None)
}

/// A hidden generation under way: what it told its listener and its sink is waited for with [`Running::wait`].
struct Running {
    done: Arc<Handoff<Recording>>,
    heard: Arc<Handoff<Vec<Delivered>>>,
}

impl Running {
    fn wait(self) -> (Recording, Vec<Delivered>) {
        let recording = self.done.wait(WAIT).expect("the generation reports");
        let rows = self.heard.wait(WAIT).expect("the sink is let go of");
        (recording, rows)
    }
}

/// Starts a hidden generation of `generation`, with a sink whose first call waits at `gate`, and a listener of its own.
fn begin_hidden(
    runtime: &EngineRuntime,
    mut generation: GenerationRequest,
    listener: Recorder,
    gate: Option<Arc<Gate>>,
    cancel: CancelHandle,
) -> Running {
    let done = Handoff::new();
    let heard = Handoff::new();
    generation.listener = Box::new(Recorder {
        done: Some(Arc::clone(&done)),
        ..listener
    });
    runtime
        .generate_hidden(
            generation,
            Collector {
                hold: gate,
                heard: Vec::new(),
                done: Some(Arc::clone(&heard)),
            },
            cancel,
        )
        .expect("the request is admitted");
    Running { done, heard }
}

/// As [`hidden`], with a sink whose first call waits at `hold` (the listener opens it, when it has a count).
fn hidden_held(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    sampling: SamplingConfig,
    hold: Option<(usize, Arc<Gate>)>,
) -> (Recording, Vec<Delivered>) {
    let generation = request(prompt, max_tokens, Speculation::Off, sampling, &Handoff::new());
    let gate = hold.as_ref().map(|(_, gate)| Arc::clone(gate));
    let listener = Recorder {
        cancel_after_prefill: None,
        cancel_after_quanta: None,
        open_after_quanta: hold,
        quanta: 0,
        tokens: Vec::new(),
        done: None,
    };
    begin_hidden(runtime, generation, listener, gate, CancelHandle::default()).wait()
}

/// The sequence's draft seed rows: the rows the draft layer's catch-up reads, `rows` of them.
fn seed_rows(runtime: &EngineRuntime, rows: usize, hidden_bytes: usize) -> Vec<u8> {
    runtime
        .inspect_sequence(move |sequence| {
            let mut bytes = vec![0u8; rows * hidden_bytes];
            sequence
                .device
                .scratch
                .draft()
                .expect("the artifact drafts")
                .seed_rows
                .copy_to_host(0, &mut bytes)
                .expect("the seed rows are read");
            bytes
        })
        .expect("the generation gave the sequence back")
}

fn bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes(*pair)) << 16))
        .collect()
}

/// The hidden width the rows have: the size of one row of a chunk's rows, from a delivery that has one row.
fn hidden_bytes_of(delivered: &[Delivered]) -> usize {
    let one = delivered.iter().find(|call| call.rows == 1).expect("a decode row");
    one.hidden.len()
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn hidden_rows_are_the_seed_rows_the_catch_up_reads() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = shared_engine(&machine);

    // A request that drafts runs its verification on the row of the token it has, and the seed rows then hold that
    // row's post-final-norm hidden state, which the next catch-up reads. The hidden request decodes the same row.
    let ids = prompt(40);
    // A request that drafts and is cancelled once its prompt has prefilled leaves the chunk's rows in the seed buffer,
    // which its catch-up would read.
    let cancel = CancelHandle::default();
    let done = Handoff::new();
    let mut cancelled = request(&ids, 8, Speculation::Artifact, greedy(), &done);
    cancelled.listener = Box::new(Recorder {
        cancel_after_prefill: Some(cancel.clone()),
        cancel_after_quanta: None,
        open_after_quanta: None,
        quanta: 0,
        tokens: Vec::new(),
        done: Some(Arc::clone(&done)),
    });
    runtime
        .generate_cancellable(cancelled, cancel)
        .expect("the request is admitted");
    let prefilled = done.wait(WAIT).expect("the generation reports");
    assert_eq!(prefilled.outcome.reason, FinishReason::Cancelled);
    let chunk_hidden_bytes = runtime.config().hidden_size * 2;
    let chunk_reads = seed_rows(&runtime, 40, chunk_hidden_bytes);
    let speculative = plain(&runtime, &ids, 2, Speculation::Artifact, greedy());
    assert_eq!(speculative.outcome.reason, FinishReason::Length);
    let hidden_bytes = runtime.config().hidden_size * 2;
    let catch_up_reads = seed_rows(&runtime, 1, hidden_bytes);
    let (hidden_run, heard) = hidden(&runtime, &ids, 2, greedy());
    assert_eq!(hidden_run.outcome.reason, FinishReason::Length);
    assert_eq!(speculative.tokens, hidden_run.tokens, "the tokens are the same");
    let positions: Vec<(u64, usize)> = heard.iter().map(|call| (call.first_position, call.rows)).collect();
    assert_eq!(positions, [(0, 40), (40, 1)], "the prompt chunk, then the decode row");
    assert_eq!(
        heard[0].hidden, chunk_reads,
        "the prompt chunk's rows handed out are the rows the catch-up reads"
    );
    assert_eq!(
        heard[1].hidden, catch_up_reads,
        "the decode row handed out is the row the catch-up reads"
    );
    assert!(heard[1].logits.is_some() && heard[0].logits.is_some());
    println!("the row of {hidden_bytes} bytes equals the seed row");
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn hidden_rows_cover_every_row_with_logits_where_a_token_is_selected() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = shared_engine(&machine);

    // Three chunks (64, 64, 22) and five decode rows.
    let ids = prompt(150);
    let (recording, heard) = hidden(&runtime, &ids, 6, greedy());
    assert_eq!(recording.outcome.reason, FinishReason::Length);
    assert_eq!(recording.tokens.len(), 6);
    let positions: Vec<(u64, usize)> = heard.iter().map(|call| (call.first_position, call.rows)).collect();
    assert_eq!(
        positions,
        [
            (0, 64),
            (64, 64),
            (128, 22),
            (150, 1),
            (151, 1),
            (152, 1),
            (153, 1),
            (154, 1)
        ],
        "every row, once, in order"
    );
    let selecting: Vec<bool> = heard.iter().map(|call| call.logits.is_some()).collect();
    assert_eq!(
        selecting,
        [false, false, true, true, true, true, true, true],
        "the rows that select have logits"
    );
    // The token a row selects is the best of its logits.
    let tokens = &recording.tokens;
    for (call, token) in heard.iter().filter(|call| call.logits.is_some()).zip(tokens) {
        let logits = bf16(call.logits.as_ref().unwrap());
        let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(logits[*token as usize], best, "token {token} is a maximum of its row");
    }
    // The last row's hidden state is what the seed buffer holds at the end.
    let row_bytes = hidden_bytes_of(&heard);
    assert_eq!(
        heard.last().unwrap().hidden,
        seed_rows(&runtime, 1, row_bytes),
        "the last decode row is the seed row"
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn sampled_tokens_are_the_same_with_the_sink_on_and_off() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = shared_engine(&machine);

    let ids = prompt(100);
    for (name, sampling) in [("sampled", sampled()), ("greedy", greedy())] {
        let off = plain(&runtime, &ids, 24, Speculation::Off, sampling);
        let (on, heard) = hidden(&runtime, &ids, 24, sampling);
        assert_eq!(on.tokens, off.tokens, "{name}: the tokens");
        assert_eq!(on.outcome.generated, off.outcome.generated, "{name}: the count");
        let rows: usize = heard.iter().map(|call| call.rows).sum();
        assert_eq!(rows, 100 + 23, "{name}: a row for every prompt token and every decode");
        println!("{name}: {} tokens equal", on.tokens.len());
    }
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_request_that_speculates_is_refused() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = shared_engine(&machine);

    let done = Handoff::new();
    let refused = runtime.generate_hidden(
        request(&prompt(8), 4, Speculation::Artifact, greedy(), &done),
        Collector {
            hold: None,
            heard: Vec::new(),
            done: None,
        },
        CancelHandle::default(),
    );
    assert_eq!(refused.unwrap_err(), AdmissionError::HiddenWithSpeculation);
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_held_sink_holds_the_request_back_and_hears_every_row_in_order() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = shared_engine(&machine);

    // The sink's first call waits at a gate that opens when the third quantum retires: by then one quantum's rows are
    // in the sink and two wait, the most the owner may keep (the engine asserts it, and fails the request otherwise).
    let ids = prompt(20);
    let gate = Arc::new(Gate::default());
    let (recording, heard) = hidden_held(&runtime, &ids, 12, greedy(), Some((3, gate)));
    assert_eq!(recording.outcome.reason, FinishReason::Length);
    let positions: Vec<u64> = heard.iter().map(|call| call.first_position).collect();
    let expected: Vec<u64> = iter::once(0).chain(20..31).collect();
    assert_eq!(positions, expected, "every quantum's rows, once, in order");
}

/// Prompts of `length` token ids that differ from one `index` to the next.
fn prompt_of(index: usize, length: usize) -> Vec<u32> {
    (0..length)
        .map(|position| 1000 + ((position + index * 11) as u32 * 37) % 5000)
        .collect()
}

/// What a hidden generation told its sink and listener, compared whole.
fn assert_same(name: &str, together: &(Recording, Vec<Delivered>), alone: &(Recording, Vec<Delivered>)) {
    assert_eq!(together.0.tokens, alone.0.tokens, "{name}: the tokens");
    assert_eq!(together.1.len(), alone.1.len(), "{name}: the deliveries");
    for (call, (together, alone)) in together.1.iter().zip(&alone.1).enumerate() {
        assert_eq!(
            together.first_position, alone.first_position,
            "{name}: delivery {call}'s position"
        );
        assert_eq!(together.rows, alone.rows, "{name}: delivery {call}'s rows");
        assert_eq!(together.hidden, alone.hidden, "{name}: delivery {call}'s hidden rows");
        assert_eq!(together.logits, alone.logits, "{name}: delivery {call}'s logits");
    }
}

/// Starts one hidden generation for each of `prompts` at once; the last is cancelled after `cancel_last` quanta (the
/// prompt's chunk and then decode rows, which run in shared passes) when it is set.
fn together(
    runtime: &EngineRuntime,
    prompts: &[Vec<u32>],
    new_tokens: u32,
    cancel_last: Option<usize>,
) -> Vec<(Recording, Vec<Delivered>)> {
    let running: Vec<Running> = prompts
        .iter()
        .enumerate()
        .map(|(index, ids)| {
            let cancel = CancelHandle::default();
            let cancelled = cancel_last.filter(|_| index + 1 == prompts.len());
            let listener = Recorder {
                cancel_after_prefill: None,
                cancel_after_quanta: cancelled.map(|quanta| (quanta, cancel.clone())),
                open_after_quanta: None,
                quanta: 0,
                tokens: Vec::new(),
                done: None,
            };
            let generation = request(ids, new_tokens, Speculation::Off, greedy(), &Handoff::new());
            begin_hidden(runtime, generation, listener, None, cancel)
        })
        .collect();
    running.into_iter().map(Running::wait).collect()
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn concurrent_hidden_requests_share_passes_and_each_hears_what_it_would_alone() {
    const REQUESTS: usize = 3;
    let Some(machine) = machine() else { return };
    let (_card, runtime) = start_with(&machine, REQUESTS);

    let prompts: Vec<Vec<u32>> = (0..REQUESTS).map(|index| prompt_of(index, 40 + index * 9)).collect();
    let alone: Vec<_> = prompts.iter().map(|ids| hidden(&runtime, ids, 24, greedy())).collect();
    let before = runtime.pass_statistics();
    let shared = together(&runtime, &prompts, 24, None);
    let after = runtime.pass_statistics();
    for (index, (shared, alone)) in shared.iter().zip(&alone).enumerate() {
        assert_same(&format!("request {index}"), shared, alone);
    }
    println!(
        "HIDDEN_PASSES: {} passes, {} segments, {} batched, {} rows",
        after.passes - before.passes,
        after.segments - before.segments,
        after.batched - before.batched,
        after.rows - before.rows
    );
    assert!(
        after.batched > before.batched,
        "no pass held the decode rows of several hidden requests"
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_hidden_request_cancelled_among_others_leaves_their_rows_intact() {
    const REQUESTS: usize = 3;
    let Some(machine) = machine() else { return };
    let (_card, runtime) = start_with(&machine, REQUESTS);

    let prompts: Vec<Vec<u32>> = (0..REQUESTS).map(|index| prompt_of(index, 40 + index * 9)).collect();
    let alone: Vec<_> = prompts[..REQUESTS - 1]
        .iter()
        .map(|ids| hidden(&runtime, ids, 24, greedy()))
        .collect();
    let shared = together(&runtime, &prompts, 24, Some(8));
    assert_eq!(shared[REQUESTS - 1].0.outcome.reason, FinishReason::Cancelled);
    assert!(
        shared[REQUESTS - 1].0.tokens.len() < 24,
        "the request was cancelled while it decoded"
    );
    for (index, alone) in alone.iter().enumerate() {
        assert_same(&format!("request {index}"), &shared[index], alone);
    }
}

/// The aggregate hidden-generation rate of `EUHEDRAL_HIDDEN_SEQUENCES` concurrent requests of 256 prompt tokens and 128
/// new tokens, which a run of its own measures (a run without the variable measures nothing).
#[test]
#[ignore = "a measurement: needs a GPU, the native library and the RCO artifact"]
fn hidden_generation_rate_of_concurrent_requests() {
    const NEW_TOKENS: u32 = 128;
    let Some(machine) = machine() else { return };
    let Some(requests) = env::var("EUHEDRAL_HIDDEN_SEQUENCES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
    else {
        println!("skipped: set EUHEDRAL_HIDDEN_SEQUENCES to the number of concurrent requests");
        return;
    };
    let (_card, runtime) = start_with(&machine, requests);
    let prompts: Vec<Vec<u32>> = (0..requests).map(|index| prompt_of(index, 256)).collect();
    // The first run warms the kernels and the graphs.
    together(&runtime, &prompts, 8, None);
    let before = runtime.pass_statistics();
    let start = Instant::now();
    let runs = together(&runtime, &prompts, NEW_TOKENS, None);
    let seconds = start.elapsed().as_secs_f64();
    let after = runtime.pass_statistics();
    let tokens: usize = runs.iter().map(|(recording, _)| recording.tokens.len()).sum();
    println!(
        "HIDDEN_RATE: {requests} requests, {tokens} tokens in {seconds:.2} s (prefill included): {:.1} tokens/s; {} passes, {} segments",
        tokens as f64 / seconds,
        after.passes - before.passes,
        after.segments - before.segments
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_hidden_request_shares_passes_with_a_sampled_speculative_one() {
    const NEW_TOKENS: u32 = 48;
    let Some(machine) = machine() else { return };
    let (_card, runtime) = start_with(&machine, 2);

    let hidden_ids = prompt_of(0, 40);
    let speculative_ids = prompt_of(1, 60);
    let hidden_alone = hidden(&runtime, &hidden_ids, NEW_TOKENS, greedy());
    let speculative_alone = plain(&runtime, &speculative_ids, NEW_TOKENS, Speculation::Artifact, sampled());

    let before = runtime.pass_statistics();
    let done = Handoff::new();
    runtime
        .generate(request(
            &speculative_ids,
            NEW_TOKENS,
            Speculation::Artifact,
            sampled(),
            &done,
        ))
        .expect("the request is admitted");
    let listener = Recorder {
        cancel_after_prefill: None,
        cancel_after_quanta: None,
        open_after_quanta: None,
        quanta: 0,
        tokens: Vec::new(),
        done: None,
    };
    let generation = request(&hidden_ids, NEW_TOKENS, Speculation::Off, greedy(), &Handoff::new());
    let hidden_together = begin_hidden(&runtime, generation, listener, None, CancelHandle::default()).wait();
    let speculative_together = done.wait(WAIT).expect("the generation reports");
    let after = runtime.pass_statistics();

    assert_same("the hidden request", &hidden_together, &hidden_alone);
    assert_eq!(
        speculative_together.tokens, speculative_alone.tokens,
        "the speculative request's tokens"
    );
    println!(
        "MIXED_PASSES: {} passes, {} segments, {} batched",
        after.passes - before.passes,
        after.segments - before.segments,
        after.batched - before.batched
    );
    assert!(
        after.batched > before.batched,
        "no pass held a hidden row next to a speculative verification"
    );
}
