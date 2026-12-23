//! Greedy and sampled generation on a GPU: the sequence's accounting, stops, cancellation, concurrency and staging. The
//! tests are `#[ignore]`d and share the rig's three engines, each of which loads the 12 GB artifact.
//!
//! The prompt is a chat prompt's token ids, [`CHAT_PROMPT`]. The tokens a test expects are the engine's own greedy
//! tokens for that prompt, taken first on the engine under test.
//!
//! The artifact comes from `euhedral.qwen.rco-artifact` and the library from `euhedral.cuda.library`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::print_stdout,
    reason = "a test reports the speeds and the counts it measured"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O and waiting calls: a test reads files and waits on hand-offs"
)]

use std::mem;
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use crate::rig::{self, Gate, Kind, Machine, Opening, WAIT, machine, tokenizer};

use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    AdmissionError, CancelHandle, FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, LogitsSink,
    QuantumEvent, Speculation, Verification,
};
use euhedral_inference_engine::runtime::stage_ring_for;
use euhedral_inference_engine::stages::QuantumKind;
use euhedral_inference_model::sampling::{SamplingConfig, TokenSampler};
use euhedral_inference_runtime::Handoff;
use euhedral_inference_tokenizer::prompt::chat::DOCUMENT;

/// A prompt, and the 128 tokens the engine selects after it greedily.
struct Greedy {
    prompt: Vec<u32>,
    generated: Vec<u32>,
}

/// The token ids of the chat prompt the tests use: a system turn, then a user turn, then the assistant's opening.
pub const CHAT_PROMPT: [u32; 29] = [
    248045, 846, 198, 814, 20139, 11, 303, 264, 2342, 2716, 41228, 11, 1204, 264, 3992, 1558, 18082, 1414, 799, 3817,
    506, 264, 854, 13, 248046, 198, 248045, 74455, 198,
];

/// The prompt and the 128 tokens `runtime` selects after it, with no stop token.
fn greedy_reference(runtime: &EngineRuntime) -> Greedy {
    let prompt = CHAT_PROMPT.to_vec();
    let recording = generate(runtime, &prompt, 128, &[]);
    assert_eq!(recording.outcome.reason, FinishReason::Length);
    assert_eq!(recording.tokens.len(), 128);
    Greedy {
        prompt,
        generated: recording.tokens,
    }
}

/// What a generation told its listener.
#[derive(Debug)]
struct Recording {
    tokens: Vec<u32>,
    token_times: Vec<Instant>,
    events: Vec<QuantumEvent>,
    verifications: Vec<Verification>,
    prefill_done: Option<Instant>,
    outcome: GenerationOutcome,
    began: Instant,
}

struct Recorder {
    tokens: Vec<u32>,
    token_times: Vec<Instant>,
    events: Vec<QuantumEvent>,
    verifications: Vec<Verification>,
    prefill_done: Option<Instant>,
    began: Instant,
    done: Option<Arc<Handoff<Recording>>>,
    /// Cancels the request once it has reported this many tokens.
    cancel_after: Option<(CancelHandle, usize)>,
    /// Cancels the request when one of its verifications retires after the engine has run this many batched passes:
    /// the request's next step is then offered, with the others', to a pass it is a member of.
    cancel_in_pass: Option<(CancelHandle, Weak<EngineRuntime>, u64)>,
    /// Waits on the gate when it reports its first token: the request keeps its sequence until the test opens it.
    hold: Option<Arc<Gate>>,
}

impl GenerationListener for Recorder {
    fn prefill_done(&mut self, at: Instant) {
        assert!(self.prefill_done.replace(at).is_none(), "the prefill is done once");
    }

    fn token(&mut self, id: u32, at: Instant) {
        self.tokens.push(id);
        self.token_times.push(at);
        if self.tokens.len() == 1
            && let Some(gate) = &self.hold
        {
            gate.pass();
        }
        if let Some((cancel, _)) = self
            .cancel_after
            .as_ref()
            .filter(|(_, after)| self.tokens.len() >= *after)
        {
            cancel.cancel();
        }
    }

    fn quantum(&mut self, event: QuantumEvent) {
        self.events.push(event);
    }

    fn verification(&mut self, event: Verification) {
        self.verifications.push(event);
        if let Some((cancel, runtime, passes)) = &self.cancel_in_pass
            && runtime
                .upgrade()
                .is_some_and(|runtime| runtime.pass_statistics().batched >= *passes)
        {
            cancel.cancel();
        }
    }

    fn finished(&mut self, outcome: GenerationOutcome) {
        let done = self.done.take().expect("a generation finishes once");
        done.send(Recording {
            tokens: mem::take(&mut self.tokens),
            token_times: mem::take(&mut self.token_times),
            events: mem::take(&mut self.events),
            verifications: mem::take(&mut self.verifications),
            prefill_done: self.prefill_done,
            outcome,
            began: self.began,
        });
    }
}

impl Drop for Recorder {
    /// A listener dropped before its generation finished reports it as failed, so the test fails at once.
    fn drop(&mut self) {
        if let Some(done) = self.done.take() {
            done.send(Recording {
                tokens: mem::take(&mut self.tokens),
                token_times: mem::take(&mut self.token_times),
                events: mem::take(&mut self.events),
                verifications: mem::take(&mut self.verifications),
                prefill_done: self.prefill_done,
                outcome: dropped_outcome(),
                began: self.began,
            });
        }
    }
}

fn dropped_outcome() -> GenerationOutcome {
    GenerationOutcome {
        reason: FinishReason::Failed("the listener was dropped before the generation finished".to_string()),
        prompt_tokens: 0,
        generated: 0,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: 0,
    }
}

/// Runs a greedy generation and waits for its listener's hand-off.
fn generate(runtime: &EngineRuntime, prompt: &[u32], max_tokens: u32, stop_tokens: &[u32]) -> Recording {
    generate_sampled(runtime, prompt, max_tokens, stop_tokens, SamplingConfig::greedy(0))
}

/// Runs a generation with `sampling` and waits for its listener's hand-off.
fn generate_sampled(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    stop_tokens: &[u32],
    sampling: SamplingConfig,
) -> Recording {
    submit(
        runtime,
        prompt,
        max_tokens,
        stop_tokens,
        Speculation::Off,
        sampling,
        None,
    )
    .expect("the request is admitted")
    .wait(WAIT)
    .expect("the generation reports")
}

/// Starts a generation and returns the hand-off its listener reports on, or why it was refused. With `cancel`, the
/// request is cancelled by its own listener after that many tokens.
fn submit(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    stop_tokens: &[u32],
    speculation: Speculation,
    sampling: SamplingConfig,
    cancel: Option<usize>,
) -> Result<Arc<Handoff<Recording>>, AdmissionError> {
    submit_with(
        runtime,
        prompt,
        max_tokens,
        stop_tokens,
        speculation,
        sampling,
        cancel,
        None,
        None,
    )
}

/// [`submit`], with `in_pass` the engine and the number of batched passes after which a verification of the request
/// cancels it, and with `hold` the gate the request's first token waits at.
#[allow(
    clippy::too_many_arguments,
    reason = "the arguments of a request, as the test helpers pass them"
)]
fn submit_with(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    stop_tokens: &[u32],
    speculation: Speculation,
    sampling: SamplingConfig,
    cancel: Option<usize>,
    in_pass: Option<(Weak<EngineRuntime>, u64)>,
    hold: Option<Arc<Gate>>,
) -> Result<Arc<Handoff<Recording>>, AdmissionError> {
    let done = Handoff::new();
    let handle = CancelHandle::default();
    let began = Instant::now();
    runtime.generate_cancellable(
        GenerationRequest {
            prompt: prompt.to_vec(),
            max_tokens,
            stop_tokens: stop_tokens.to_vec(),
            speculation,
            sampling,
            constraint: None,
            listener: Box::new(Recorder {
                tokens: Vec::new(),
                token_times: Vec::new(),
                events: Vec::new(),
                verifications: Vec::new(),
                prefill_done: None,
                began,
                done: Some(Arc::clone(&done)),
                cancel_after: cancel.map(|after| (handle.clone(), after)),
                cancel_in_pass: in_pass.map(|(runtime, passes)| (handle.clone(), runtime, passes)),
                hold,
            }),
        },
        handle,
    )?;
    Ok(done)
}

fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
}

/// The rows of the sequence's caches after a generation: committed rows, quanta in flight, selections leased.
fn sequence_state(runtime: &EngineRuntime) -> (u64, usize, usize) {
    runtime
        .inspect_sequence(|sequence| {
            (
                sequence.kv.committed(),
                sequence.in_flight(),
                sequence.selections.leased(),
            )
        })
        .expect("the generation gave the sequence back")
}

#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn greedy_tokens_repeat_on_a_reset_sequence_and_replay_the_graphs() {
    let Some(machine) = machine() else { return };
    let eos = tokenizer(&machine.artifact).eos_ids().to_vec();
    let (_card, runtime) = rig::resident(&machine);
    let reference = reference_on(&runtime);

    // Twice on one engine: the second request resets the sequence and replays the graphs the first recorded.
    for round in 0..2 {
        let recording = generate(&runtime, &reference.prompt, 128, &eos);
        assert_eq!(recording.outcome.reason, FinishReason::Length, "round {round}");
        assert_eq!(recording.outcome.prompt_tokens, reference.prompt.len());
        assert_eq!(recording.outcome.generated, 128);
        assert_eq!(
            recording.tokens, reference.generated,
            "round {round}: the greedy tokens repeat"
        );
        let decodes: Vec<&QuantumEvent> = recording
            .events
            .iter()
            .filter(|event| event.kind == QuantumKind::Decode)
            .collect();
        assert_eq!(decodes.len(), 127, "one decode quantum per token after the first");
        assert_eq!(
            recording
                .events
                .iter()
                .filter(|event| event.kind == QuantumKind::Prefill)
                .count(),
            1
        );
        let replayed = decodes.iter().filter(|event| event.replayed).count();
        assert!(replayed >= 100, "the decode quanta replay graphs, saw {replayed}");
        // The sequence holds the prompt and the 127 rows decoded; the last token was selected, not fed.
        assert_eq!(
            sequence_state(&runtime),
            (reference.prompt.len() as u64 + 127, 0, 0),
            "committed rows, quanta in flight, selections leased"
        );
        let first = recording.token_times[0];
        let last = *recording.token_times.last().unwrap();
        println!(
            "round {round}: {} prompt tokens, prefill {:.1} ms, first token {:.1} ms after the request, then {:.1} tok/s \
             over {} tokens ({} decode quanta replayed, {} recorded)",
            reference.prompt.len(),
            micros(recording.prefill_done.unwrap() - recording.began) / 1e3,
            micros(first - recording.began) / 1e3,
            (recording.tokens.len() - 1) as f64 / (last - first).as_secs_f64(),
            recording.tokens.len(),
            decodes.iter().filter(|event| event.replayed).count(),
            decodes.iter().filter(|event| event.recorded).count(),
        );
    }
}

#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn a_stop_token_ends_the_generation_and_leaves_no_overshoot_in_the_sequence() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = rig::resident(&machine);
    let reference = reference_on(&runtime);
    let prompt_rows = reference.prompt.len() as u64;

    // The token selected sixth ends the generation when it is a stop token: the quantum that already
    // follows it (it feeds the stop token) runs to its end, and its row never reaches the cache.
    let stop = reference.generated[5];
    assert!(
        !reference.generated[..5].contains(&stop),
        "the sixth token is the first of its kind"
    );
    let recording = generate(&runtime, &reference.prompt, 128, &[stop]);
    assert_eq!(recording.outcome.reason, FinishReason::Stop);
    assert_eq!(recording.tokens, reference.generated[..6]);
    assert_eq!(sequence_state(&runtime), (prompt_rows + 5, 0, 0));

    // A request for no tokens prefills the prompt and ends.
    let recording = generate(&runtime, &reference.prompt, 0, &[]);
    assert_eq!(recording.outcome.reason, FinishReason::Length);
    assert!(recording.tokens.is_empty());
    assert!(recording.prefill_done.is_some());
    assert_eq!(sequence_state(&runtime), (prompt_rows, 0, 0));

    // One token comes from the prompt alone.
    let recording = generate(&runtime, &reference.prompt, 1, &[]);
    assert_eq!(recording.tokens, reference.generated[..1]);
    assert_eq!(sequence_state(&runtime), (prompt_rows, 0, 0));

    // The engine's sequence takes one request at a time, and refuses what cannot run.
    let nothing = |prompt: Vec<u32>| {
        runtime.generate(GenerationRequest {
            prompt,
            max_tokens: 1,
            stop_tokens: Vec::new(),
            speculation: Speculation::Off,
            sampling: SamplingConfig::greedy(0),
            constraint: None,
            listener: Box::new(Recorder {
                tokens: Vec::new(),
                token_times: Vec::new(),
                events: Vec::new(),
                verifications: Vec::new(),
                prefill_done: None,
                began: Instant::now(),
                done: None,
                cancel_after: None,
                cancel_in_pass: None,
                hold: None,
            }),
        })
    };
    assert_eq!(nothing(Vec::new()), Err(AdmissionError::EmptyPrompt));
    assert!(matches!(
        nothing(vec![u32::MAX]),
        Err(AdmissionError::TokenOutsideVocabulary { .. })
    ));
    assert!(matches!(
        nothing(vec![1; 5000]),
        Err(AdmissionError::PromptTooLong { capacity: 4096, .. })
    ));
}

/// A request that wants more than the context holds ends with the reason that says so, with one token from the prompt
/// and one from each row decoded after it; a prompt that fills the context gives its one token and stops. The prompts
/// run to within a few rows of the context's end, so the decode up to it is short.
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn context_end_stops_cleanly() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = rig::resident(&machine);
    let reference = reference_on(&runtime);
    let capacity = u64::from(rig::CONTEXT);
    assert_eq!(runtime.plan().max_context_tokens as u64, capacity);
    let prompt_of = |length: usize| -> Vec<u32> { reference.prompt.iter().copied().cycle().take(length).collect() };

    let near = prompt_of(capacity as usize - 40);
    let recording = generate(&runtime, &near, 100_000, &[]);
    assert_eq!(recording.outcome.reason, FinishReason::ContextFull);
    assert_eq!(recording.tokens.len() as u64, capacity - near.len() as u64 + 1);
    assert_eq!(sequence_state(&runtime), (capacity, 0, 0));

    let full = prompt_of(capacity as usize);
    let recording = generate(&runtime, &full, 10, &[]);
    assert_eq!(recording.outcome.reason, FinishReason::ContextFull);
    assert_eq!(recording.tokens.len(), 1);
    assert_eq!(sequence_state(&runtime), (capacity, 0, 0));

    // And the engine still serves: the reference prompt, from a reset sequence.
    let recording = generate(&runtime, &reference.prompt, 128, &[]);
    assert_eq!(recording.tokens, reference.generated);
}

/// A sampled configuration: temperature 1, the given `top_k`, no nucleus cut, and the seed.
fn sampled(top_k: u32, seed: u64) -> SamplingConfig {
    SamplingConfig::new(1.0, top_k, 1.0, seed, false).unwrap()
}

#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn sampled_requests_select_on_the_host_and_agree_with_greedy_at_top_k_one() {
    let Some(machine) = machine() else { return };
    let tokens = 32;
    let (_card, runtime) = rig::resident(&machine);
    let reference = reference_on(&runtime);
    let expected = &reference.generated[..tokens as usize];

    // Temperature 0 is greedy: the device selects, no row is copied.
    let zero = SamplingConfig::new(0.0, 0, 1.0, 5, false).unwrap();
    let greedy_path = generate_sampled(&runtime, &reference.prompt, tokens, &[], zero);
    assert_eq!(greedy_path.outcome.reason, FinishReason::Length);
    assert_eq!(greedy_path.tokens, expected, "temperature 0 equals greedy");

    // Top-k 1 samples on the host and must choose the greedy token every time.
    let top_one = generate_sampled(&runtime, &reference.prompt, tokens, &[], sampled(1, 11));
    assert_eq!(top_one.outcome.reason, FinishReason::Length);
    assert_eq!(top_one.tokens, expected, "top-k 1 equals greedy token for token");
    assert_eq!(top_one.outcome.generated, tokens as usize);
    let (_, in_flight, leased) = sequence_state(&runtime);
    assert_eq!((in_flight, leased), (0, 0), "nothing left in flight or leased");

    // The same seed gives the same tokens; a different seed is allowed to differ.
    let first = generate_sampled(&runtime, &reference.prompt, tokens, &[], sampled(40, 21));
    let second = generate_sampled(&runtime, &reference.prompt, tokens, &[], sampled(40, 21));
    assert_eq!(first.outcome.reason, FinishReason::Length);
    assert_eq!(first.tokens.len(), tokens as usize);
    assert_eq!(first.tokens, second.tokens, "the same seed gives the same output");
    let other = generate_sampled(&runtime, &reference.prompt, tokens, &[], sampled(40, 22));
    assert_eq!(other.tokens.len(), tokens as usize);
    println!("seeds 21 and 22 differ: {}", other.tokens != first.tokens);

    let leased = runtime
        .inspect_sequence(|sequence| sequence.row_readbacks.leased())
        .expect("the generation gave the sequence back");
    assert_eq!(leased, 0, "no row left leased");
}

/// Collects the logits rows of a teacher-forced run.
struct Rows {
    rows: Vec<Vec<u8>>,
    done: Option<Arc<Handoff<Vec<Vec<u8>>>>>,
}

impl LogitsSink for Rows {
    fn row(&mut self, step: usize, _forced: u32, logits: &[u8]) {
        assert_eq!(step, self.rows.len(), "the rows arrive in order");
        self.rows.push(logits.to_vec());
    }

    fn finished(&mut self, _outcome: GenerationOutcome) {
        let done = self.done.take().expect("a run finishes once");
        done.send(mem::take(&mut self.rows));
    }
}

/// The logits row that predicts each of `forced` after `prompt`.
fn forced_rows(runtime: &EngineRuntime, prompt: &[u32], forced: &[u32]) -> Vec<Vec<u8>> {
    let done = Handoff::new();
    runtime
        .teacher_forced(
            prompt.to_vec(),
            forced.to_vec(),
            Box::new(Rows {
                rows: Vec::new(),
                done: Some(Arc::clone(&done)),
            }),
        )
        .expect("the run is admitted");
    done.wait(WAIT).expect("the run reports")
}

/// The position of each sampled token is the length of what precedes it: the prompt's for the first, one more for
/// each after it. Checked with a configuration in which the position changes the token (a flattened distribution, not top-k 1):
/// each token the engine sampled is the one a fresh sampler draws from the same row at that position, and not the one
/// it draws at the next, over a prompt of one chunk and of several (the engine's chunk is `common::PREFILL_CHUNK`).
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn sampled_tokens_are_drawn_at_the_position_they_follow() {
    let Some(machine) = machine() else { return };
    let reference = Greedy {
        prompt: CHAT_PROMPT.to_vec(),
        generated: Vec::new(),
    };
    let config = SamplingConfig::new(50.0, 40, 1.0, 77, false).unwrap();
    let tokens = 24;
    let (_card, runtime) = rig::resident(&machine);
    // One chunk, two chunks and three.
    let prompts = [
        reference.prompt.clone(),
        reference.prompt.iter().copied().cycle().take(700).collect::<Vec<u32>>(),
        reference
            .prompt
            .iter()
            .copied()
            .cycle()
            .take(1100)
            .collect::<Vec<u32>>(),
    ];
    for prompt in prompts {
        let recording = generate_sampled(&runtime, &prompt, tokens, &[], config);
        assert_eq!(recording.tokens.len(), tokens as usize);
        let rows = forced_rows(&runtime, &prompt, &recording.tokens);
        assert_eq!(rows.len(), tokens as usize);
        let vocabulary = rows[0].len() / 2;
        let mut sampler = TokenSampler::new(config, vocabulary).unwrap();
        let mut shifted_differs = false;
        for (index, row) in rows.iter().enumerate() {
            let position = (prompt.len() + index) as u64;
            let chosen = sampler.select_bf16(row, position, None).unwrap();
            assert_eq!(
                chosen,
                recording.tokens[index],
                "token {index} of a {}-token prompt is drawn at position {position}",
                prompt.len()
            );
            shifted_differs |= sampler.select_bf16(row, position + 1, None).unwrap() != chosen;
        }
        assert!(shifted_differs, "the position matters in this configuration");
    }
}

/// A stop token as the first sampled token ends the request after reporting it, as for a greedy request; a budget of
/// one ends it after one token; neither leaves a quantum in flight or a row leased.
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn a_sampled_first_token_can_be_the_stop_token_or_the_whole_budget() {
    let Some(machine) = machine() else { return };
    let reference = Greedy {
        prompt: CHAT_PROMPT.to_vec(),
        generated: Vec::new(),
    };
    let config = SamplingConfig::new(50.0, 40, 1.0, 5, false).unwrap();
    let (_card, runtime) = rig::resident(&machine);
    let full = generate_sampled(&runtime, &reference.prompt, 8, &[], config);
    assert_eq!(full.tokens.len(), 8);
    let first = full.tokens[0];

    let one = generate_sampled(&runtime, &reference.prompt, 1, &[], config);
    assert_eq!(one.outcome.reason, FinishReason::Length);
    assert_eq!(one.tokens, [first], "a budget of one is the first token");
    assert_eq!(sequence_state(&runtime), (reference.prompt.len() as u64, 0, 0));

    let stopped = generate_sampled(&runtime, &reference.prompt, 8, &[first], config);
    assert_eq!(stopped.outcome.reason, FinishReason::Stop);
    assert_eq!(stopped.tokens, [first], "the stop token is reported, and is the last");
    assert_eq!(stopped.outcome.generated, 1);
    let leased = runtime
        .inspect_sequence(|sequence| sequence.row_readbacks.leased())
        .expect("the generation gave the sequence back");
    assert_eq!(leased, 0);

    // The same stop token, when it is a later token, ends the run there.
    let later = full.tokens[3];
    if !full.tokens[..3].contains(&later) {
        let stopped = generate_sampled(&runtime, &reference.prompt, 8, &[later], config);
        assert_eq!(stopped.outcome.reason, FinishReason::Stop);
        assert_eq!(stopped.tokens, full.tokens[..4]);
    }
}

/// Four requests at once on four sequences: each produces the tokens it produces alone.
const SEQUENCES: usize = rig::SEQUENCES;
const CONCURRENT_TOKENS: u32 = 48;
/// The tokens each request of the staged and disk-tier runs generates: the disk tier decodes at about 10 tokens a second.
const STAGED_TOKENS: u32 = 16;
const CONCURRENT_PROMPTS: [&str; SEQUENCES] = [
    "The capital of France is",
    "Write a short poem about the sea and the lighthouse keeper.",
    "List the planets of the solar system, from the sun outward, with one fact about each of them.",
    "Explain in a few sentences how a heat pump moves thermal energy from a cold source to a warm sink.",
];

/// The tokens of a recording per second, from its first token to its last.
fn decode_rate(recording: &Recording) -> f64 {
    let (Some(first), Some(last)) = (recording.token_times.first(), recording.token_times.last()) else {
        return 0.0;
    };
    (recording.tokens.len() - 1) as f64 / last.duration_since(*first).as_secs_f64().max(1e-9)
}

/// Starts every prompt at once and waits for all of them, with `cancel` and the sampling of each.
fn together(
    runtime: &EngineRuntime,
    prompts: &[Vec<u32>],
    speculation: Speculation,
    sampling: &[SamplingConfig],
    cancel: &[Option<usize>],
) -> (Vec<Recording>, Duration) {
    together_with(runtime, prompts, speculation, sampling, cancel, None)
}

/// [`together`], and with `in_pass` the request (by index) a verification of which cancels it once the engine has run
/// that many batched passes more than it had.
fn together_with(
    runtime: &EngineRuntime,
    prompts: &[Vec<u32>],
    speculation: Speculation,
    sampling: &[SamplingConfig],
    cancel: &[Option<usize>],
    in_pass: Option<(usize, &Arc<EngineRuntime>, u64)>,
) -> (Vec<Recording>, Duration) {
    let (recordings, _, wall) = together_some(
        runtime,
        prompts,
        speculation,
        sampling,
        cancel,
        in_pass,
        CONCURRENT_TOKENS,
    );
    (recordings, wall)
}

/// [`together_with`] for the requests of a test, each for `tokens` tokens; the engine's other sequences, if it has any,
/// run requests of their own: the greedy decode of `prompts[0]` with the same speculation, whose recordings come
/// second.
///
/// Every request waits at its first token for the gate, which the test opens once all are admitted (or drops, when it
/// fails first): while it is shut every sequence of the engine is running a generation, so the request one more than
/// the sequences is refused, whatever the speed of the engine, and the requests are in flight together.
fn together_some(
    runtime: &EngineRuntime,
    prompts: &[Vec<u32>],
    speculation: Speculation,
    sampling: &[SamplingConfig],
    cancel: &[Option<usize>],
    in_pass: Option<(usize, &Arc<EngineRuntime>, u64)>,
    tokens: u32,
) -> (Vec<Recording>, Vec<Recording>, Duration) {
    let gate = Arc::new(Gate::default());
    // A test that fails before it opens the gate still lets the held requests go.
    let _opening = Opening(Arc::clone(&gate));
    let held = |prompt: &[u32], sampling: SamplingConfig, cancel: Option<usize>, in_pass| {
        submit_with(
            runtime,
            prompt,
            tokens,
            &[],
            speculation,
            sampling,
            cancel,
            in_pass,
            Some(Arc::clone(&gate)),
        )
        .expect("a sequence is idle for the request")
    };
    let running: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(index, prompt)| {
            held(
                prompt,
                sampling[index],
                cancel[index],
                in_pass
                    .filter(|(victim, _, _)| *victim == index)
                    .map(|(_, engine, passes)| (Arc::downgrade(engine), passes)),
            )
        })
        .collect();
    // The rest of the engine's sequences hold requests of their own, so that every sequence runs a generation and one
    // more request is refused, and only that one.
    let fillers: Vec<_> = (prompts.len()..runtime.sequences())
        .map(|_| held(&prompts[0], SamplingConfig::greedy(0), None, None))
        .collect();
    let refused = submit(
        runtime,
        &prompts[0],
        tokens,
        &[],
        Speculation::Off,
        SamplingConfig::greedy(0),
        None,
    );
    assert_eq!(
        refused.err(),
        Some(AdmissionError::Busy),
        "a request beyond the sequences finds every one running"
    );
    let began = Instant::now();
    gate.open();
    let recordings = running
        .into_iter()
        .map(|done| done.wait(WAIT).expect("the generation reports"))
        .collect();
    let wall = began.elapsed();
    let fillers = fillers
        .into_iter()
        .map(|filler| filler.wait(WAIT).expect("the generation reports"))
        .collect();
    (recordings, fillers, wall)
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn concurrent_sequences_match_alone() {
    let Some(machine) = machine() else { return };
    let tokenizer = tokenizer(&machine.artifact);
    let prompts: Vec<Vec<u32>> = CONCURRENT_PROMPTS
        .iter()
        .map(|text| tokenizer.encode_with_model_special_tokens(text).unwrap())
        .collect();
    let (_card, runtime) = rig::resident(&machine);
    // The count is the plan's, from the device budget: at least the four the requests need, each with an owner.
    let held = runtime.sequences();
    assert_eq!(runtime.plan().sequences, held, "every sequence has an owner");
    assert!(held >= SEQUENCES, "the plan resolved {held} sequences");
    // The lanes' rings hold the quanta of every sequence the engine runs.
    let (ring, lane_bytes) = runtime.lane_rings_for_tests();
    assert!(
        ring >= stage_ring_for(held),
        "the rings of {ring} events do not hold {held} sequences"
    );
    println!("LANES automatic: {held} sequences, rings of {ring} events, {lane_bytes} device bytes");
    let greedy = [SamplingConfig::greedy(0); SEQUENCES];
    // The published sampling settings, one seed for each request.
    let published = |seed: u64| SamplingConfig::new(1.0, 20, 0.95, seed, false).unwrap();
    let seeded: Vec<SamplingConfig> = (0..SEQUENCES).map(|index| published(7 + index as u64)).collect();

    let modes: [(&str, Speculation, &[SamplingConfig]); 4] = [
        ("greedy", Speculation::Off, &greedy),
        ("sampled", Speculation::Off, &seeded),
        ("greedy+speculation", Speculation::Artifact, &greedy),
        ("sampled+speculation", Speculation::Artifact, &seeded),
    ];
    let mut alone_greedy = Vec::new();
    let mut alone_speculative = Vec::new();
    let mut alone_sampled = Vec::new();
    for (name, speculation, sampling) in modes {
        let speculation = if speculation == Speculation::Artifact && runtime.plan().draft_depth == 0 {
            println!("{name}: skipped, the artifact has no draft layer");
            continue;
        } else {
            speculation
        };
        // Each request alone, in turn.
        let alone: Vec<Recording> = prompts
            .iter()
            .zip(sampling)
            .map(|(prompt, sampling)| {
                submit(&runtime, prompt, CONCURRENT_TOKENS, &[], speculation, *sampling, None)
                    .expect("the request is admitted")
                    .wait(WAIT)
                    .expect("the generation reports")
            })
            .collect();
        // A round that is not measured: it records the graphs of the sequences that have not run yet.
        let _ = together(&runtime, &prompts, speculation, sampling, &[None; SEQUENCES]);
        let before = runtime.pass_statistics();
        let (both, wall) = together(&runtime, &prompts, speculation, sampling, &[None; SEQUENCES]);
        let passes = runtime.pass_statistics();
        if speculation == Speculation::Artifact {
            // The verifications of concurrent requests ran as shared passes.
            let (ran, held, batched) = (
                passes.passes - before.passes,
                passes.segments - before.segments,
                passes.batched - before.batched,
            );
            println!("PASSES {name}: {ran} passes held {held} verifications, {batched} batched passes");
            assert!(batched > 0, "{name}: no verification was batched");
            assert!(held > ran, "{name}: every pass held one verification");
        }
        for (index, (alone, both)) in alone.iter().zip(&both).enumerate() {
            assert_eq!(both.outcome.reason, FinishReason::Length, "{name}: request {index}");
            assert_eq!(
                alone.tokens.len(),
                CONCURRENT_TOKENS as usize,
                "{name}: request {index} alone"
            );
            assert_eq!(
                both.tokens, alone.tokens,
                "{name}: request {index} changed when run together"
            );
        }
        let alone_rate = alone.iter().map(decode_rate).sum::<f64>() / SEQUENCES as f64;
        let each_rate = both.iter().map(decode_rate).sum::<f64>() / SEQUENCES as f64;
        let all_tokens = both.iter().map(|r| r.tokens.len()).sum::<usize>() as f64;
        println!(
            "CONCURRENT {name}: alone {alone_rate:.1} tok/s each; together {each_rate:.1} tok/s each, {:.1} tok/s in all \
             ({:.0} ms for {all_tokens} tokens)",
            all_tokens / wall.as_secs_f64(),
            wall.as_secs_f64() * 1e3
        );
        if name == "greedy" {
            alone_greedy = alone;
        } else if name == "greedy+speculation" {
            alone_speculative = alone;
        } else if name == "sampled" {
            alone_sampled = alone;
        } else if name == "sampled+speculation" {
            // Speculation changes no sampled token, and the verifications accepted drafts, some of them in part.
            for (index, (plain, speculative)) in alone_sampled.iter().zip(&alone).enumerate() {
                assert_eq!(
                    plain.tokens, speculative.tokens,
                    "request {index}: speculation changed the sampled tokens"
                );
            }
            let verifications = || alone.iter().flat_map(|recording| &recording.verifications);
            assert!(
                verifications().any(|v| v.accepted > 0),
                "no sampled verification accepted a draft"
            );
            assert!(
                verifications().any(|v| v.accepted > 0 && v.accepted < v.drafted),
                "no sampled verification was partially rejected"
            );
            // The seed is used.
            let other = submit(
                &runtime,
                &prompts[0],
                CONCURRENT_TOKENS,
                &[],
                speculation,
                published(99),
                None,
            )
            .expect("the request is admitted")
            .wait(WAIT)
            .expect("the generation reports");
            assert_ne!(other.tokens, alone[0].tokens, "another seed gave the same tokens");
        }
    }

    // One of the four is cancelled mid-decode: the others' tokens stay what they are alone.
    let cancelled_at = 12;
    let (cancelled, _) = together(
        &runtime,
        &prompts,
        Speculation::Off,
        &greedy,
        &[None, Some(cancelled_at), None, None],
    );
    assert_eq!(cancelled[1].outcome.reason, FinishReason::Cancelled);
    assert!(
        cancelled[1].tokens.len() >= cancelled_at && cancelled[1].tokens.len() < CONCURRENT_TOKENS as usize,
        "the cancelled request stopped mid-decode, after {} tokens",
        cancelled[1].tokens.len()
    );
    assert_eq!(cancelled[1].tokens, alone_greedy[1].tokens[..cancelled[1].tokens.len()]);
    for index in [0, 2, 3] {
        assert_eq!(cancelled[index].outcome.reason, FinishReason::Length, "request {index}");
        assert_eq!(
            cancelled[index].tokens, alone_greedy[index].tokens,
            "request {index} next to a cancel"
        );
    }

    // The same with speculation on: the cancelled member leaves its pass, and the others' verifications go on batched.
    if !alone_speculative.is_empty() {
        let before = runtime.pass_statistics();
        // The request is cancelled by the retirement of a verification of one of its batched passes, once three more
        // batched passes have run: its next step is offered to a pass with the others' and stops there.
        let (cancelled, _) = together_with(
            &runtime,
            &prompts,
            Speculation::Artifact,
            &greedy,
            &[None; SEQUENCES],
            Some((1, &runtime, before.batched + 3)),
        );
        assert_eq!(cancelled[1].outcome.reason, FinishReason::Cancelled);
        assert!(
            cancelled[1].tokens.len() < CONCURRENT_TOKENS as usize,
            "the cancelled request stopped mid-decode"
        );
        assert_eq!(
            cancelled[1].tokens,
            alone_speculative[1].tokens[..cancelled[1].tokens.len()]
        );
        for index in [0, 2, 3] {
            assert_eq!(cancelled[index].outcome.reason, FinishReason::Length, "request {index}");
            assert_eq!(
                cancelled[index].tokens, alone_speculative[index].tokens,
                "speculative request {index} next to a cancel"
            );
        }
        assert!(runtime.pass_statistics().batched > before.batched);
    }

    // One request fails (its owner panics at the third admission, the hook that takes whichever request first has
    // three, one of the four or of the engine's other sequences): that one ends with the failure after a prefix of
    // what it generates alone, and the tokens of every other stay what they are alone.
    runtime.panic_after_admissions_for_tests(3);
    let (failed, others, _) = together_some(
        &runtime,
        &prompts,
        Speculation::Off,
        &greedy,
        &[None; SEQUENCES],
        None,
        CONCURRENT_TOKENS,
    );
    let judged: Vec<(&Recording, &Recording)> = failed
        .iter()
        .zip(&alone_greedy)
        .chain(others.iter().map(|other| (other, &alone_greedy[0])))
        .collect();
    let victims: Vec<usize> = (0..judged.len())
        .filter(|&index| matches!(judged[index].0.outcome.reason, FinishReason::Failed(_)))
        .collect();
    assert_eq!(victims.len(), 1, "exactly one request fails, ended with {victims:?}");
    for (index, (recording, alone)) in judged.iter().enumerate() {
        match &recording.outcome.reason {
            FinishReason::Failed(why) => {
                assert!(why.contains("panicked"), "{why}");
                assert!(recording.tokens.len() < alone.tokens.len());
                assert_eq!(recording.tokens, alone.tokens[..recording.tokens.len()]);
            }
            other => {
                assert_eq!(*other, FinishReason::Length, "request {index} next to a failure");
                assert_eq!(recording.tokens, alone.tokens, "request {index} next to a failure");
            }
        }
    }

    // Every sequence went back to the pool: all are idle, and each is clean: no quantum in flight, no selection leased,
    // no row readback leased.
    for index in 0..runtime.sequences() {
        let state = runtime
            .inspect_sequence_at(index, |sequence| {
                (
                    sequence.in_flight(),
                    sequence.selections.leased(),
                    sequence.row_readbacks.leased(),
                )
            })
            .expect("the sequence is idle");
        assert_eq!(
            state,
            (0, 0, 0),
            "sequence {index} holds no quantum, selection or readback"
        );
    }
    let (after, _) = together(&runtime, &prompts, Speculation::Off, &greedy, &[None; SEQUENCES]);
    for (index, recording) in after.iter().enumerate() {
        assert_eq!(
            recording.tokens, alone_greedy[index].tokens,
            "request {index} after the failure"
        );
    }
}

/// Two plain decodes are in flight together: the request that started first, with a budget that runs to the end of the
/// context, is ended by the second one's fourth token. Run one after the other, the first would end at its budget with
/// `Length`; the cancel from the second request's tokens can only reach it while it is still decoding.
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn plain_decodes_of_two_requests_run_in_flight_together() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = rig::resident(&machine);
    let prompt = CHAT_PROMPT.to_vec();
    let budget = rig::CONTEXT - prompt.len() as u32 - 8;

    let cancel_first = CancelHandle::default();
    let (first, watcher) = rig::Watcher::request(prompt.clone(), budget, 1);
    runtime
        .generate_cancellable(first, cancel_first.clone())
        .expect("the first request is admitted");
    watcher
        .reported
        .wait(WAIT)
        .expect("the first request never reported its first token");

    // The second request cancels the first at its fourth token.
    let second = submit_cancelling(&runtime, &prompt, 8, &cancel_first, 4);
    let second = second.wait(WAIT).expect("the second request never ended");
    let first = watcher
        .done
        .wait(WAIT)
        .expect("the first request never ended after the cancel");
    assert_eq!(
        second.outcome.reason,
        FinishReason::Length,
        "the second request ran its budget"
    );
    assert_eq!(
        first.reason,
        FinishReason::Cancelled,
        "the first request ended at its budget before the second one's fourth token"
    );
    assert!(first.generated < budget as usize, "the cancel cut the first request");
}

/// A greedy request of `max_tokens` tokens that cancels `target` when it has reported `after` tokens.
fn submit_cancelling(
    runtime: &EngineRuntime,
    prompt: &[u32],
    max_tokens: u32,
    target: &CancelHandle,
    after: usize,
) -> Arc<Handoff<Recording>> {
    let done = Handoff::new();
    runtime
        .generate(GenerationRequest {
            prompt: prompt.to_vec(),
            max_tokens,
            stop_tokens: Vec::new(),
            speculation: Speculation::Off,
            sampling: SamplingConfig::greedy(0),
            constraint: None,
            listener: Box::new(Recorder {
                tokens: Vec::new(),
                token_times: Vec::new(),
                events: Vec::new(),
                verifications: Vec::new(),
                prefill_done: None,
                began: Instant::now(),
                done: Some(Arc::clone(&done)),
                cancel_after: Some((target.clone(), after)),
                cancel_in_pass: None,
                hold: None,
            }),
        })
        .expect("the second request is admitted");
    done
}

/// The prompt and the tokens a resident engine selects after it: what a run with weights in the file must also give.
fn resident_reference(machine: &Machine) -> &'static Greedy {
    if let Some(reference) = RESIDENT.get() {
        return reference;
    }
    let (_card, runtime) = rig::resident(machine);
    reference_on(&runtime)
}

/// The reference of the process, generated once on the first resident engine that asks: each caller goes on to start
/// its own engine or to use this one, so a repeat would cost a reload or a generation.
static RESIDENT: OnceLock<Greedy> = OnceLock::new();

/// The process's reference, generated on `runtime` when no test has yet.
fn reference_on(runtime: &EngineRuntime) -> &'static Greedy {
    RESIDENT.get_or_init(|| greedy_reference(runtime))
}

/// The logits rows of 64 teacher-forced steps with part of the weights read from the artifact file through the window
/// are those of the resident engine, byte for byte: what is read from disk is what the host would have held.
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn disk_backed_weights_compute_what_host_backed_ones_do() {
    let Some(machine) = machine() else { return };
    let reference = resident_reference(&machine);
    let forced = &reference.generated[..64];
    let resident = {
        let (_card, runtime) = rig::resident(&machine);
        forced_rows(&runtime, &reference.prompt, forced)
    };
    let Some((_card, runtime)) = rig::engine(&machine, Kind::Disk) else {
        return;
    };
    let from_disk = forced_rows(&runtime, &reference.prompt, forced);
    assert_eq!(from_disk.len(), resident.len());
    for (step, (disk, host)) in from_disk.iter().zip(&resident).enumerate() {
        assert!(
            disk == host,
            "step {step}: the logits read through the window differ from the resident ones"
        );
    }
}

/// The engine closes with a request admitted and decoding: the shutdown ends within its bound, frees nothing under a
/// read and leaves no handle to the runtime. The request holds the sequence, and the weights are read through the
/// window for each of its quanta, but only a held read (a fake port: `close_completes_only_when_reads_in_flight_end` of
/// the disk reader) proves the close came while one was in flight.
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn closing_the_disk_tier_engine_with_a_request_decoding_ends_and_closes() {
    let Some(machine) = machine() else { return };
    let reference = resident_reference(&machine);
    let Some((mut card, runtime)) = rig::engine(&machine, Kind::Disk) else {
        return;
    };
    let closer = card.take_engine();
    let (request, watcher) = rig::Watcher::request(reference.prompt.clone(), 512, 2);
    runtime.generate(request).expect("the request is admitted");
    watcher
        .reported
        .wait(WAIT)
        .expect("the request decodes before the close");
    let closing = Instant::now();
    closer
        .shutdown_within(runtime, WAIT)
        .expect("the engine closes within its bound");
    println!("the close took {:?}", closing.elapsed());
    let outcome = watcher
        .done
        .take()
        .expect("the listener was told before the close returned");
    assert_eq!(outcome.reason, FinishReason::Cancelled);
    assert!(outcome.generated < 512, "the close cut the generation");
}

/// A request cancelled while the reader has reads for its quanta ends, and the next request on the same engine
/// generates the reference tokens: the cancelled quanta gave their slots back. A slot never given back hangs the
/// next request, which the bounded waits report.
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn cancel_during_a_disk_read_ends_cleanly() {
    let Some(machine) = machine() else { return };
    let reference = resident_reference(&machine);
    let Some((_card, runtime)) = rig::engine(&machine, Kind::Disk) else {
        return;
    };
    for after in [1, 5] {
        let cancelled = submit(
            &runtime,
            &reference.prompt,
            512,
            &[],
            Speculation::Off,
            SamplingConfig::greedy(0),
            Some(after),
        )
        .expect("the request is admitted")
        .wait(Duration::from_secs(5 * 60))
        .expect("the cancelled request never reported: a read or a held slot of a cancelled quantum was never freed");
        assert_eq!(
            cancelled.outcome.reason,
            FinishReason::Cancelled,
            "after {after} tokens"
        );
        assert!(cancelled.tokens.len() < 512);
        let again = submit(
            &runtime,
            &reference.prompt,
            128,
            &[],
            Speculation::Off,
            SamplingConfig::greedy(0),
            None,
        )
        .expect("the next request is admitted")
        .wait(Duration::from_secs(5 * 60))
        .expect("the next request never reported: the cancelled one left a slot held");
        assert_eq!(again.tokens, reference.generated, "after a cancel at {after} tokens");
    }
}

/// On the staged engine, which holds two sequences with projections through the one ring, the greedy tokens of the
/// short prompt are those of the resident engine (and the same on a second request); then each of two requests'
/// tokens (the draft layer on when the artifact has one) are what they are alone, and the cancel of one leaves the
/// other's as they are alone. The waits are bounded. This is the only test on the staged engine, so it ends with the
/// engine's forced close while idle (the close a second stop signal makes in the server), which frees every byte the
/// engine claimed.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn staged_sequences_give_the_resident_tokens_alone_and_together_and_survive_a_cancel_then_close_forced() {
    let Some(machine) = machine() else { return };
    let reference = resident_reference(&machine);
    let Some((mut card, runtime)) = rig::engine(&machine, Kind::Staged) else {
        return;
    };
    let eos = tokenizer(&machine.artifact).eos_ids().to_vec();
    for round in 0..2 {
        let recording = generate(&runtime, &reference.prompt, 128, &eos);
        assert_eq!(recording.outcome.reason, FinishReason::Length, "round {round}");
        assert_eq!(
            recording.tokens, reference.generated,
            "round {round}: the staged greedy tokens are the resident engine's"
        );
        assert_eq!(
            sequence_state(&runtime),
            (reference.prompt.len() as u64 + 127, 0, 0),
            "committed rows, quanta in flight, selections leased"
        );
    }
    concurrent_through(&machine, &runtime);

    let closer = card.take_engine();
    let teardown = runtime.teardown();
    closer
        .shutdown_forced(runtime)
        .expect("an idle engine's forced close frees its memory");
    assert_eq!(
        teardown.leaked_bytes(),
        Some(0),
        "a claim was still held after the forced close"
    );
}

/// Four sequences started together on the disk tier, with their draft layer on, each request's tokens are what they
/// are alone: the reads of the quanta of several sequences are registered in the order the quanta start, and one slot
/// of the window is never the copy of two quanta at once.
#[test]
#[ignore = "needs a GPU, the native library, the RCO artifact and the prompt"]
fn sessions_started_together_on_the_disk_tier_match_running_alone() {
    let Some(machine) = machine() else { return };
    let Some((_card, runtime)) = rig::engine(&machine, Kind::Disk) else {
        return;
    };
    concurrent_through(&machine, &runtime);
}

/// Every sequence of `runtime` (a staged or disk-tier engine) generates alone and then together with the others (the
/// draft layer on when the artifact has one); one of them is cancelled in the second round, and the others' tokens are
/// what they are alone.
fn concurrent_through(machine: &Machine, runtime: &Arc<EngineRuntime>) {
    let tokenizer = tokenizer(&machine.artifact);
    let count = runtime.sequences();
    let prompts: Vec<Vec<u32>> = CONCURRENT_PROMPTS
        .iter()
        .take(count)
        .map(|text| tokenizer.encode_with_model_special_tokens(text).unwrap())
        .collect();
    let greedy = vec![SamplingConfig::greedy(0); count];
    for speculation in [Speculation::Off, Speculation::Artifact] {
        if speculation == Speculation::Artifact && runtime.plan().draft_depth == 0 {
            println!("speculation: skipped, the artifact has no draft layer");
            continue;
        }
        let alone: Vec<Recording> = prompts
            .iter()
            .map(|prompt| {
                submit(runtime, prompt, STAGED_TOKENS, &[], speculation, greedy[0], None)
                    .expect("the request is admitted")
                    .wait(WAIT)
                    .expect("the generation reports")
            })
            .collect();
        let (both, _, _) = together_some(
            runtime,
            &prompts,
            speculation,
            &greedy,
            &vec![None; count],
            None,
            STAGED_TOKENS,
        );
        for (index, (alone, both)) in alone.iter().zip(&both).enumerate() {
            assert_eq!(
                both.outcome.reason,
                FinishReason::Length,
                "{speculation:?}: request {index}"
            );
            assert_eq!(
                alone.tokens.len(),
                STAGED_TOKENS as usize,
                "{speculation:?}: request {index} alone"
            );
            assert_eq!(
                both.tokens, alone.tokens,
                "{speculation:?}: request {index} changed when run together"
            );
        }
        // The first request is cancelled at its fourth token; the others run to their end.
        let mut cancel = vec![None; count];
        cancel[0] = Some(4);
        let (cut, _, _) = together_some(runtime, &prompts, speculation, &greedy, &cancel, None, STAGED_TOKENS);
        assert_eq!(cut[0].outcome.reason, FinishReason::Cancelled, "{speculation:?}");
        assert!(cut[0].tokens.len() >= 4 && cut[0].tokens.len() < STAGED_TOKENS as usize);
        assert_eq!(cut[0].tokens, alone[0].tokens[..cut[0].tokens.len()], "{speculation:?}");
        for index in 1..count {
            assert_eq!(
                cut[index].outcome.reason,
                FinishReason::Length,
                "{speculation:?}: request {index}"
            );
            assert_eq!(
                cut[index].tokens, alone[index].tokens,
                "{speculation:?}: request {index} beside a cancel"
            );
        }
    }
}

/// The rows of a forced run and how it ended.
type ForcedDelivery = (Vec<Vec<u8>>, GenerationOutcome);

/// The rows of a teacher-forced run, kept one by one.
struct ForcedRows {
    rows: Vec<Vec<u8>>,
    done: Option<Arc<Handoff<ForcedDelivery>>>,
}

impl LogitsSink for ForcedRows {
    fn row(&mut self, step: usize, _forced: u32, logits: &[u8]) {
        assert_eq!(step, self.rows.len(), "the rows arrive in order");
        self.rows.push(logits.to_vec());
    }

    fn finished(&mut self, outcome: GenerationOutcome) {
        let done = self.done.take().expect("a run finishes once");
        done.send((mem::take(&mut self.rows), outcome));
    }
}

/// Starts a forced run of `rows` rows per step; the handoff gives its rows and outcome.
fn run_forced(
    runtime: &EngineRuntime,
    prefix: &[u32],
    forced: &[u32],
    rows: usize,
) -> Result<Arc<Handoff<ForcedDelivery>>, AdmissionError> {
    let done = Handoff::new();
    runtime.teacher_forced_rows(
        prefix.to_vec(),
        forced.to_vec(),
        rows,
        Box::new(ForcedRows {
            rows: Vec::new(),
            done: Some(Arc::clone(&done)),
        }),
    )?;
    Ok(done)
}

/// A sink that wants the hidden state.
struct WantsHidden;

impl LogitsSink for WantsHidden {
    fn wants_hidden(&self) -> bool {
        true
    }

    fn row(&mut self, _step: usize, _forced: u32, _logits: &[u8]) {}

    fn finished(&mut self, _outcome: GenerationOutcome) {}
}

/// Teacher-forced steps of 2 rows, of the rows the draft depth asks for (the rows a speculative step verifies) and of
/// the 8 `batching.forced-rows` sizes the sequences for, more than the depth gives: alone and with two sequences at
/// once, they give the rows of the one-row path byte for byte, and the two sequences share passes.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn multi_row_teacher_forcing_matches_the_one_row_path_alone_and_batched() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = rig::resident(&machine);
    let tokenizer = tokenizer(&machine.artifact);
    let document = tokenizer.encode(DOCUMENT).unwrap();
    let (prefix, steps) = (96, 37);
    let first = &document[..prefix];
    let forced_a = &document[prefix..prefix + steps];
    let second = &document[prefix + steps..prefix + steps + prefix];
    let forced_b = &document[2 * prefix + steps..2 * prefix + 2 * steps];

    let one = |prefix: &[u32], forced: &[u32]| {
        let (rows, outcome) = run_forced(&runtime, prefix, forced, 1).unwrap().wait(WAIT).unwrap();
        assert_eq!(outcome.reason, FinishReason::Length);
        rows
    };
    let reference_a = one(first, forced_a);
    let reference_b = one(second, forced_b);
    assert_eq!(reference_a.len(), steps);

    let depth_rows = 1 + runtime.plan().draft_depth;
    let widest = depth_rows.max(rig::FORCED_ROWS as usize);
    assert!(
        depth_rows >= 2 && widest > depth_rows,
        "the setting sizes the sequences for more rows than the depth"
    );
    assert_eq!(runtime.plan().verified_rows() as usize, widest);
    for rows in [2, depth_rows, widest] {
        let (got, outcome) = run_forced(&runtime, first, forced_a, rows).unwrap().wait(WAIT).unwrap();
        assert_eq!(outcome.reason, FinishReason::Length);
        assert_eq!(outcome.generated, steps);
        assert!(got == reference_a, "{rows} rows alone differ from the one-row path");
    }
    // Two sequences at once: their verifications share passes.
    let before = runtime.pass_statistics();
    let a = run_forced(&runtime, first, forced_a, widest).unwrap();
    let b = run_forced(&runtime, second, forced_b, widest).unwrap();
    assert!(
        a.wait(WAIT).unwrap().0 == reference_a,
        "batched run a differs from the one-row path"
    );
    assert!(
        b.wait(WAIT).unwrap().0 == reference_b,
        "batched run b differs from the one-row path"
    );
    let after = runtime.pass_statistics();
    println!(
        "FORCED_ROWS {widest} rows: {} passes, {} batched",
        after.passes - before.passes,
        after.batched - before.batched
    );
    assert!(after.batched > before.batched, "the two runs never shared a pass");

    // More rows than the sequences verify is refused, by name, not run; so is a sink that wants the hidden state.
    match run_forced(&runtime, first, forced_a, widest + 1) {
        Err(AdmissionError::Engine(text)) => assert!(text.contains("verify at most"), "{text}"),
        other => panic!("too many rows were not refused: {:?}", other.err()),
    }
    match runtime.teacher_forced_rows(first.to_vec(), forced_a.to_vec(), 2, Box::new(WantsHidden)) {
        Err(AdmissionError::Engine(text)) => assert!(text.contains("hidden state"), "{text}"),
        other => panic!("a hidden-state sink was not refused: {:?}", other.err()),
    }
    // The sequences are idle again and take the one-row path.
    assert!(one(first, forced_a) == reference_a);
}

/// The hidden rows and the logits rows of a forced run that takes the hidden state.
type HiddenDelivery = (Vec<Vec<u8>>, Vec<Vec<u8>>);

/// A forced run whose sink takes the hidden state: the hidden row and the logits row of every step.
struct HiddenRows {
    hidden: Vec<Vec<u8>>,
    rows: Vec<Vec<u8>>,
    done: Option<Arc<Handoff<HiddenDelivery>>>,
}

impl LogitsSink for HiddenRows {
    fn wants_hidden(&self) -> bool {
        true
    }

    fn hidden(&mut self, step: usize, hidden: &[u8]) {
        assert_eq!(
            step,
            self.hidden.len(),
            "the hidden rows arrive in order, before their logits row"
        );
        self.hidden.push(hidden.to_vec());
    }

    fn row(&mut self, step: usize, _forced: u32, logits: &[u8]) {
        assert_eq!(step, self.rows.len(), "the rows arrive in order");
        assert_eq!(
            self.hidden.len(),
            step + 1,
            "the hidden row came just before its logits row"
        );
        self.rows.push(logits.to_vec());
    }

    fn finished(&mut self, _outcome: GenerationOutcome) {
        let done = self.done.take().expect("a run finishes once");
        done.send((mem::take(&mut self.hidden), mem::take(&mut self.rows)));
    }
}

/// The hidden rows and logits rows of a forced one-row run that takes the hidden state.
fn forced_hidden(runtime: &EngineRuntime, prefix: &[u32], forced: &[u32]) -> Arc<Handoff<HiddenDelivery>> {
    let done = Handoff::new();
    runtime
        .teacher_forced_rows(
            prefix.to_vec(),
            forced.to_vec(),
            1,
            Box::new(HiddenRows {
                hidden: Vec::new(),
                rows: Vec::new(),
                done: Some(Arc::clone(&done)),
            }),
        )
        .expect("the run is admitted");
    done
}

/// A forced step's hidden row and logits row are the same when the run is alone and when another request shares the
/// engine, and its logits rows are those of a run that does not take the hidden state: the quantum copies both rows
/// before the workspace goes to the next sequence.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn forced_hidden_rows_are_the_same_alone_and_beside_another_request() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = rig::resident(&machine);
    let tokenizer = tokenizer(&machine.artifact);
    let document = tokenizer.encode(DOCUMENT).unwrap();
    let (prefix, steps) = (96, 24);
    let first = &document[..prefix];
    let forced = &document[prefix..prefix + steps];

    let (alone_hidden, alone_rows) = forced_hidden(&runtime, first, forced).wait(WAIT).unwrap();
    assert_eq!(alone_hidden.len(), steps);
    assert!(
        alone_hidden.windows(2).all(|pair| pair[0] != pair[1]),
        "each step has its own hidden row"
    );
    let (plain, _) = run_forced(&runtime, first, forced, 1).unwrap().wait(WAIT).unwrap();
    assert!(
        alone_rows == plain,
        "the logits rows differ when the hidden state is taken"
    );

    let other = &document[prefix + steps..prefix + steps + prefix];
    let greedy = submit(
        &runtime,
        other,
        48,
        &[],
        Speculation::Off,
        SamplingConfig::greedy(0),
        None,
    )
    .unwrap();
    let (beside_hidden, beside_rows) = forced_hidden(&runtime, first, forced).wait(WAIT).unwrap();
    greedy.wait(WAIT).unwrap();
    assert!(
        beside_hidden == alone_hidden,
        "the hidden rows differ beside another request"
    );
    assert!(
        beside_rows == alone_rows,
        "the logits rows differ beside another request"
    );
}
