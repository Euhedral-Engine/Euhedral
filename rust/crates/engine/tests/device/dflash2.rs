//! DFlash2 speculative decoding on a GPU. The tests are `#[ignore]`d and run locally (each loads the 16 GB artifact).
//! The artifact comes from `euhedral.qwen.dflash2-artifact` (`EUHEDRAL_TEST_QWEN_DFLASH2_ARTIFACT`), the library from
//! `euhedral.cuda.library`.
//!
//! Two self-comparisons prove the path. The engine's plain greedy decode (`Speculation::Off`) repeats itself on a
//! second request, and the drafted decode (`Speculation::Artifact`) equals the plain one token for token.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::print_stdout,
    reason = "a test reports the histogram and the counts it measured"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O and waiting calls: a test reads files and waits on hand-offs and the device"
)]

use std::mem;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::common;
use crate::cut_invariance::{assert_cut_invariant_on_engine, differ};
use crate::generation::CHAT_PROMPT;
use euhedral_inference_settings::{
    Auto, ByteSize, GdnPromptRecurrence, KvFormat, ModelSettings, Settings, SingleTermMask,
};

use common::Card;
use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, QuantumEvent, Speculation, Verification,
};
use euhedral_inference_engine::stages::QuantumKind;
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_runtime::Handoff;

/// The longest a device test waits for one hand-off; past it the test fails.
const WAIT: Duration = Duration::from_secs(20 * 60);

/// Graphs each captured view keeps.
const CAPTURES: u32 = 8;

/// Tokens each generation asks for.
const GENERATED: u32 = 128;

/// Copies of the chat prompt that make a prompt of several prefill chunks.
const LONG_COPIES: usize = 40;

struct Machine {
    artifact: PathBuf,
    library: PathBuf,
}

fn machine() -> Option<Machine> {
    let library = PathBuf::from(test_support::require_property("euhedral.cuda.library")?);
    let artifact = PathBuf::from(test_support::require_property("euhedral.qwen.dflash2-artifact")?);
    if !artifact.is_file() {
        println!("skipped: euhedral.qwen.dflash2-artifact names no file");
        return None;
    }
    Some(Machine { artifact, library })
}

/// An engine that keeps `captures_per_view` graphs of each captured view (0: every quantum runs stage by stage).
fn start(machine: &Machine, captures_per_view: u32) -> (Card, Arc<EngineRuntime>) {
    start_in(machine, captures_per_view, 4096, Auto::Auto)
}

/// [`start`] for contexts of `max_tokens` over an attention cache of `format`.
fn start_in(
    machine: &Machine,
    captures_per_view: u32,
    max_tokens: u32,
    format: Auto<KvFormat>,
) -> (Card, Arc<EngineRuntime>) {
    common::engine(
        &settings_in(machine, captures_per_view, max_tokens, format),
        &machine.library,
    )
}

fn settings_in(machine: &Machine, captures_per_view: u32, max_tokens: u32, format: Auto<KvFormat>) -> Settings {
    let mut settings = Settings::with_model(ModelSettings {
        artifact: machine.artifact.clone(),
        name: "test".to_string(),
    });
    settings.context.max_tokens = max_tokens;
    settings.context.kv_cache_format = format;
    settings.batching.prefill_chunk_tokens = Auto::Value(common::PREFILL_CHUNK);
    // A prefix cache hit would restore the prompt of the first run into the second.
    settings.prefix_cache.size = ByteSize(0);
    settings.kernels.graphs.captures_per_view = captures_per_view;
    settings
}

struct Recording {
    tokens: Vec<u32>,
    events: Vec<QuantumEvent>,
    verifications: Vec<Verification>,
    outcome: GenerationOutcome,
}

struct Recorder {
    tokens: Vec<u32>,
    events: Vec<QuantumEvent>,
    verifications: Vec<Verification>,
    done: Option<Arc<Handoff<Recording>>>,
}

impl GenerationListener for Recorder {
    fn prefill_done(&mut self, _at: Instant) {}

    fn token(&mut self, id: u32, _at: Instant) {
        self.tokens.push(id);
    }

    fn quantum(&mut self, event: QuantumEvent) {
        self.events.push(event);
    }

    fn verification(&mut self, event: Verification) {
        self.verifications.push(event);
    }

    fn finished(&mut self, outcome: GenerationOutcome) {
        let done = self.done.take().expect("a generation finishes once");
        done.send(Recording {
            tokens: mem::take(&mut self.tokens),
            events: mem::take(&mut self.events),
            verifications: mem::take(&mut self.verifications),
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
                events: mem::take(&mut self.events),
                verifications: mem::take(&mut self.verifications),
                outcome: GenerationOutcome {
                    reason: FinishReason::Failed("the listener was dropped before the generation finished".to_string()),
                    prompt_tokens: 0,
                    generated: 0,
                    elapsed: Duration::ZERO,
                    cached_prompt_tokens: 0,
                },
            });
        }
    }
}

fn generate(runtime: &EngineRuntime, prompt: &[u32], speculation: Speculation) -> Recording {
    let done = Handoff::new();
    let waiting = Arc::clone(&done);
    runtime
        .generate(GenerationRequest {
            prompt: prompt.to_vec(),
            max_tokens: GENERATED,
            stop_tokens: Vec::new(),
            speculation,
            sampling: SamplingConfig::greedy(0),
            constraint: None,
            listener: Box::new(Recorder {
                tokens: Vec::new(),
                events: Vec::new(),
                verifications: Vec::new(),
                done: Some(done),
            }),
        })
        .expect("the request is admitted");
    waiting.wait(WAIT).expect("the generation reports")
}

/// The length of the common prefix of two token lists.
fn match_length(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

/// `accepted[a]` counts verifications that confirmed `a` drafts.
fn histogram(recording: &Recording, depth: usize) -> Vec<u64> {
    let mut counts = vec![0u64; depth + 1];
    for verification in &recording.verifications {
        counts[verification.accepted] += 1;
    }
    counts
}

fn mean_accepted(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    let sum: u64 = counts.iter().enumerate().map(|(accepted, n)| accepted as u64 * n).sum();
    if total == 0 { 0.0 } else { sum as f64 / total as f64 }
}

/// Plain greedy decode repeats on a second request, and the drafted decode equals plain greedy, on the chat prompt (one
/// prefill chunk) and on a prompt of several chunks (the drafter's context follows the intermediate chunks).
#[test]
#[ignore = "needs a GPU, the native library and the DFlash2 artifact"]
fn dflash2_output_equals_greedy() {
    let Some(machine) = machine() else { return };
    let prompt = CHAT_PROMPT.to_vec();
    let (_card, runtime) = start(&machine, CAPTURES);
    let depth = runtime.plan().draft_depth;
    assert!(depth > 0, "the artifact drafts");

    let plain = generate(&runtime, &prompt, Speculation::Off);
    assert_eq!(
        plain.tokens.len(),
        GENERATED as usize,
        "plain greedy generates {GENERATED} tokens"
    );
    let again = generate(&runtime, &prompt, Speculation::Off);
    println!(
        "plain greedy against its repeat: {} of {} tokens match",
        match_length(&again.tokens, &plain.tokens),
        plain.tokens.len()
    );
    assert_eq!(
        again.tokens, plain.tokens,
        "plain greedy decode repeats on a second request"
    );

    let long_prompt: Vec<u32> = prompt
        .iter()
        .copied()
        .cycle()
        .take(prompt.len() * LONG_COPIES)
        .collect();
    let mut graphed = None;
    for (name, prompt) in [("chat prompt", &prompt), ("long prompt", &long_prompt)] {
        let reference = if name == "chat prompt" {
            plain.tokens.clone()
        } else {
            generate(&runtime, prompt, Speculation::Off).tokens
        };
        let drafted = generate(&runtime, prompt, Speculation::Artifact);
        let counts = histogram(&drafted, depth);
        println!(
            "{name} ({} prompt tokens): drafted against plain greedy {} of {} tokens match, {} verifications, accepted \
             {counts:?} (mean {:.2})",
            prompt.len(),
            match_length(&drafted.tokens, &reference),
            reference.len(),
            drafted.verifications.len(),
            mean_accepted(&counts),
        );
        assert_eq!(
            drafted.tokens, reference,
            "{name}: the drafted tokens are greedy decode's (the generation ended with {:?})",
            drafted.outcome.reason
        );
        assert_eq!(drafted.outcome.generated, GENERATED as usize);
        assert!(
            drafted.verifications.len() < drafted.tokens.len(),
            "{name}: the drafter accepts drafts: {} verifications for {} tokens",
            drafted.verifications.len(),
            drafted.tokens.len()
        );
        if name == "chat prompt" {
            graphed = Some(drafted);
        }
    }

    // The drafted decode of an engine that records and replays the drafter's graphs equals that of one that runs every
    // quantum stage by stage, and the context and block quanta replay their graphs more than once. The eager run is the
    // same engine with its graphs switched off, so it comes last: the tests that share the engine after this one run
    // stage by stage.
    let graphed = graphed.expect("the chat prompt was drafted");
    for kind in [QuantumKind::Context, QuantumKind::Block] {
        let of_kind: Vec<&QuantumEvent> = graphed.events.iter().filter(|event| event.kind == kind).collect();
        let replayed = of_kind.iter().filter(|event| event.replayed).count();
        println!(
            "{kind:?}: {} quanta, {} recorded, {replayed} replayed",
            of_kind.len(),
            of_kind.iter().filter(|event| event.recorded).count()
        );
        assert!(
            replayed > 1,
            "{kind:?} quanta replay a graph more than once, saw {replayed}"
        );
    }
    assert!(runtime.disable_graphs_for_tests());
    let eager = generate(&runtime, &prompt, Speculation::Artifact);
    assert_eq!(eager.tokens.len(), GENERATED as usize);
    assert_eq!(
        graphed
            .verifications
            .iter()
            .map(|v| (v.accepted, v.drafted))
            .collect::<Vec<_>>(),
        eager
            .verifications
            .iter()
            .map(|v| (v.accepted, v.drafted))
            .collect::<Vec<_>>(),
        "the acceptance of every verification is the eager run's"
    );
    assert_eq!(
        graphed.tokens, eager.tokens,
        "the replayed drafter drafts as the eager one"
    );
}

/// Over an FP8 cache the drafted decode equals plain greedy decode on prompts of 2K and 32K tokens: the verification
/// reads the cache the one-row decode reads.
#[test]
#[ignore = "needs a GPU, the native library and the DFlash2 artifact"]
fn dflash2_output_equals_greedy_over_an_fp8_cache() {
    let Some(machine) = machine() else { return };
    let (_card, runtime) = start_in(&machine, CAPTURES, 32_768 + 256, Auto::Value(KvFormat::Fp8));
    assert!(runtime.plan().draft_depth > 0, "the artifact drafts");
    for tokens in [2048, 32_768] {
        let prompt: Vec<u32> = CHAT_PROMPT.iter().copied().cycle().take(tokens).collect();
        let plain = generate(&runtime, &prompt, Speculation::Off);
        assert_eq!(
            plain.tokens.len(),
            GENERATED as usize,
            "{tokens} tokens: plain greedy generates"
        );
        let drafted = generate(&runtime, &prompt, Speculation::Artifact);
        println!(
            "{tokens} tokens: drafted against plain greedy {} of {} tokens match, {} verifications",
            match_length(&drafted.tokens, &plain.tokens),
            plain.tokens.len(),
            drafted.verifications.len()
        );
        assert_eq!(
            drafted.tokens, plain.tokens,
            "{tokens} tokens: the drafted tokens are greedy decode's (the generation ended with {:?})",
            drafted.outcome.reason
        );
    }
    // Under every cut the prompt leaves the state of the engine's own cuts: an FP8 cache stores each token's codes and
    // scales from that token's values alone, and a chunk's keys are read from the cache.
    assert_cut_invariant_on_engine(&runtime, GdnPromptRecurrence::Chunked, &[65]);
}

/// The prompt leaves the state of the engine's own cuts under every cut of the grid, on the full model with the drafter's
/// rings (the rig has no layer that feeds them). The NVFP4 linears of the artifact's decoder layers run single-term under
/// a mask: the prompt then leaves a different state than under the default, and stays bit-equal under every cut. The
/// first part runs on the engine of the tests above.
#[test]
#[ignore = "needs a GPU, the native library and the DFlash2 artifact"]
fn a_cut_prompt_leaves_the_state_of_the_uncut_one_with_a_single_term_mask_too() {
    let Some(machine) = machine() else { return };
    let two_terms = {
        let (_card, runtime) = start(&machine, CAPTURES);
        assert_cut_invariant_on_engine(&runtime, GdnPromptRecurrence::Chunked, &[1, 65])
    };
    let mut settings = settings_in(&machine, CAPTURES, 4096, Auto::Auto);
    settings.kernels.nvfp4_single_term = SingleTermMask::parse("mlp@22-63").unwrap();
    let (_card, runtime) = common::engine(&settings, &machine.library);
    let one_term = assert_cut_invariant_on_engine(&runtime, GdnPromptRecurrence::Chunked, &[1, 65]);
    assert!(
        differ(&two_terms, &one_term),
        "the mask left the prompt's state bit-equal to two terms: no linear ran single-term"
    );
}
