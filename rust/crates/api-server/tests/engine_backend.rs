//! The backend over the engine, against a fake engine and a fake tokenizer: how a planned request becomes the engine's,
//! how the engine's events become the listener's, that the end is told exactly once on every path, and which requests
//! are refused on each surface.
#![allow(
    clippy::expect_used,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "test fixture: the test thread is not a lattice worker; it waits on a channel with a bound"
)]

mod common;

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::spawn;
use std::time::{Duration, Instant};

use common::{CREATED, Client, HANG_GUARD, Request, Response, lattice, once, text};
use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::ingest::{IngestSink, QueueIngestSink};
use euhedral_graph::Clock;
use euhedral_inference_api_server::backend::{
    Backend, BackendError, EncodedPrompt, Generation, GenerationConfig, GenerationResult, OutputSpec, TextListener,
};
use euhedral_inference_api_server::{
    ApiConfig, Codec, Engine, EngineBackend, EngineReport, Limits, RequestDefaults, TextStream, start,
};
use euhedral_inference_engine::generation::{
    AdmissionError, CancelHandle, FinishReason, GenerationListener, GenerationOutcome,
    GenerationRequest as EngineRequest, QuantumEvent, Speculation, TokenConstraint,
};
use euhedral_inference_engine::stages::QuantumKind;
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_tokenizer::{Tokenizer, read_artifact_section};
use euhedral_io::{AsyncIo, AsyncIoOptions};
use euhedral_net::Method;

const STOP: u32 = 1;
const THINK_END: u32 = 2;
const BAD: u32 = u32::MAX;
/// The ids after the characters: the two tags a tool call is written between.
const TOOL_OPEN: u32 = 128;
const TOOL_CLOSE: u32 = 129;
const VOCABULARY: usize = 130;
/// The prompt tokens the fake engine says it restored from the prefix cache.
const RESTORED: usize = 2;

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One token per character; ids `STOP`, `THINK_END` and `BAD` are a terminator, the end of thinking and an id that
/// cannot be decoded.
struct Chars;

/// Remembers the last character, so that the tail flush the fake adds after text leaves a closed object alone.
#[derive(Default)]
struct CharStream {
    last: Option<char>,
}

impl TextStream for CharStream {
    fn push(&mut self, id: u32) -> Result<String, String> {
        let text = match id {
            TOOL_OPEN => Ok("<tool_call>".to_owned()),
            TOOL_CLOSE => Ok("</tool_call>".to_owned()),
            _ => match char::from_u32(id) {
                Some(letter) if id != BAD => Ok(letter.to_string()),
                _ => Err(format!("token {id} has no text")),
            },
        };
        self.last = text.as_ref().ok().and_then(|text| text.chars().last());
        text
    }

    fn finish(self: Box<Self>) -> String {
        match self.last {
            Some('}' | '>') => String::new(),
            _ => "!".to_owned(),
        }
    }
}

impl Codec for Chars {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(text.chars().map(u32::from).collect())
    }

    fn stream(&self) -> Box<dyn TextStream> {
        Box::new(CharStream::default())
    }

    fn stop_tokens(&self) -> Vec<u32> {
        vec![STOP]
    }

    fn think_end(&self) -> Option<u32> {
        Some(THINK_END)
    }

    fn token_bytes(&self, size: usize) -> Vec<Vec<u8>> {
        (0..size)
            .map(|index| match u8::try_from(index) {
                Ok(byte) if index == STOP as usize || index == THINK_END as usize => {
                    let mut named = vec![0xFF];
                    named.extend_from_slice(format!("<special {byte}>").as_bytes());
                    named
                }
                Ok(byte) if byte == b'\n' || (0x20..0x7F).contains(&byte) => vec![byte],
                _ => match index {
                    128 => b"\xFF<tool_call>".to_vec(),
                    129 => b"\xFF</tool_call>".to_vec(),
                    _ => [&[0xFF][..], format!("<unused {index}>").as_bytes()].concat(),
                },
            })
            .collect()
    }

    fn end_ids(&self) -> Vec<u32> {
        vec![STOP]
    }
}

/// What the fake engine does with the next request.
enum Mode {
    /// Runs the request at once, on the offering thread: these tokens, then this ending.
    Run(Vec<u32>, FinishReason),
    /// Keeps the request for the test to drive.
    Hold,
    /// Refuses it, dropping its listener untold.
    Refuse(AdmissionError),
    /// Takes it and drops it untold.
    Lose,
    /// Plays these tokens and this ending from another thread than the offering one.
    Elsewhere(Vec<u32>, FinishReason),
    /// Refuses it with an error, but keeps the listener for the test to drop afterwards.
    RefuseKeeping(AdmissionError),
    /// Selects these tokens as the engine does a constrained request: prepares the constraint before each token and
    /// accepts it after, and fails the generation with the constraint's own words when it refuses.
    Constrained(Vec<u32>),
}

struct Seen {
    prompt: Vec<u32>,
    max_tokens: u32,
    stop_tokens: Vec<u32>,
    speculation: Speculation,
    sampling: SamplingConfig,
    constraint: Option<Box<dyn TokenConstraint>>,
}

struct FakeEngine {
    mode: Mutex<Mode>,
    seen: Mutex<Vec<Seen>>,
    held: Mutex<VecDeque<(Box<dyn GenerationListener>, CancelHandle)>>,
    speculation: Speculation,
    vocabulary: usize,
}

impl FakeEngine {
    fn new(mode: Mode) -> Arc<FakeEngine> {
        Self::with_vocabulary(mode, VOCABULARY)
    }

    fn with_vocabulary(mode: Mode, vocabulary: usize) -> Arc<FakeEngine> {
        Arc::new(FakeEngine {
            mode: Mutex::new(mode),
            seen: Mutex::new(Vec::new()),
            held: Mutex::new(VecDeque::new()),
            speculation: Speculation::Artifact,
            vocabulary,
        })
    }

    fn set(&self, mode: Mode) {
        *locked(&self.mode) = mode;
    }
}

fn quantum(kind: QuantumKind) -> QuantumEvent {
    let now = Instant::now();
    QuantumEvent {
        kind,
        rows: 1,
        // A prefill resumes where the prefix cache's checkpoint was.
        start_position: if kind == QuantumKind::Prefill {
            RESTORED as u64
        } else {
            0
        },
        admitted: now,
        retired: now,
        replayed: false,
        recorded: false,
    }
}

fn outcome(reason: FinishReason, generated: usize) -> GenerationOutcome {
    GenerationOutcome {
        reason,
        prompt_tokens: 3,
        generated,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: RESTORED,
    }
}

fn play(listener: &mut dyn GenerationListener, tokens: &[u32], reason: FinishReason) {
    let now = Instant::now();
    listener.quantum(quantum(QuantumKind::Prefill));
    listener.prefill_done(now);
    for id in tokens {
        listener.quantum(quantum(QuantumKind::Decode));
        listener.token(*id, now);
    }
    listener.finished(outcome(reason, tokens.len()));
}

impl Engine for FakeEngine {
    fn generate(&self, request: EngineRequest, cancel: CancelHandle) -> Result<(), AdmissionError> {
        locked(&self.seen).push(Seen {
            prompt: request.prompt.clone(),
            max_tokens: request.max_tokens,
            stop_tokens: request.stop_tokens.clone(),
            speculation: request.speculation,
            sampling: request.sampling,
            constraint: request.constraint,
        });
        let mut listener = request.listener;
        let mut mode = locked(&self.mode);
        match &mut *mode {
            Mode::Run(tokens, reason) => {
                play(listener.as_mut(), tokens, reason.clone());
                Ok(())
            }
            Mode::Hold => {
                locked(&self.held).push_back((listener, cancel));
                Ok(())
            }
            Mode::Refuse(error) => Err(match error {
                AdmissionError::Busy => AdmissionError::Busy,
                AdmissionError::Engine(text) => AdmissionError::Engine(text.clone()),
                _ => AdmissionError::EmptyPrompt,
            }),
            Mode::Lose => Ok(()),
            Mode::Elsewhere(tokens, reason) => {
                let (tokens, reason) = (tokens.clone(), reason.clone());
                spawn(move || play(listener.as_mut(), &tokens, reason));
                Ok(())
            }
            Mode::Constrained(tokens) => {
                let tokens = tokens.clone();
                drop(mode);
                let mut constraint = locked(&self.seen).last_mut().and_then(|seen| seen.constraint.take());
                let mut taken = Vec::new();
                let mut failure = None;
                for id in tokens {
                    if let Some(constraint) = constraint.as_mut() {
                        let step = constraint.prepare().and_then(|()| constraint.accept(id));
                        if let Err(error) = step {
                            failure = Some(error.to_string());
                            break;
                        }
                    }
                    taken.push(id);
                }
                let reason = failure.map_or(FinishReason::Stop, FinishReason::Failed);
                play(listener.as_mut(), &taken, reason);
                Ok(())
            }
            Mode::RefuseKeeping(error) => {
                let error = match error {
                    AdmissionError::Engine(text) => AdmissionError::Engine(text.clone()),
                    _ => AdmissionError::Busy,
                };
                locked(&self.held).push_back((listener, cancel));
                Err(error)
            }
        }
    }

    fn context_length(&self) -> usize {
        4096
    }

    fn vocabulary_size(&self) -> usize {
        self.vocabulary
    }

    fn sequences(&self) -> usize {
        1
    }

    fn speculation(&self) -> Speculation {
        self.speculation
    }

    fn report(&self) -> EngineReport {
        EngineReport {
            workers: 3,
            speculative_depth: 2,
            ..EngineReport::default()
        }
    }
}

/// Everything a listener heard.
#[derive(Default)]
struct Heard {
    events: Vec<String>,
    results: Vec<Result<GenerationResult, BackendError>>,
}

struct Recorder(Arc<Mutex<Heard>>, Sender<()>);

impl TextListener for Recorder {
    fn text(&mut self, text: &str) {
        locked(&self.0).events.push(format!("text:{text}"));
    }

    fn prefilled(&mut self) {
        locked(&self.0).events.push("prefilled".to_owned());
    }

    fn finished(&mut self, result: Result<GenerationResult, BackendError>) {
        locked(&self.0).results.push(result);
        self.1.send(()).ok();
    }
}

struct Rig {
    lattice: Arc<ControlPlaneLattice>,
    engine: Arc<FakeEngine>,
    backend: Arc<EngineBackend>,
    /// What each run's listener heard: once the lattice is closed, nothing more can come to it.
    runs: Mutex<Vec<Arc<Mutex<Heard>>>>,
}

impl Rig {
    fn new(mode: Mode) -> Rig {
        Self::with_codec(FakeEngine::new(mode), Arc::new(Chars))
    }

    fn with_codec(engine: Arc<FakeEngine>, codec: Arc<dyn Codec>) -> Rig {
        let lattice = lattice(Some(2));
        let sink = Arc::new(QueueIngestSink::new());
        lattice.add_upstream(sink.delegate()).expect("sink attached");
        let backend =
            Arc::new(EngineBackend::new(engine.clone(), codec, sink, "fake-model".to_owned()).expect("a backend"));
        Rig {
            lattice,
            engine,
            backend,
            runs: Mutex::default(),
        }
    }

    fn open(&self, output: OutputSpec) -> Arc<dyn Generation> {
        self.backend
            .open_generation(GenerationConfig::greedy(7), output)
            .expect("a generation")
    }

    /// Runs one generation of the prompt `abc` to the listener's end, returning what it heard and how often it ended.
    fn run(&self, generation: &Arc<dyn Generation>) -> (Arc<Mutex<Heard>>, Receiver<()>) {
        let heard = Arc::new(Mutex::new(Heard::default()));
        locked(&self.runs).push(heard.clone());
        let (tx, rx) = channel();
        generation.generate(
            EncodedPrompt {
                text: "abc".to_owned(),
                token_ids: vec![97, 98, 99],
            },
            5,
            Box::new(Recorder(heard.clone(), tx)),
        );
        (heard, rx)
    }

    /// Closes the backend and the lattice, then checks that every listener was told its end once and no more.
    fn finish(self) {
        self.backend.close();
        self.lattice.close();
        for heard in locked(&self.runs).iter() {
            assert_eq!(locked(heard).results.len(), 1, "the end was not told exactly once");
        }
    }
}

fn ended(rx: &Receiver<()>) {
    rx.recv_timeout(HANG_GUARD).expect("the listener was told the end");
}

#[test]
fn a_request_reaches_the_engine_as_prompt_budget_stops_and_seed() {
    let rig = Rig::new(Mode::Run(vec![u32::from('x'), STOP], FinishReason::Stop));
    let generation = rig.open(OutputSpec::text());
    let (_, rx) = rig.run(&generation);
    ended(&rx);
    let seen = locked(&rig.engine.seen);
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].prompt, vec![97, 98, 99]);
    assert_eq!(seen[0].max_tokens, 5);
    assert_eq!(seen[0].stop_tokens, vec![STOP]);
    assert_eq!(seen[0].speculation, Speculation::Artifact);
    assert_eq!(seen[0].sampling.seed(), 7);
    assert!(seen[0].sampling.is_greedy());
    drop(seen);
    rig.finish();
}

#[test]
fn tokens_arrive_in_order_as_text_then_the_result_with_usage() {
    let tokens = vec![u32::from('h'), u32::from('i'), STOP];
    let rig = Rig::new(Mode::Run(tokens.clone(), FinishReason::Stop));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    let heard = locked(&heard);
    assert_eq!(heard.events, ["prefilled", "text:h", "text:i", "text:!"]);
    let result = heard.results[0].as_ref().expect("a result");
    assert_eq!(result.completion_tokens, 3, "the terminator counts");
    assert!(result.stop_token_reached);
    assert_eq!(result.token_ids, tokens);
    assert_eq!(result.reasoning_tokens, 0);
    assert_eq!(
        result.cached_prompt_tokens, RESTORED,
        "the engine's restored position reaches the result"
    );
    drop(heard);
    generation.close();
    rig.finish();
}

#[test]
fn the_restored_prompt_tokens_are_known_while_the_generation_runs() {
    let rig = Rig::new(Mode::Run(vec![u32::from('h'), STOP], FinishReason::Stop));
    let generation = rig.open(OutputSpec::text());
    assert_eq!(
        generation.cached_prompt_tokens(),
        0,
        "nothing is known before the request"
    );
    let (_heard, rx) = rig.run(&generation);
    ended(&rx);
    assert_eq!(generation.cached_prompt_tokens(), RESTORED);
    rig.finish();
}

#[test]
fn a_run_to_the_budget_has_not_reached_a_stop_token() {
    let rig = Rig::new(Mode::Run(vec![u32::from('a'), u32::from('b')], FinishReason::Length));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    let result = locked(&heard).results[0].clone().expect("a result");
    assert_eq!(result.completion_tokens, 2);
    assert!(!result.stop_token_reached);
    rig.finish();
}

#[test]
fn reasoning_tokens_are_those_before_the_end_of_thinking() {
    let rig = Rig::new(Mode::Run(
        vec![u32::from('a'), u32::from('b'), THINK_END, u32::from('c'), STOP],
        FinishReason::Stop,
    ));
    let reasoning = OutputSpec {
        reasoning: true,
        ..OutputSpec::text()
    };
    let generation = rig.open(reasoning.clone());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    assert_eq!(locked(&heard).results[0].clone().expect("a result").reasoning_tokens, 2);

    // Thinking that never ends is all the tokens but the terminator.
    rig.engine.set(Mode::Run(
        vec![u32::from('a'), u32::from('b'), STOP],
        FinishReason::Stop,
    ));
    let generation = rig.open(reasoning);
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    assert_eq!(locked(&heard).results[0].clone().expect("a result").reasoning_tokens, 2);
    rig.finish();
}

#[test]
fn a_cancel_stops_the_engine_and_the_partial_result_is_told_once() {
    let rig = Rig::new(Mode::Hold);
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    let (mut listener, cancel) = locked(&rig.engine.held)
        .pop_front()
        .expect("the engine holds the request");
    assert!(!generation.is_cancelled());
    generation.cancel();
    assert!(cancel.is_cancelled(), "the engine's handle is the generation's");
    assert!(generation.is_cancelled());
    play(listener.as_mut(), &[u32::from('z')], FinishReason::Cancelled);
    ended(&rx);
    let result = locked(&heard).results[0]
        .clone()
        .expect("a cancelled generation has its partial result");
    assert_eq!(result.completion_tokens, 1);
    assert!(!result.stop_token_reached);
    generation.close();
    generation.close();
    rig.finish();
}

#[test]
fn a_failure_is_told_once_after_the_text_before_it() {
    let rig = Rig::new(Mode::Run(
        vec![u32::from('a')],
        FinishReason::Failed("device lost".to_owned()),
    ));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    let heard = locked(&heard);
    // The bytes the decoder holds back are not text of a generation that failed.
    assert_eq!(heard.events, ["prefilled", "text:a"]);
    assert_eq!(heard.results, [Err(BackendError::Failed("device lost".to_owned()))]);
    drop(heard);
    rig.finish();
}

#[test]
fn a_token_that_cannot_be_decoded_cancels_and_fails_the_generation() {
    let rig = Rig::new(Mode::Run(
        vec![u32::from('a'), BAD, u32::from('b')],
        FinishReason::Cancelled,
    ));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    assert!(generation.is_cancelled(), "the engine was told to stop");
    let heard = locked(&heard);
    assert_eq!(heard.events, ["prefilled", "text:a"]);
    assert!(
        matches!(heard.results[0], Err(BackendError::Failed(_))),
        "{:?}",
        heard.results
    );
    drop(heard);
    rig.finish();
}

#[test]
fn a_refused_begin_ends_the_listener_once_with_the_reason() {
    let rig = Rig::new(Mode::Refuse(AdmissionError::Busy));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    assert!(matches!(locked(&heard).results[0], Err(BackendError::Failed(_))));
    assert!(locked(&heard).events.is_empty());
    generation.close();

    rig.engine
        .set(Mode::Refuse(AdmissionError::Engine("the engine is closed".to_owned())));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    assert_eq!(
        locked(&heard).results,
        [Err(BackendError::Unavailable("the engine is closed".to_owned()))]
    );
    generation.close();
    rig.finish();
}

#[test]
fn a_request_the_engine_takes_and_drops_ends_the_listener_once() {
    let rig = Rig::new(Mode::Lose);
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    assert!(matches!(locked(&heard).results[0], Err(BackendError::Failed(_))));
    rig.finish();
}

#[test]
fn a_request_the_engine_drops_later_ends_the_listener_once() {
    let rig = Rig::new(Mode::Hold);
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    drop(locked(&rig.engine.held).pop_front());
    ended(&rx);
    assert!(matches!(locked(&heard).results[0], Err(BackendError::Failed(_))));
    rig.finish();
}

#[test]
fn a_refusal_that_comes_back_after_the_caller_looked_is_told_with_its_reason() {
    let rig = Rig::new(Mode::RefuseKeeping(AdmissionError::Engine(
        "the engine is closed".to_owned(),
    )));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    assert!(locked(&heard).results.is_empty(), "the engine still holds the listener");
    // The engine lets go of the request only now, after `generate` returned.
    drop(locked(&rig.engine.held).pop_front());
    ended(&rx);
    assert_eq!(
        locked(&heard).results,
        [Err(BackendError::Unavailable("the engine is closed".to_owned()))]
    );
    rig.finish();
}

#[test]
fn events_from_another_thread_than_the_offering_one_are_delivered_in_order() {
    let rig = Rig::new(Mode::Elsewhere(
        vec![u32::from('h'), u32::from('i'), STOP],
        FinishReason::Stop,
    ));
    let generation = rig.open(OutputSpec::text());
    let (heard, rx) = rig.run(&generation);
    ended(&rx);
    let heard = locked(&heard);
    assert_eq!(heard.events, ["prefilled", "text:h", "text:i", "text:!"]);
    assert_eq!(heard.results.len(), 1);
    drop(heard);
    rig.finish();
}

#[test]
fn the_sampling_of_the_request_reaches_the_engine() {
    let rig = Rig::new(Mode::Run(vec![STOP], FinishReason::Stop));
    let sampled = GenerationConfig {
        temperature: 0.6,
        top_k: 20,
        top_p: 0.9,
        seed: 99,
        greedy: false,
    };
    let generation = rig
        .backend
        .open_generation(sampled, OutputSpec::text())
        .expect("a generation");
    let (_, rx) = rig.run(&generation);
    ended(&rx);
    let seen = locked(&rig.engine.seen);
    let sampling = seen[0].sampling;
    assert!(!sampling.is_greedy());
    assert_eq!(
        (
            sampling.temperature(),
            sampling.top_k(),
            sampling.top_p(),
            sampling.seed()
        ),
        (0.6, 20, 0.9, 99)
    );
    drop(seen);
    rig.finish();
}

#[test]
fn a_sampling_the_engine_cannot_take_does_not_open_a_generation() {
    let rig = Rig::new(Mode::Hold);
    let sampled = GenerationConfig {
        temperature: f32::NAN,
        top_k: 0,
        top_p: 1.0,
        seed: 1,
        greedy: false,
    };
    assert!(matches!(
        rig.backend.open_generation(sampled, OutputSpec::text()),
        Err(BackendError::Failed(_))
    ));
    rig.finish();
}

#[test]
fn a_generation_runs_once() {
    let rig = Rig::new(Mode::Run(vec![STOP], FinishReason::Stop));
    let generation = rig.open(OutputSpec::text());
    let (_, first) = rig.run(&generation);
    ended(&first);
    let (heard, second) = rig.run(&generation);
    ended(&second);
    assert!(matches!(locked(&heard).results[0], Err(BackendError::Failed(_))));
    assert_eq!(locked(&rig.engine.seen).len(), 1, "the engine ran one");
    rig.finish();
}

/// The first constraint the engine was given, taken out for the test to drive.
fn constraint_of(engine: &FakeEngine) -> Option<Box<dyn TokenConstraint>> {
    locked(&engine.seen).first_mut().and_then(|seen| seen.constraint.take())
}

fn open_and_run(rig: &Rig, output: OutputSpec) -> Option<Box<dyn TokenConstraint>> {
    let generation = rig.open(output);
    let (_, rx) = rig.run(&generation);
    ended(&rx);
    constraint_of(&rig.engine)
}

#[test]
fn an_answer_grammar_reaches_the_engine_as_a_constraint_over_the_tokens() {
    let rig = Rig::new(Mode::Run(vec![u32::from('a'), STOP], FinishReason::Stop));
    let output = OutputSpec {
        grammar: Some("start: \"ab\"".to_owned()),
        ..OutputSpec::text()
    };
    let mut constraint = open_and_run(&rig, output).expect("a constraint");
    constraint.prepare().expect("a mask");
    assert!(constraint.allows(u32::from('a')));
    assert!(!constraint.allows(u32::from('b')));
    assert!(!constraint.allows(STOP));
    let mut row = vec![0.0_f32; VOCABULARY];
    constraint.mask_disallowed(&mut row);
    let allowed: Vec<usize> = (0..VOCABULARY).filter(|id| row[*id] == 0.0).collect();
    assert_eq!(allowed, vec![usize::from(b'a')]);
    constraint
        .accept(u32::from('a'))
        .expect("a is the grammar's first token");
    constraint.prepare().expect("a mask");
    assert!(constraint.allows(u32::from('b')));
    assert!(constraint.accept(u32::from('a')).is_err());
    constraint.accept(u32::from('b')).expect("b follows");
    constraint.prepare().expect("a mask");
    assert!(constraint.allows(STOP), "the grammar may end");
    assert!(!constraint.allows(u32::from('c')));
    rig.finish();
}

#[test]
fn plain_text_and_free_reasoning_have_no_constraint_so_they_keep_speculating() {
    let rig = Rig::new(Mode::Run(vec![u32::from('a'), STOP], FinishReason::Stop));
    assert!(open_and_run(&rig, OutputSpec::text()).is_none());
    locked(&rig.engine.seen).clear();
    let free = OutputSpec {
        reasoning: true,
        ..OutputSpec::text()
    };
    assert!(open_and_run(&rig, free).is_none());
    rig.finish();
}

#[test]
fn a_reasoning_budget_ends_the_think_block_by_force() {
    let rig = Rig::new(Mode::Run(vec![u32::from('a'), STOP], FinishReason::Stop));
    let output = OutputSpec {
        reasoning: true,
        reasoning_budget: Some(2),
        grammar: None,
    };
    let mut constraint = open_and_run(&rig, output).expect("a constraint");
    for _ in 0..2 {
        constraint.prepare().expect("prepared");
        assert!(constraint.allows(u32::from('a')));
        constraint.accept(u32::from('a')).expect("reasoning");
    }
    constraint.prepare().expect("prepared");
    assert!(constraint.allows(THINK_END));
    assert!(!constraint.allows(u32::from('a')));
    assert!(!constraint.allows(STOP));
    constraint.accept(THINK_END).expect("the end of thinking");
    assert!(constraint.allows(u32::from('z')), "the answer is free");
    rig.finish();
}

#[test]
fn reasoning_before_an_answer_grammar_cannot_end_in_a_terminator() {
    let rig = Rig::new(Mode::Run(vec![u32::from('a'), STOP], FinishReason::Stop));
    let output = OutputSpec {
        reasoning: true,
        reasoning_budget: None,
        grammar: Some("start: \"ab\"".to_owned()),
    };
    let mut constraint = open_and_run(&rig, output).expect("a constraint");
    constraint.prepare().expect("prepared");
    assert!(constraint.allows(u32::from('q')));
    assert!(constraint.allows(THINK_END));
    assert!(!constraint.allows(STOP));
    constraint.accept(THINK_END).expect("the end of thinking");
    constraint.prepare().expect("prepared");
    assert!(constraint.allows(u32::from('a')));
    assert!(!constraint.allows(u32::from('q')));
    rig.finish();
}

#[test]
fn a_grammar_that_does_not_compile_is_refused_by_the_check() {
    let rig = Rig::new(Mode::Hold);
    assert!(rig.backend.check_grammar("start: \"ab\"").is_ok());
    let refused = rig.backend.check_grammar("start: undefined_rule");
    assert!(
        matches!(refused, Err(BackendError::Unenforceable(ref reason)) if !reason.is_empty()),
        "{refused:?}"
    );
    assert!(rig.backend.check_json_schema(r#"{"type":"object"}"#).is_ok());
    let refused = rig.backend.check_json_schema(r#"{"type":"nonsense"}"#);
    assert!(
        matches!(refused, Err(BackendError::Unenforceable(ref reason)) if !reason.is_empty()),
        "{refused:?}"
    );
    rig.finish();
}

#[test]
fn opening_is_refused_when_the_engine_is_closing() {
    let rig = Rig::new(Mode::Hold);
    rig.backend.close();
    assert!(!rig.backend.is_available());
    let opened = rig
        .backend
        .open_generation(GenerationConfig::greedy(1), OutputSpec::text());
    assert!(matches!(opened.err(), Some(BackendError::Unavailable(_))));
    rig.finish();
}

#[test]
fn the_backend_reports_the_engine() {
    let rig = Rig::new(Mode::Hold);
    assert_eq!(rig.backend.model_id(), "fake-model");
    assert_eq!(rig.backend.context_length(), 4096);
    assert_eq!(rig.backend.max_active_generations(), 1);
    assert_eq!(rig.backend.engine_report().workers, 3);
    assert_eq!(rig.backend.engine_report().speculative_depth, 2);
    rig.finish();
}

#[test]
fn a_prompt_is_encoded_on_the_lattice_and_refused_once_the_sink_closes() {
    let rig = Rig::new(Mode::Hold);
    let (tx, rx) = channel();
    let first = tx.clone();
    rig.backend
        .encode_prompt("hi".to_owned(), Box::new(move |encoded| drop(first.send(encoded))));
    let encoded = rx.recv_timeout(HANG_GUARD).expect("encoded").expect("an encoding");
    assert_eq!(encoded.token_ids, vec![104, 105]);
    assert_eq!(encoded.text, "hi");
    rig.backend.close();
    rig.backend
        .encode_prompt("hi".to_owned(), Box::new(move |encoded| drop(tx.send(encoded))));
    let refused = rx.recv_timeout(HANG_GUARD).expect("told");
    assert!(matches!(refused, Err(BackendError::Unavailable(_))), "{refused:?}");
    rig.finish();
}

/// A server on the fake engine's backend, and a client for it.
struct Served {
    rig: Rig,
    server: euhedral_inference_api_server::ApiServer,
    addr: SocketAddr,
    io: Arc<AsyncIo>,
    client: Client,
}

impl Served {
    fn new(mode: Mode) -> Served {
        Self::over(Rig::new(mode))
    }

    fn over(rig: Rig) -> Served {
        let io = AsyncIo::attached(&rig.lattice, AsyncIoOptions::default()).expect("an AsyncIo");
        let config = ApiConfig {
            address: "127.0.0.1:0".parse().expect("an address"),
            limits: Limits::default(),
            backend: rig.backend.clone(),
            defaults: RequestDefaults::default(),
            io: Some(io.clone()),
            clock: Clock::wall(),
            created_at: CREATED,
        };
        let server = start(&rig.lattice, config).expect("a started server");
        let client = Client::start(&rig.lattice, &io);
        let addr = server.local_addr();
        Served {
            rig,
            server,
            addr,
            io,
            client,
        }
    }

    fn post(&self, target: &str, body: &str) -> Response {
        let post = Request::new(Method::Post, target)
            .header("Content-Type", "application/json")
            .with_body(body);
        self.client.call(self.addr, &post)
    }

    fn get(&self, target: &str) -> Response {
        self.client.call(self.addr, &Request::new(Method::Get, target))
    }

    fn finish(self) {
        let (tx, rx) = channel();
        self.server.stop(once(move || {
            tx.send(()).ok();
        }));
        rx.recv_timeout(HANG_GUARD).expect("the server stopped");
        self.server.release();
        self.client.stop();
        self.io.complete_gracefully();
        self.rig.finish();
    }
}

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";

fn chat(extra: &str) -> String {
    format!(r#"{{"model":"fake-model","messages":[{{"role":"user","content":"Hi"}}],"max_tokens":8{extra}}}"#)
}

fn messages(extra: &str) -> String {
    format!(r#"{{"model":"fake-model","max_tokens":64,"messages":[{{"role":"user","content":"Hi"}}]{extra}}}"#)
}

fn responses(extra: &str) -> String {
    format!(r#"{{"model":"fake-model","input":"Hi","max_output_tokens":8{extra}}}"#)
}

#[test]
fn a_greedy_chat_completion_runs_on_the_engine() {
    let served = Served::new(Mode::Run(
        vec![u32::from('H'), u32::from('i'), STOP],
        FinishReason::Stop,
    ));
    let response = served.post(CHAT, &chat(r#","temperature":0,"reasoning_effort":"none""#));
    let body = text(&response);
    assert_eq!(response.status, 200, "{body}");
    assert!(body.contains(r#""content":"Hi!""#), "{body}");
    assert!(body.contains(r#""finish_reason":"stop""#), "{body}");
    assert!(body.contains(r#""completion_tokens":3"#), "{body}");
    assert_eq!(locked(&served.rig.engine.seen).len(), 1);
    served.finish();
}

/// Posts `body` to `target` on an engine that ends at once, and returns the sampling the engine was given.
fn sampling_of(target: &str, body: &str) -> SamplingConfig {
    let served = Served::new(Mode::Run(vec![u32::from('o'), STOP], FinishReason::Stop));
    let response = served.post(target, body);
    assert_eq!(response.status, 200, "{}", text(&response));
    let sampling = locked(&served.rig.engine.seen)[0].sampling;
    served.finish();
    sampling
}

#[test]
fn a_request_that_states_no_temperature_samples_with_the_servers_defaults() {
    let defaults = RequestDefaults::default();
    for (target, body) in [
        (CHAT, chat(r#","reasoning_effort":"none""#)),
        (MESSAGES, messages("")),
        (RESPONSES, responses("")),
    ] {
        let sampling = sampling_of(target, &body);
        assert!(!sampling.is_greedy(), "{target}");
        assert_eq!(sampling.temperature(), defaults.temperature, "{target}");
        assert_eq!(sampling.top_k(), defaults.top_k as u32, "{target}");
        assert_eq!(sampling.top_p(), defaults.top_p, "{target}");
    }
}

#[test]
fn a_stated_temperature_of_zero_is_greedy_on_every_surface() {
    for (target, body) in [
        (CHAT, chat(r#","temperature":0,"reasoning_effort":"none""#)),
        (MESSAGES, messages(r#","temperature":0"#)),
        (RESPONSES, responses(r#","temperature":0"#)),
    ] {
        assert!(sampling_of(target, &body).is_greedy(), "{target}");
    }
}

#[test]
fn a_stated_sampling_and_seed_reach_the_engine() {
    let chat_body = chat(r#","temperature":0.5,"top_p":0.8,"top_k":7,"seed":42,"reasoning_effort":"none""#);
    let sampling = sampling_of(CHAT, &chat_body);
    assert!(!sampling.is_greedy());
    assert_eq!(
        (
            sampling.temperature(),
            sampling.top_p(),
            sampling.top_k(),
            sampling.seed()
        ),
        (0.5, 0.8, 7, 42)
    );
    // A top-p of zero is greedy, as the chat mapper has it.
    let greedy = sampling_of(CHAT, &chat(r#","top_p":0,"reasoning_effort":"none""#));
    assert!(greedy.is_greedy());
    let sampling = sampling_of(MESSAGES, &messages(r#","temperature":0.5,"top_p":0.8,"top_k":7"#));
    assert_eq!(
        (sampling.temperature(), sampling.top_p(), sampling.top_k()),
        (0.5, 0.8, 7)
    );
}

#[test]
fn a_sampling_value_out_of_range_is_the_surfaces_invalid_request() {
    let served = Served::new(Mode::Hold);
    let response = served.post(CHAT, &chat(r#","temperature":3,"reasoning_effort":"none""#));
    let body = text(&response);
    assert_eq!(response.status, 400, "{body}");
    assert!(body.contains(r#""param":"temperature""#), "{body}");
    assert!(locked(&served.rig.engine.seen).is_empty());
    served.finish();
}

#[test]
fn a_sampled_request_the_engine_refuses_at_begin_ends_with_the_reason() {
    let served = Served::new(Mode::Refuse(AdmissionError::Engine(
        "the sequence has no row readback to sample from".to_owned(),
    )));
    let response = served.post(CHAT, &chat(r#","temperature":0.7,"reasoning_effort":"none""#));
    assert_ne!(response.status, 200, "{}", text(&response));
    assert_eq!(locked(&served.rig.engine.seen).len(), 1);
    served.finish();
}

/// Asserts the answer is a success.
fn assert_served(response: &Response) {
    let body = text(response);
    assert_eq!(response.status, 200, "{body}");
}

/// The tokens that spell `text`, a tool call's tags being one token each.
fn spelled(text: &str) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("<tool_call>") {
            ids.push(TOOL_OPEN);
            rest = after;
        } else if let Some(after) = rest.strip_prefix("</tool_call>") {
            ids.push(TOOL_CLOSE);
            rest = after;
        } else {
            let mut chars = rest.chars();
            ids.extend(chars.next().map(u32::from));
            rest = chars.as_str();
        }
    }
    ids
}

#[test]
fn structured_output_is_constrained_on_every_surface() {
    let served = Served::new(Mode::Run(
        vec![u32::from('{'), u32::from('}'), STOP],
        FinishReason::Stop,
    ));
    let json = r#","reasoning_effort":"none","temperature":0,"response_format":{"type":"json_object"}"#;
    assert_served(&served.post(CHAT, &chat(json)));
    let format = r#","temperature":0,"thinking":{"type":"disabled"},"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}"#;
    assert_served(&served.post(MESSAGES, &messages(format)));
    let format = r#","temperature":0,"reasoning":{"effort":"none"},"text":{"format":{"type":"json_object"}}"#;
    assert_served(&served.post(RESPONSES, &responses(format)));
    let seen = locked(&served.rig.engine.seen);
    assert_eq!(seen.len(), 3);
    assert!(seen.iter().all(|seen| seen.constraint.is_some()));
    drop(seen);
    let mut constraint = constraint_of(&served.rig.engine).expect("a constraint");
    constraint.prepare().expect("a mask");
    assert!(constraint.allows(u32::from('{')));
    assert!(!constraint.allows(u32::from('x')));
    served.finish();
}

#[test]
fn a_forced_tool_call_is_constrained_and_an_automatic_one_is_not() {
    let mut call = spelled("<tool_call>\n<function=f>\n</function>\n</tool_call>");
    call.push(STOP);
    let served = Served::new(Mode::Run(call, FinishReason::Stop));
    let tool = r#","temperature":0,"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]"#;
    let forced = format!(r#"{tool},"tool_choice":"required""#);
    assert_served(&served.post(CHAT, &chat(&forced)));
    let mut constraint = constraint_of(&served.rig.engine).expect("a constraint");
    constraint.prepare().expect("a mask");
    assert!(constraint.allows(TOOL_OPEN), "the call opens the output");
    assert!(!constraint.allows(TOOL_CLOSE));
    assert!(!constraint.allows(u32::from('o')));
    locked(&served.rig.engine.seen).clear();
    let auto = format!(r#"{tool},"tool_choice":"auto""#);
    assert_served(&served.post(CHAT, &chat(&auto)));
    assert!(constraint_of(&served.rig.engine).is_none());
    served.finish();
}

#[test]
fn a_reasoning_budget_is_a_constraint_on_the_thinking_tokens() {
    let served = Served::new(Mode::Run(vec![u32::from('a'), STOP], FinishReason::Stop));
    let thinking = r#","temperature":0,"thinking":{"type":"enabled","budget_tokens":32}"#;
    assert_served(&served.post(MESSAGES, &messages(thinking)));
    let mut constraint = constraint_of(&served.rig.engine).expect("a constraint");
    for _ in 0..32 {
        constraint.prepare().expect("prepared");
        constraint.accept(u32::from('a')).expect("reasoning");
    }
    constraint.prepare().expect("prepared");
    assert!(constraint.allows(THINK_END));
    assert!(!constraint.allows(u32::from('a')));
    served.finish();
}

#[test]
fn uncapped_reasoning_without_a_grammar_has_no_constraint() {
    let served = Served::new(Mode::Run(vec![u32::from('a'), STOP], FinishReason::Stop));
    let answer = served.post(CHAT, &chat(r#","temperature":0,"reasoning_effort":"high""#));
    assert_served(&answer);
    assert_eq!(locked(&served.rig.engine.seen).len(), 1);
    assert!(constraint_of(&served.rig.engine).is_none());
    served.finish();
}

#[test]
fn a_schema_that_cannot_be_enforced_is_refused_before_the_engine_runs() {
    let served = Served::new(Mode::Hold);
    let format = r#","reasoning_effort":"none","temperature":0,"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{"type":"nonsense"}}}"#;
    let answer = served.post(CHAT, &chat(format));
    let body = text(&answer);
    assert_eq!(answer.status, 400, "{body}");
    assert!(body.contains("The JSON Schema cannot be enforced: "), "{body}");
    assert!(body.contains(r#""code":"unsupported_schema""#), "{body}");
    assert!(locked(&served.rig.engine.seen).is_empty());
    served.finish();
}

#[test]
fn an_output_that_fails_its_constraint_is_counted() {
    // The engine ends the output without having satisfied the schema: the answer is refused and counted.
    let served = Served::new(Mode::Run(vec![u32::from('x'), STOP], FinishReason::Stop));
    let json = r#","reasoning_effort":"none","temperature":0,"response_format":{"type":"json_object"}"#;
    let answer = served.post(CHAT, &chat(json));
    let body = text(&answer);
    assert!(body.contains("invalid_structured_output"), "{body}");
    let scraped = served.get("/metrics");
    let scrape = text(&scraped);
    assert!(
        scrape
            .lines()
            .any(|line| line.starts_with("euhedral_constrained_failures_total")
                && line.contains("invalid_structured_output")
                && line.ends_with(" 1.0")),
        "{scrape}"
    );
    served.finish();
}

#[test]
fn a_constraint_that_refuses_a_token_ends_the_request_with_a_server_error() {
    // The engine selects `x` where the grammar needs an object: the matcher's refusal ends the generation as failed.
    let served = Served::new(Mode::Constrained(vec![u32::from('x'), STOP]));
    let json = r#","reasoning_effort":"none","temperature":0,"response_format":{"type":"json_object"}"#;
    let answer = served.post(CHAT, &chat(json));
    let body = text(&answer);
    assert_eq!(answer.status, 500, "{body}");
    assert!(!body.contains("unsupported"), "{body}");
    served.finish();
}

#[test]
fn a_constraint_that_accepts_every_token_serves_the_answer() {
    let mut object = spelled("{}");
    object.push(STOP);
    let served = Served::new(Mode::Constrained(object));
    let json = r#","reasoning_effort":"none","temperature":0,"response_format":{"type":"json_object"}"#;
    let answer = served.post(CHAT, &chat(json));
    let body = text(&answer);
    assert_eq!(answer.status, 200, "{body}");
    assert!(body.contains(r#""content":"{}""#), "{body}");
    served.finish();
}

/// A codec whose grammars cannot be built: it names no token that ends one.
struct NoEnd;

impl Codec for NoEnd {
    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        Chars.encode(text)
    }

    fn stream(&self) -> Box<dyn TextStream> {
        Chars.stream()
    }

    fn stop_tokens(&self) -> Vec<u32> {
        Chars.stop_tokens()
    }

    fn think_end(&self) -> Option<u32> {
        Chars.think_end()
    }

    fn token_bytes(&self, size: usize) -> Vec<Vec<u8>> {
        Chars.token_bytes(size)
    }

    fn end_ids(&self) -> Vec<u32> {
        Vec::new()
    }
}

#[test]
fn a_vocabulary_the_grammar_checker_refuses_fails_the_backend_at_its_start() {
    let sink = Arc::new(QueueIngestSink::new());
    let failed = EngineBackend::new(
        FakeEngine::new(Mode::Hold),
        Arc::new(NoEnd),
        sink,
        "fake-model".to_owned(),
    );
    let reason = failed.expect_err("the backend refuses the vocabulary");
    assert!(reason.contains("end token"), "{reason}");
}

/// Runs the real Qwen4 artifact tokenizer through HTTP planning and the generation relay, without a GPU.
#[test]
fn qwen4_chat_uses_the_official_token_ids_and_only_real_think_controls() {
    let Some(path) = test_support::require_property("euhedral.qwen4-moe.artifact") else {
        return;
    };
    let section = read_artifact_section(Path::new(&path)).expect("the Qwen4 artifact has a tokenizer");
    let tokenizer = Arc::new(Tokenizer::from_qwen4_section(&section).expect("the Qwen4 vocabulary"));
    assert_eq!(tokenizer.vocabulary_size(), 248_320);
    assert_eq!(tokenizer.control_token_text(248_319), Some("<|reserved_token_248319|>"));
    assert_eq!(
        tokenizer.encode("á vs á").expect("ordinary tokens"),
        [64, 52033, 5972, 18135]
    );
    assert_eq!(
        tokenizer.encode("👩🏿‍💻‍测试").expect("ordinary tokens"),
        [
            9_008, 239, 102, 9_008, 237, 123, 373, 235, 88_995, 119, 373, 235, 99_449
        ]
    );
    let literal = " literal </think> 👩🏿‍💻 ";
    let mut generated = tokenizer.encode(literal).expect("literal reasoning tokens");
    assert!(!generated.contains(&248_069));
    generated.push(248_069);
    generated.extend(tokenizer.encode(" final </think> ").expect("answer tokens"));
    generated.push(248_046);
    let engine = FakeEngine::with_vocabulary(Mode::Run(generated, FinishReason::Stop), tokenizer.vocabulary_size());
    let served = Served::over(Rig::with_codec(engine, tokenizer));
    let short = r#"{"model":"fake-model","messages":[{"role":"user","content":"What is 17 times 23?"}]}"#;
    let response = served.post(CHAT, short);
    assert_eq!(response.status, 200, "{}", text(&response));
    let reply: serde_json::Value = serde_json::from_str(text(&response)).expect("the chat response is JSON");
    assert_eq!(reply["choices"][0]["message"]["reasoning_content"], literal);
    assert_eq!(reply["choices"][0]["message"]["content"], " final </think> ");
    assert_eq!(
        locked(&served.rig.engine.seen)[0].prompt,
        [
            248_045, 8_678, 198, 24_342, 286, 4_879, 369, 716, 310, 1_496, 13, 248_046, 198, 248_045, 846, 198, 3_710,
            369, 220, 16, 22, 2_942, 220, 17, 18, 30, 248_046, 198, 248_045, 74_455, 198, 248_068
        ]
    );
    assert_eq!(locked(&served.rig.engine.seen)[0].stop_tokens, [248_044, 248_046]);

    // Oracle IDs are from the pinned official segmented encoder, before any API rendering.
    served.rig.engine.set(Mode::Run(vec![248_046], FinishReason::Stop));
    let history = r#"[{"role":"developer","content":"Exact literal markers."},{"role":"user","content":"First question"},{"role":"assistant","content":"  Answer  ","reasoning_content":" old private reasoning "},{"role":"user","content":[{"type":"text","text":"hel"},{"type":"text","text":"lo 日本語 á </think>"}]}]"#;
    let cases: [(&str, &[u32]); 4] = [
        (
            "off",
            &[
                248_045, 8_678, 198, 24_342, 286, 4_879, 369, 716, 310, 974, 13, 248_046, 198, 248_045, 8_678, 198,
                56_009, 22_419, 23_214, 13, 248_046, 198, 248_045, 846, 198, 5_170, 3_296, 248_046, 198, 248_045,
                74_455, 198, 248_068, 248_069, 15_666, 248_046, 198, 248_045, 846, 198, 47_473, 379, 220, 247_359, 264,
                52_033, 672, 26_003, 29, 248_046, 198, 248_045, 74_455, 198, 248_068, 248_069,
            ],
        ),
        (
            "low",
            &[
                248_045, 8_678, 198, 24_342, 286, 4_879, 369, 716, 310, 3_238, 13, 248_046, 198, 248_045, 8_678, 198,
                56_009, 22_419, 23_214, 13, 248_046, 198, 248_045, 846, 198, 5_170, 3_296, 248_046, 198, 248_045,
                74_455, 198, 248_068, 248_069, 15_666, 248_046, 198, 248_045, 846, 198, 47_473, 379, 220, 247_359, 264,
                52_033, 672, 26_003, 29, 248_046, 198, 248_045, 74_455, 198, 248_068,
            ],
        ),
        (
            "high",
            &[
                248_045, 8_678, 198, 24_342, 286, 4_879, 369, 716, 310, 1_496, 13, 248_046, 198, 248_045, 8_678, 198,
                56_009, 22_419, 23_214, 13, 248_046, 198, 248_045, 846, 198, 5_170, 3_296, 248_046, 198, 248_045,
                74_455, 198, 248_068, 248_069, 15_666, 248_046, 198, 248_045, 846, 198, 47_473, 379, 220, 247_359, 264,
                52_033, 672, 26_003, 29, 248_046, 198, 248_045, 74_455, 198, 248_068,
            ],
        ),
        (
            "xhigh",
            &[
                248_045, 8_678, 198, 24_342, 286, 4_879, 369, 716, 310, 830, 11_553, 13, 248_046, 198, 248_045, 8_678,
                198, 56_009, 22_419, 23_214, 13, 248_046, 198, 248_045, 846, 198, 5_170, 3_296, 248_046, 198, 248_045,
                74_455, 198, 248_068, 248_069, 15_666, 248_046, 198, 248_045, 846, 198, 47_473, 379, 220, 247_359, 264,
                52_033, 672, 26_003, 29, 248_046, 198, 248_045, 74_455, 198, 248_068,
            ],
        ),
    ];
    for (index, (effort, expected)) in cases.iter().enumerate() {
        let request = format!(
            r#"{{"model":"fake-model","reasoning_effort":"{effort}","chat_template_kwargs":{{"preserve_thinking":false}},"messages":{history}}}"#
        );
        let response = served.post(CHAT, &request);
        assert_eq!(response.status, 200, "{}", text(&response));
        assert_eq!(locked(&served.rig.engine.seen)[index + 1].prompt, *expected, "{effort}");
    }
    let responses = r#"{"model":"fake-model","input":"What is 17 times 23?"}"#;
    let anthropic = r#"{"model":"fake-model","max_tokens":64,"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"What is 17 times 23?"}]}"#;
    for (endpoint, request) in [(RESPONSES, responses), (MESSAGES, anthropic)] {
        let response = served.post(endpoint, request);
        assert_eq!(response.status, 200, "{}", text(&response));
        let seen = locked(&served.rig.engine.seen);
        assert_eq!(
            seen.last().expect("the request reached the engine").prompt,
            seen[0].prompt
        );
    }
    let count = r#"{"model":"fake-model","thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"What is 17 times 23?"}]}"#;
    let response = served.post("/v1/messages/count_tokens", count);
    assert_eq!(response.status, 200, "{}", text(&response));
    let count: serde_json::Value = serde_json::from_str(text(&response)).expect("the count response is JSON");
    assert_eq!(count["input_tokens"], locked(&served.rig.engine.seen)[0].prompt.len());
    let conflicting = chat(r#","reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}"#);
    assert_eq!(served.post(CHAT, &conflicting).status, 400);
    let tools = chat(r#","tools":[{"type":"function","function":{"name":"example","parameters":{"type":"object"}}}]"#);
    let refused = served.post(CHAT, &tools);
    assert_eq!(refused.status, 400, "{}", text(&refused));
    assert!(text(&refused).contains("tools"));
    assert_eq!(locked(&served.rig.engine.seen).len(), 7);
    served.finish();
}
