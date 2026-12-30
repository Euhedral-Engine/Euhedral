use std::iter::repeat_n;
use std::mem;
use std::path::PathBuf;
use std::slice::from_ref;
use std::time::Instant;

use euhedral_inference_engine::generation::{GenerationListener, GenerationOutcome, QuantumEvent};
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, ByteSize, ModelSettings};

use super::*;

const WAIT: Duration = Duration::from_secs(40 * 60);
const GENERATION: Duration = Duration::from_secs(15 * 60);

/// `<|im_start|>user\nWhat is 17 times 23?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`, as the
/// artifact's tokenizer encodes it.
const PROMPT: [u32; 22] = [
    248_045, 846, 198, 3710, 369, 220, 16, 22, 2942, 220, 17, 18, 30, 248_046, 198, 248_045, 74_455, 198, 248_068, 271,
    248_069, 271,
];

struct Recorder {
    tokens: Vec<u32>,
    done: Arc<Handoff<(Vec<u32>, GenerationOutcome)>>,
}

impl GenerationListener for Recorder {
    fn prefill_done(&mut self, _at: Instant) {}

    fn token(&mut self, id: u32, _at: Instant) {
        self.tokens.push(id);
    }

    fn quantum(&mut self, _event: QuantumEvent) {}

    fn finished(&mut self, outcome: GenerationOutcome) {
        self.done.send((mem::take(&mut self.tokens), outcome));
    }
}

fn run(engine: &dyn Engine, prompt: &[u32], wanted: u32, stops: &[u32]) -> (Vec<u32>, GenerationOutcome) {
    let done = Handoff::new();
    let request = EngineRequest {
        prompt: prompt.to_vec(),
        max_tokens: wanted,
        stop_tokens: stops.to_vec(),
        speculation: engine.speculation(),
        sampling: SamplingConfig::greedy(0),
        constraint: None,
        listener: Box::new(Recorder {
            tokens: Vec::new(),
            done: Arc::clone(&done),
        }),
    };
    engine
        .generate(request, CancelHandle::default())
        .expect("the engine takes the generation");
    done.wait(GENERATION).expect("the generation never finished")
}

#[test]
#[ignore = "needs a GPU, the native library and the Flash-Next artifact"]
fn the_server_serves_the_flash_next_artifact_with_the_same_greedy_tokens_every_time() {
    let Some(library) = test_support::require_property("euhedral.cuda.library") else {
        return;
    };
    let Some(artifact) = test_support::require_property("euhedral.qwen4.artifact") else {
        return;
    };
    let mut settings = Settings::with_model(ModelSettings {
        artifact: PathBuf::from(artifact),
        name: "flash".to_owned(),
    });
    settings.context.max_tokens = 4096;
    settings.memory.host_limit = Auto::Value(ByteSize::mib(24_000));
    let host = begin_start(&settings, Path::new(&library), None)
        .expect("the start begins")
        .wait(WAIT)
        .expect("the engine starts");
    assert!(
        host.runtime().is_none(),
        "the start did not dispatch to the Flash-Next engine"
    );
    let engine = Arc::clone(&host.backend.engine);
    let stops = host.backend.codec.stop_tokens();
    assert!(
        stops.contains(&248_044) && stops.contains(&248_046),
        "the model's end tokens: {stops:?}"
    );
    assert_eq!(engine.report().family, "flash-next");

    let (first, outcome) = run(engine.as_ref(), &PROMPT, 32, &stops);
    println!("first: {first:?} {:?}", outcome.reason);
    let (second, _) = run(engine.as_ref(), &PROMPT, 32, &stops);
    assert!(!first.is_empty(), "no token was generated");
    assert_eq!(first, second, "the same prompt generated different tokens");

    host.shutdown(Duration::from_secs(120)).expect("the engine stops");
}

use crate::backend::{
    Backend, BackendError, EncodedPrompt, Generation, GenerationConfig, GenerationResult, OutputSpec, TextListener,
};

type RelayReceipt = (usize, usize, Result<GenerationResult, BackendError>);

struct RelayWitness {
    generation: Arc<dyn Generation>,
    done: Arc<Handoff<RelayReceipt>>,
    first_cached: Option<usize>,
    quanta: usize,
    cancel_after_prefill: bool,
}

impl TextListener for RelayWitness {
    fn text(&mut self, _text: &str) {}

    fn prefilled(&mut self) {
        self.quanta += 1;
        self.first_cached
            .get_or_insert_with(|| self.generation.cached_prompt_tokens());
        if self.cancel_after_prefill {
            self.generation.cancel();
        }
    }

    fn finished(&mut self, result: Result<GenerationResult, BackendError>) {
        self.done.send((self.first_cached.unwrap_or(0), self.quanta, result));
    }
}

fn relay_result(backend: &EngineBackend, prompt: &[u32], cancel_after_prefill: bool) -> RelayReceipt {
    let generation = backend
        .open_generation(GenerationConfig::greedy(0), OutputSpec::text())
        .unwrap();
    let done = Handoff::new();
    let witness = RelayWitness {
        generation: Arc::clone(&generation),
        done: Arc::clone(&done),
        first_cached: None,
        quanta: 0,
        cancel_after_prefill,
    };
    generation.generate(
        EncodedPrompt {
            text: String::new(),
            token_ids: prompt.to_vec(),
        },
        2,
        Box::new(witness),
    );
    done.wait(GENERATION).expect("the relay never finished")
}

fn relay_run(backend: &EngineBackend, prompt: &[u32], cancel_after_prefill: bool) -> (usize, usize, GenerationResult) {
    let (live, quanta, result) = relay_result(backend, prompt, cancel_after_prefill);
    (live, quanta, result.expect("the relay produced a result"))
}

fn checkpoint_proof_prompts(codec: &dyn Codec, width: usize, rows: usize) -> (Vec<u32>, Vec<u32>) {
    use euhedral_inference_tokenizer::template::{ContentPart, Message};

    const QUESTION: &str = "What is 1+1?";
    const EDIT: &str = "What is 1+2?";
    const FINAL_TURN: usize = 17;
    const PADDING: &str = " .";

    let encode = |messages: Vec<Message>| {
        codec
            .encode_qwen4_prompt(
                &TemplateInput {
                    messages,
                    tools: Vec::new(),
                },
                &TemplateOptions::THINKING_DISABLED,
            )
            .expect("valid Qwen4 chat template")
            .token_ids
    };
    let final_turn = |history: &[Message], question: &str| {
        let mut messages = history.to_vec();
        messages.push(Message::user(question));
        encode(messages)
    };

    const INSTRUCTION: &str = "Respond to the final arithmetic question with only the number.";
    let prefix = Message::system(INSTRUCTION);
    let extra = Message::System(Vec::new());
    let system_rows = final_turn(from_ref(&prefix), QUESTION).len() - FINAL_TURN;
    let extra_rows = final_turn(&[prefix.clone(), extra.clone()], QUESTION).len() - FINAL_TURN - system_rows;
    let [padding] = codec
        .encode(PADDING)
        .expect("ordinary padding token")
        .try_into()
        .expect("single padding ID");
    assert!(!qwen4::is_control_id(padding));
    let padding_parts = |count| repeat_n(ContentPart::Text(PADDING.to_owned()), count);
    let mut prefix_parts = vec![ContentPart::Text(INSTRUCTION.to_owned())];
    prefix_parts.extend(padding_parts(width - system_rows));
    let mut history = vec![Message::System(prefix_parts)];
    let suffix_history = rows - width - FINAL_TURN;
    if suffix_history > 0 {
        assert!(suffix_history >= extra_rows);
        history.push(Message::System(padding_parts(suffix_history - extra_rows).collect()));
    }

    let prompt = final_turn(&history, QUESTION);
    let edited = final_turn(&history, EDIT);
    assert_eq!(prompt.len(), rows);
    assert_eq!(edited.len(), rows);
    let changes: Vec<_> = prompt
        .iter()
        .zip(&edited)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .collect();
    assert_eq!(changes, [(rows - 9, (&16, &17))]);
    assert_eq!(&prompt[width - 2..width], &[248_046, 198]);
    assert_eq!(prompt[width], 248_045);
    assert!(prompt.ends_with(&[248_068, THINK_END_ID]));
    (prompt, edited)
}

#[test]
#[ignore = "needs a GPU, the native library and the Qwen4 MoE artifact"]
fn the_qwen4_server_restores_only_its_confirmed_prompt_checkpoint() {
    use euhedral_inference_settings::{KvFormat, SpeculationMode};

    let intent = test_support::test_setting("euhedral.qwen4.prefix.proof-width");
    let library = test_support::require_property("euhedral.cuda.library");
    let artifact = test_support::require_property("euhedral.qwen4.artifact");
    let (Some(library), Some(artifact)) = (library, artifact) else {
        assert!(
            intent.is_none(),
            "a requested Flash prefix proof requires the CUDA library and Qwen4 artifact"
        );
        return;
    };
    let (width, setting, prompt_rows) = match intent.as_deref() {
        None | Some("4096") => (4096, Auto::Value(4096), 4113),
        Some("259") => (259, Auto::Value(259), 522),
        Some("auto-7936") => (7936, Auto::Auto, 7953),
        Some(other) => panic!("unexpected Qwen4 prefix proof width {other}"),
    };

    let mut settings = Settings::with_model(ModelSettings {
        artifact: PathBuf::from(artifact),
        name: "qwen4-prefix".to_owned(),
    });
    settings.context.max_tokens = 8192;
    settings.context.kv_cache_format = Auto::Value(KvFormat::Fp8);
    settings.batching.prefill_chunk_tokens = setting;
    settings.memory.gpu_limit = Auto::Value(ByteSize::gib(28));
    settings.memory.host_limit = Auto::Value(ByteSize::gib(12));
    settings.speculation.mode = SpeculationMode::None;
    settings.flash_prefix_single_tenant = true;
    settings.prefix_cache.size = ByteSize::mib(256);

    let host = begin_start(&settings, Path::new(&library), None)
        .expect("startup begins")
        .wait(WAIT)
        .expect("Qwen4 starts with one checkpoint");
    let Held::Flash { runtime, .. } = &host.held else {
        panic!("expected the Qwen4 engine");
    };
    let trusted = host.backend();
    let server = |prefix_scope| {
        let engine = Arc::new(FlashServing {
            runtime: Arc::downgrade(runtime),
            prefix_scope,
            artifact: None,
            context_length: runtime.context_tokens(),
            vocabulary_size: runtime.vocabulary_size(),
        });
        EngineBackend::new(
            engine,
            Arc::clone(&trusted.codec),
            Arc::clone(&trusted.sink),
            "second-server".into(),
        )
        .unwrap()
    };
    let ordinary = server(None);
    let other = server(runtime.trusted_prefix_scope());
    let (prompt, different_suffix) = checkpoint_proof_prompts(trusted.codec.as_ref(), width, prompt_rows);

    let (live, cold_quanta, expected) = relay_run(&ordinary, &prompt, false);
    assert_eq!(live, 0);
    assert_eq!(expected.cached_prompt_tokens, 0);
    assert!(!expected.token_ids.is_empty());

    let (live, _, captured) = relay_run(&trusted, &prompt, false);
    assert_eq!(captured, expected);
    assert_eq!(live, 0);

    // Fail after the ordinary owner lane has reserved real KV rows, and wait for its marked preparation to retire.
    let retired = runtime
        .test_refuse_next_preparation()
        .expect("an idle Flash owner accepts the preparation probe");
    let (live, quanta, failed) = relay_result(&ordinary, &prompt, false);
    assert_eq!(live, 0);
    assert_eq!(quanta, 0);
    assert!(matches!(failed, Err(BackendError::Failed(reason)) if reason.contains("refused after reserving")));
    assert_eq!(retired.wait(GENERATION), Ok(true));

    let (live, hit_quanta, restored) = relay_run(&trusted, &prompt, false);
    assert_eq!(restored.token_ids, expected.token_ids);
    assert_eq!(live, width);
    assert_eq!(restored.cached_prompt_tokens, width);
    assert_eq!(cold_quanta, hit_quanta + 1);
    if width == 259 {
        assert_eq!(
            cold_quanta, 3,
            "the prompt crosses the next page and indexer block after restore"
        );
        let tails = runtime
            .test_checkpoint_tail_slots()
            .expect("confirmed device tail addresses");
        assert_eq!(tails, (1, 1));
        println!("confirmed raw QSA slots: capture {}, restore {}", tails.0, tails.1);
    }

    let (live, _, suffix_expected) = relay_run(&ordinary, &different_suffix, false);
    assert_eq!(live, 0);
    assert_eq!(suffix_expected.cached_prompt_tokens, 0);
    assert_ne!(
        suffix_expected.token_ids, expected.token_ids,
        "the edited user digit changes the answer"
    );
    let (live, suffix_quanta, suffix_restored) = relay_run(&trusted, &different_suffix, false);
    assert_eq!(suffix_restored.token_ids, suffix_expected.token_ids);
    assert_eq!(live, width);
    assert_eq!(suffix_restored.cached_prompt_tokens, width);
    assert_eq!(cold_quanta, prompt_rows.div_ceil(width));
    assert_eq!(cold_quanta, suffix_quanta + 1);
    println!(
        "confirmed checkpoint {width} of {prompt_rows} rows, edited live {live}, final {}, original IDs {:?}, edited IDs {:?}",
        suffix_restored.cached_prompt_tokens, expected.token_ids, suffix_restored.token_ids
    );

    // The odd-tail path cancels during an unscored suffix chunk after the confirmed restore.
    let cancelled = usize::from(width == 259);
    if cancelled != 0 {
        let (live, _, result) = relay_run(&trusted, &different_suffix, true);
        assert!(result.token_ids.is_empty());
        assert_eq!(live, width);
        assert_eq!(result.cached_prompt_tokens, width);
    }

    let (live, _, isolated) = relay_run(&other, &prompt, false);
    assert_eq!(isolated, expected);
    assert_eq!(live, 0);
    let (live, _, replaced) = relay_run(&trusted, &prompt, false);
    assert_eq!(replaced, expected);
    assert_eq!(live, 0);

    let report = trusted
        .engine
        .report()
        .prefix_cache
        .expect("sharing publishes its counters");
    assert_eq!(report.lookups, (5 + cancelled) as u64);
    assert_eq!(report.hits, (2 + cancelled) as u64);
    assert_eq!(report.restored_tokens, (width * (2 + cancelled)) as u64);
    assert_eq!(report.captures, 3);
    assert_eq!(report.evictions, 2);
    assert_eq!(report.nodes, 1);
    assert_eq!(report.used_bytes, report.capacity_bytes);
    host.shutdown(Duration::from_secs(30)).expect("all copies retired");
}
