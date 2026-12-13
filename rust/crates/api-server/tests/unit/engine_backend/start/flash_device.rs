use std::mem;
use std::path::PathBuf;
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
