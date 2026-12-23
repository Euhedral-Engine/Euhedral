//! What the engine device tests share: the machine they run on, the three engines they run on, and a gate that holds a
//! request at a point the test chooses.
//!
//! An engine is reused by the next test only when its settings are equal (see `common::engine`), so each of the three
//! is one definition here, and a test takes its engine from [`Kind`]:
//! - [`Kind::Resident`]: every weight on the device, as many sequences as an 18 GiB budget holds (at least four), a
//!   context of 4096 tokens.
//! - [`Kind::Staged`]: projections staged through a ring, two sequences.
//! - [`Kind::Disk`]: part of the weights left in the artifact file, four sequences.
//!
//! All three prefill in chunks of [`common::PREFILL_CHUNK`], verify up to [`FORCED_ROWS`] rows a step, and run without
//! a prefix cache: a repeated prompt is prefilled again, whole, so a count of chunks is the prompt's. The prefix cache
//! has its own tests.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper: a failed unwrap is the failure"
)]
#![allow(clippy::print_stdout, reason = "a skipped test says why")]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::common::{self, Card};
use euhedral_inference_edrl::{ReadPlan, Region, TokenizerFooter, TokenizerSection};
use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    GenerationListener, GenerationOutcome, GenerationRequest, QuantumEvent, Speculation,
};
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, ByteSize, ModelSettings, Settings};
use euhedral_inference_tokenizer::Tokenizer;

/// The longest a device test waits for one hand-off or one gate; past it the test fails, naming what never happened.
/// It is shorter than the harness's guard on a held card, so a stalled test fails on its own message first.
pub const WAIT: Duration = Duration::from_secs(4 * 60);

/// The rows a sequence verifies in one step, at most, on every engine: more than the draft depth asks for.
pub const FORCED_ROWS: u32 = 8;

/// The sequences of the disk engine, and the fewest the resident one holds (its count is the plan's, see
/// [`RESIDENT_BUDGET`]).
pub const SEQUENCES: usize = 4;
pub const STAGED_SEQUENCES: usize = 2;

/// The context of the resident engine, and of the engines that run with part of the weights off the device.
pub const CONTEXT: u32 = 4096;
pub const LIMITED_CONTEXT: u32 = 2048;

/// Bytes the device is short of the resident need in the staged and disk runs: projections leave the device through a
/// ring.
const STAGED_SHORT: u64 = 1 << 30;

/// The device budget of the resident engine, whose sequence count is automatic: the count is what fits in it.
const RESIDENT_BUDGET: u64 = 18 << 30;

/// The bytes of the host arena the disk engine leaves in the artifact file: about 0.6 GiB.
const ON_DISK: u64 = 600 << 20;

/// The machine a device test runs on: the artifact and the native library.
pub struct Machine {
    pub artifact: PathBuf,
    pub library: PathBuf,
}

/// The machine, or `None` (the test skips) when a property is unset or the artifact is no file.
pub fn machine() -> Option<Machine> {
    let library = PathBuf::from(test_support::require_property("euhedral.cuda.library")?);
    let artifact = PathBuf::from(test_support::require_property("euhedral.qwen.rco-artifact")?);
    if !artifact.is_file() {
        println!("skipped: euhedral.qwen.rco-artifact names no file");
        return None;
    }
    Some(Machine { artifact, library })
}

/// The engines the generation tests run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Resident,
    Staged,
    Disk,
}

/// The settings of an engine of `kind`, and the device limit they were made with (none for the resident one).
fn settings_of(machine: &Machine, kind: Kind) -> (Settings, Option<u64>) {
    let mut settings = Settings::with_model(ModelSettings {
        artifact: machine.artifact.clone(),
        name: "test".to_string(),
    });
    settings.kernels.graphs.captures_per_view = 8;
    settings.batching.prefill_chunk_tokens = Auto::Value(common::PREFILL_CHUNK);
    settings.batching.forced_rows = FORCED_ROWS;
    settings.prefix_cache.size = ByteSize(0);
    let (context, sequences) = match kind {
        Kind::Resident => (CONTEXT, 0),
        Kind::Staged => (LIMITED_CONTEXT, STAGED_SEQUENCES),
        Kind::Disk => (LIMITED_CONTEXT, SEQUENCES),
    };
    settings.context.max_tokens = context;
    settings.batching.max_sequences = sequences as u32;
    if kind == Kind::Resident {
        common::limit_gpu(&mut settings, RESIDENT_BUDGET);
        return (settings, None);
    }
    let limit = common::limit_to_stage(&machine.library, &settings, STAGED_SHORT);
    common::limit_gpu(&mut settings, limit);
    if kind == Kind::Disk {
        let host = common::limit_to_disk(&machine.library, &settings, limit, ON_DISK);
        common::limit_host_weights(&mut settings, host);
    }
    (settings, Some(limit))
}

/// The settings of the engine of `kind`, made once: the limits they carry are computed from the card's state, and the
/// engine is reused only by settings that are equal.
pub fn settings(machine: &Machine, kind: Kind) -> &'static (Settings, Option<u64>) {
    static ENGINES: [OnceLock<(Settings, Option<u64>)>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    ENGINES[kind as usize].get_or_init(|| settings_of(machine, kind))
}

/// The engine of `kind`: the one a test before left running, when there is one. `None` (the test skips) when the plan
/// is not the forced one the staged and disk engines are made for.
pub fn engine(machine: &Machine, kind: Kind) -> Option<(Card, Arc<EngineRuntime>)> {
    let (settings, limit) = settings(machine, kind);
    let (card, runtime) = common::engine(settings, &machine.library);
    let forced = match (kind, limit) {
        (Kind::Resident, _) | (_, None) => true,
        (Kind::Staged, Some(limit)) => common::staged_through_a_ring(&runtime, *limit),
        (Kind::Disk, Some(limit)) => common::read_through_the_window(&runtime, *limit),
    };
    forced.then_some((card, runtime))
}

/// The resident engine.
pub fn resident(machine: &Machine) -> (Card, Arc<EngineRuntime>) {
    engine(machine, Kind::Resident).expect("the resident engine has no forced plan to miss")
}

fn read_range(file: &mut File, range: Range<u64>) -> Vec<u8> {
    file.seek(SeekFrom::Start(range.start)).unwrap();
    let mut bytes = vec![0; (range.end - range.start) as usize];
    file.read_exact(&mut bytes).unwrap();
    bytes
}

/// The tokenizer the artifact packages.
pub fn tokenizer(artifact: &Path) -> Tokenizer {
    let mut file = File::open(artifact).unwrap();
    let length = file.metadata().unwrap().len();
    let probe = ReadPlan::probe(length).unwrap();
    let footer = TokenizerFooter::parse(
        read_range(&mut file, probe.range(Region::TokenizerFooter).unwrap())
            .as_slice()
            .try_into()
            .unwrap(),
    )
    .unwrap()
    .expect("the artifact carries its tokenizer");
    let body = read_range(&mut file, footer.body_range(length).unwrap());
    Tokenizer::from_section(&TokenizerSection::parse(body, &footer).unwrap()).unwrap()
}

/// A door a request is held at until the test opens it. The waiter is a worker of the engine's lattice, which
/// `Handoff::wait` refuses, so it yields on a flag; the test thread, which opens it, never waits on the held request.
#[derive(Default)]
pub struct Gate(AtomicBool);

impl Gate {
    pub fn open(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// Waits until the gate opens; `false` when it did not within [`WAIT`].
    pub fn wait(&self) -> bool {
        let start = Instant::now();
        while !self.0.load(Ordering::Acquire) {
            if start.elapsed() > WAIT {
                return false;
            }
            thread::yield_now();
        }
        true
    }

    /// [`Gate::wait`], and the test fails when the gate never opened.
    pub fn pass(&self) {
        assert!(self.wait(), "the gate was never opened");
    }
}

/// Opens a gate when it is dropped, so a test that fails while requests wait at the gate lets them go and the engine
/// closes with the test.
pub struct Opening(pub Arc<Gate>);

impl Drop for Opening {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// A greedy request whose listener says when the generation reported `after` tokens and when it ended: for a test that
/// closes the engine with the request decoding.
pub struct Watcher {
    /// Sent once the generation has reported `after` tokens.
    pub reported: Arc<Handoff<()>>,
    /// Sent with the outcome, as the last call.
    pub done: Arc<Handoff<GenerationOutcome>>,
}

impl Watcher {
    /// The request of `prompt` for `max_tokens` tokens, and the hand-offs that report on it.
    pub fn request(prompt: Vec<u32>, max_tokens: u32, after: usize) -> (GenerationRequest, Watcher) {
        let (reported, done) = (Handoff::new(), Handoff::new());
        let request = GenerationRequest {
            prompt,
            max_tokens,
            stop_tokens: Vec::new(),
            speculation: Speculation::Off,
            sampling: SamplingConfig::greedy(0),
            constraint: None,
            listener: Box::new(Listener {
                tokens: 0,
                after,
                reported: Arc::clone(&reported),
                ended: false,
                done: Arc::clone(&done),
            }),
        };
        (request, Watcher { reported, done })
    }
}

struct Listener {
    tokens: usize,
    after: usize,
    reported: Arc<Handoff<()>>,
    ended: bool,
    done: Arc<Handoff<GenerationOutcome>>,
}

impl GenerationListener for Listener {
    fn prefill_done(&mut self, _at: Instant) {}

    fn quantum(&mut self, _event: QuantumEvent) {}

    fn token(&mut self, _id: u32, _at: Instant) {
        assert!(!self.ended, "no call follows `finished`");
        self.tokens += 1;
        if self.tokens == self.after {
            self.reported.send(());
        }
    }

    fn finished(&mut self, outcome: GenerationOutcome) {
        assert!(!self.ended, "`finished` is called once");
        self.ended = true;
        self.done.send(outcome);
    }
}
