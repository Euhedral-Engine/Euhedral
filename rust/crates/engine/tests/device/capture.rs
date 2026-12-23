//! Captured quanta on a GPU: the plan's stage graphs run on a lattice, with and without CUDA graphs. The tests are
//! `#[ignore]`d and run locally in a memory-capped scope:
//! `systemd-run --user --scope -p MemoryMax=16G cargo test -p euhedral-inference-engine --test device -- --ignored capture::`.
//!
//! The model is the first four layers of the RCO artifact (three GDN layers and one full-attention layer), its MTP
//! layer, heads and embedding, loaded object by object from the artifact named by `euhedral.qwen.rco-artifact`; the
//! library comes from `euhedral.cuda.library`. A test skips with a message when either is absent. The test thread is
//! the sequence's owner: it reserves the cache rows, uploads the input record, starts a quantum, waits for its
//! retirement and reads the results.

#![allow(clippy::print_stderr, reason = "a test reports what it skipped")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, waiting calls: the test thread waits on hand-offs and copies device memory to check results"
)]
#![allow(clippy::print_stdout, reason = "a test reports what it measured")]

use crate::reduced::{LAYERS, World, library, reduced_config};
use crate::typed;

use typed::Typed;

use crate::common;

use common::Card;

use std::fmt::Display;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use euhedral_gpu::{GraphStats, Ran};
use euhedral_graph::{LanePool, Marker, QuantumOutcome};
use euhedral_inference_cuda::released::ReleasedBuffers;
use euhedral_inference_cuda::{CudaError, CudaLibrary, DeviceBuffer, LaneOps, PinnedPool, SubmitMode};
use euhedral_inference_engine::plan::View;
use euhedral_inference_engine::quantum::{CaptureKey, Executor};
use euhedral_inference_engine::stages::attention::KvSource;
use euhedral_inference_engine::stages::sampling::{RowReadback, SelectedRows, SelectionPool};
use euhedral_inference_engine::stages::{
    DenseQuantum, DraftSeed, DraftTokenWrite, InputRecordRef, LaneTable, QuantumKind, SequenceRefs,
};
use euhedral_inference_engine::state::{ReserveEpochError, SequenceState};
use euhedral_inference_model::config::{LayerKind, ModelConfig};
use euhedral_inference_model::dflash2::Dflash2Config;
use euhedral_inference_model::state::SequenceDevice;
use euhedral_inference_model::state::attention::{AttentionScratch, DrafterBuffers};
use euhedral_inference_model::state::gdn::GdnStates;
use euhedral_inference_model::state::kv::{KvCache, KvRetained};
use euhedral_inference_model::workspace::Workspace;
use euhedral_inference_model::workspace_layout::{BufferSlot, WorkspaceRows};
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::KvFormat;

/// The most steps a world runs.
const MAX_STEPS: usize = 512;

/// A retired quantum and how it ended.
type Retired = (DenseQuantum, QuantumOutcome);

/// The longest a device test waits for one retirement; past it the test fails.
const WAIT: Duration = Duration::from_secs(20 * 60);

/// Where the retirements of one executor are handed to the test thread: step `i` waits on join `i`.
struct Steps {
    joins: Vec<OnceLock<Arc<Handoff<Retired>>>>,
    retired: AtomicUsize,
}

impl Steps {
    fn new() -> Arc<Steps> {
        Arc::new(Steps {
            joins: (0..MAX_STEPS).map(|_| OnceLock::new()).collect(),
            retired: AtomicUsize::new(0),
        })
    }

    /// Arms step `index` and returns what waits for its retirement.
    fn arm(&self, index: usize) -> Arc<Handoff<Retired>> {
        let waiting = Handoff::new();
        assert!(self.joins[index].set(Arc::clone(&waiting)).is_ok());
        waiting
    }
}

/// What one step left behind.
#[derive(Debug, PartialEq, Eq)]
pub struct Outcome {
    pub keys: Vec<u64>,
    pub logits: Vec<u8>,
}

/// A step of a sequence.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    Prefill(usize),
    Decode,
    /// A verification of `rows` rows of which `commit` are accepted.
    Verify {
        rows: usize,
        commit: usize,
    },
    Draft,
}

fn token(position: u64) -> u32 {
    ((position * 7919 + 13) % 200_000) as u32
}

/// A quantum built for a step, with what the owner keeps until it retires.
struct Built {
    quantum: DenseQuantum,
    step: Step,
    start: u64,
    drafting: bool,
    logits_rows: usize,
    retained: KvRetained,
}

/// One sequence on a world: its state and the executor, with the graph cache, that runs it.
pub struct Run {
    pub sequence: SequenceState,
    executor: Executor,
    steps: Arc<Steps>,
    started: usize,
    base_next: u64,
    mtp_next: u64,
    /// The row of the seed rows a draft reads: the last row of the last prompt quantum, which no cut moves.
    seed_row: u64,
    /// Rows each GDN layer replays first, from a partial acceptance.
    replay: Vec<u32>,
    ids: DeviceBuffer,
    /// Quanta that ran as one launch of a recorded graph: decode, verification, draft.
    replayed: [usize; 3],
    /// Quanta that recorded a graph as they ran.
    recorded: usize,
    /// Quanta that had a capture key.
    keyed: usize,
    /// Whether decode and verification quanta launch their kernels programmatically (the setting `quantum.mode.pdl`).
    pdl: bool,
}

impl Run {
    /// A run whose cache keeps `captures` graphs for each view; with 0 every quantum runs stage by stage.
    pub fn new(world: &World, captures: usize) -> Run {
        let steps = Steps::new();
        let again = Arc::clone(&steps);
        let executor = Executor::new(
            Arc::clone(&world.plan),
            &world.seat,
            world.plan.fan_out_width(),
            Arc::clone(&world.typed.gpu),
            captures,
            move |quantum, outcome| {
                let index = again.retired.fetch_add(1, Ordering::AcqRel);
                again.joins[index].get().expect("armed").send((quantum, outcome));
            },
        )
        .unwrap();
        let ids_bytes: Vec<u8> = (0..131_072u32).flat_map(|row| (row * 2).to_ne_bytes()).collect();
        let ids = {
            let buffer = DeviceBuffer::alloc(&world.library, ids_bytes.len()).unwrap();
            world.on_owner_host(|| buffer.copy_from_host(0, &ids_bytes)).unwrap();
            buffer
        };
        Run {
            sequence: world.sequence(),
            executor,
            steps,
            started: 0,
            base_next: 0,
            mtp_next: 0,
            seed_row: 0,
            replay: Vec::new(),
            ids,
            replayed: [0; 3],
            recorded: 0,
            keyed: 0,
            pdl: true,
        }
    }

    /// Prefills the base cache up to `position` in quanta of at most 256 rows.
    fn prefill_to(&mut self, world: &World, position: u64) {
        while self.base_next < position {
            let rows = (position - self.base_next).min(256) as usize;
            self.step(world, Step::Prefill(rows));
        }
    }

    /// Reserves, uploads the input record and builds the quantum of `step`; nothing runs yet.
    fn build(&mut self, world: &World, step: Step) -> Built {
        let config = &world.config;
        let (kind, rows) = match step {
            Step::Prefill(rows) => (QuantumKind::Prefill, rows),
            Step::Decode => (QuantumKind::Decode, 1),
            Step::Verify { rows, .. } => (QuantumKind::Verify, rows),
            Step::Draft => (QuantumKind::Draft, 1),
        };
        let drafting = kind == QuantumKind::Draft;
        let start = if drafting { self.mtp_next } else { self.base_next };
        // The owner reserves the rows the quantum appends, and records the marker of that work.
        let mut retained = KvRetained::default();
        let marker = {
            let cache = if drafting {
                self.sequence.mtp_kv.as_mut().unwrap()
            } else {
                &mut self.sequence.kv
            };
            let ((), marker) =
                world.submit_owner(|lane| cache.reserve(lane, &world.pinned, start, rows as u64, &mut retained));
            cache.appended(rows as u64).unwrap();
            marker
        };
        let replay = if matches!(kind, QuantumKind::Verify | QuantumKind::Decode) {
            mem::take(&mut self.replay)
        } else {
            Vec::new()
        };
        let source = if drafting { KvSource::Mtp } else { KvSource::Base };
        let refs: SequenceRefs = self
            .sequence
            .refs(source)
            .unwrap()
            .ordered_after(marker, &world.pool)
            .with_replay_rows(replay);
        let mode = SubmitMode {
            pdl: self.pdl && matches!(kind, QuantumKind::Decode | QuantumKind::Verify) && start < 1024,
            row_exact: kind == QuantumKind::Verify,
            prompt: kind == QuantumKind::Prefill,
        };
        let tokens: Vec<u32> = (0..rows as u64).map(|row| token(start + row)).collect();
        let mut quantum = DenseQuantum::new(
            kind,
            rows,
            InputRecordRef::new(start),
            Arc::clone(&world.workspace),
            refs,
            mode,
            Arc::clone(config),
            world.table.clone(),
        )
        .unwrap()
        .with_tokens(tokens)
        .unwrap();
        let logits_rows = if kind == QuantumKind::Prefill {
            0
        } else {
            quantum.logits_rows()
        };
        quantum = quantum.with_logits_rows(logits_rows).unwrap();
        if logits_rows > 0 {
            quantum = quantum.with_selection_lease(self.sequence.selections.acquire().unwrap());
        }
        let draft = self.sequence.device.scratch.draft().unwrap();
        if kind == QuantumKind::Prefill {
            quantum = quantum.seeding_draft().unwrap();
        }
        if drafting {
            // A recursive draft seeds from the same row every time, so its key repeats.
            let row_bytes = config.hidden_size as u64 * 2;
            quantum = quantum
                .with_draft_seed(DraftSeed::Address(
                    draft.seed_rows.ptr().offset(self.seed_row * row_bytes),
                ))
                .unwrap()
                .with_draft_token_write(DraftTokenWrite {
                    slot: 1,
                    ids: self.ids.ptr(),
                })
                .unwrap();
        }
        // The input record's upload, ahead of the quantum's first stage.
        let ((), prepared) = world.submit_owner(|lane| quantum.prepare(&world.pinned, lane));
        quantum.prepared_after(prepared);
        Built {
            quantum,
            step,
            start,
            drafting,
            logits_rows,
            retained,
        }
    }

    /// Runs one step to its retirement and reads what it left.
    pub fn step(&mut self, world: &World, step: Step) -> Outcome {
        let built = self.build(world, step);
        self.run(world, built)
    }

    fn run(&mut self, world: &World, built: Built) -> Outcome {
        let Built {
            quantum,
            step,
            start,
            drafting,
            logits_rows,
            retained,
        } = built;
        let config = &world.config;
        self.keyed += usize::from(quantum.capture_key().is_some());
        let waiting = self.steps.arm(self.started);
        self.started += 1;
        let started = self
            .executor
            .start(quantum, Arc::new(AtomicBool::new(false)), &[])
            .unwrap();
        // Nothing is chained to this quantum: its reference is not held, or it would never retire.
        drop(started);
        let (quantum, outcome) = waiting.wait(WAIT).expect("the quantum retires");
        assert_eq!(outcome, QuantumOutcome::Completed, "{step:?} at {start}");
        let kind_index = match step {
            Step::Decode => Some(0),
            Step::Verify { .. } => Some(1),
            Step::Draft => Some(2),
            Step::Prefill(_) => None,
        };
        let ran = quantum.graph_run();
        if let (Some(Ran::Replayed), Some(index)) = (ran, kind_index) {
            self.replayed[index] += 1;
        }
        self.recorded += usize::from(matches!(ran, Some(Ran::Recorded | Ran::Rerecorded)));

        let keys: Vec<u64> = (0..logits_rows)
            .map(|row| quantum.selection().unwrap().key(row).unwrap())
            .collect();
        let width = if drafting { 131_072 } else { config.vocab_size };
        let logits = if logits_rows == 0 {
            Vec::new()
        } else {
            let row_bytes = config.vocab_size * 2;
            let mut out = Vec::new();
            for row in 0..logits_rows {
                out.extend(world.download(world.workspace.buffer(BufferSlot::Logits), row * row_bytes, width * 2));
            }
            out
        };
        // The device work retired: the frontiers move.
        match step {
            Step::Prefill(rows) => {
                self.sequence.kv.commit(rows as u64).unwrap();
                self.base_next += rows as u64;
                self.seed_row = rows as u64 - 1;
            }
            Step::Decode => {
                self.sequence.kv.commit(1).unwrap();
                self.base_next += 1;
            }
            Step::Verify { rows, commit } => {
                self.sequence.kv.commit_prefix(commit as u64).unwrap();
                self.base_next += commit as u64;
                if commit < rows {
                    // The state ran past the accepted rows: the next quantum replays them.
                    self.replay = config
                        .layer_kinds
                        .iter()
                        .map(|kind| {
                            if *kind == LayerKind::GatedDeltaNet {
                                commit as u32
                            } else {
                                0
                            }
                        })
                        .collect();
                }
            }
            Step::Draft => {
                self.sequence.mtp_kv.as_mut().unwrap().commit(1).unwrap();
                self.mtp_next += 1;
            }
        }
        drop(quantum);
        drop(retained);
        Outcome { keys, logits }
    }

    /// Ends the run: the sequence closes with no quantum in flight, and its graphs go with the executor.
    pub fn close(self, world: &World) {
        let Run { sequence, executor, .. } = self;
        executor.drain_graphs();
        executor.clear_graphs();
        drop(executor);
        sequence.close().unwrap();
        world.typed.sync();
    }

    /// The GDN states, layer by layer.
    pub fn gdn_state(&self, world: &World) -> Vec<Vec<u8>> {
        (0..LAYERS)
            .filter_map(|layer| self.sequence.device.gdn.layer(layer))
            .flat_map(|state| [state.convolution(), state.recurrent()])
            .map(|buffer| world.download(buffer, 0, buffer.bytes()))
            .collect()
    }
}

/// The steps both runs take: a prompt, decode, verifications of several widths with a partial acceptance, and drafts.
fn scenario() -> Vec<Step> {
    let mut steps = vec![Step::Prefill(16)];
    steps.extend([Step::Decode; 6]);
    steps.extend([Step::Verify { rows: 3, commit: 3 }; 4]);
    steps.extend([Step::Verify { rows: 5, commit: 2 }]);
    // The next quantum replays the two accepted rows first.
    steps.extend([Step::Decode; 4]);
    steps.extend([Step::Verify { rows: 5, commit: 5 }; 3]);
    steps.extend([Step::Verify { rows: 2, commit: 2 }; 3]);
    steps.extend([Step::Draft; 6]);
    steps.extend([Step::Decode; 3]);
    steps
}

/// Runs `steps` on a stage-by-stage run and on a captured one and asserts that every step selects the same tokens and
/// leaves bitwise equal logits; the GDN states are equal at the end. Returns the two runs.
fn compare(world: &World, before: impl Fn(&mut Run), steps: &[Step]) -> (Run, Run) {
    let mut reference = Run::new(world, 0);
    let mut captured = Run::new(world, 8);
    before(&mut reference);
    before(&mut captured);
    for (index, step) in steps.iter().copied().enumerate() {
        let wanted = reference.step(world, step);
        let actual = captured.step(world, step);
        if !matches!(step, Step::Prefill(_)) {
            assert!(
                wanted.keys.iter().all(|key| *key != 0),
                "step {index} {step:?}: the reference selected nothing"
            );
        }
        assert_eq!(actual.keys, wanted.keys, "step {index} {step:?}: the selected tokens");
        assert!(
            actual.logits == wanted.logits,
            "step {index} {step:?}: the logits are bitwise equal"
        );
    }
    assert!(
        reference.gdn_state(world) == captured.gdn_state(world),
        "the GDN states are bitwise equal"
    );
    assert_eq!(reference.replayed, [0; 3], "the reference never replays");
    assert_eq!(reference.recorded, 0, "the reference never records");
    assert_eq!(
        reference.executor.graph_stats(),
        GraphStats::default(),
        "a cache that keeps no graphs counts nothing"
    );
    (reference, captured)
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn replay_equals_stage_by_stage() {
    let _card = common::card();
    let Some(world) = World::open() else { return };
    assert!(
        world.plan.fan_out_width() >= 2,
        "the stage-by-stage quanta run on several lanes and must retire"
    );
    let (reference, captured) = compare(&world, |_| (), &scenario());
    // A key runs as a body directly on its first sight, is recorded (and run as the recording) on its second and
    // replayed from the third. Decode: 4 at positions 16 to 21, 3 after the replayed rows at 34 to 36, 1 at the next
    // span. Verification: rows 3 at 22 to 31 twice, rows 5 and rows 2 once each (the 5-row quanta cross a span).
    // Drafts: the first reserves the MTP cache's first page and has no key, then 3 replays after the sight and the
    // recording.
    let [decode, verify, draft] = captured.replayed;
    assert_eq!(
        [decode, verify, draft],
        [8, 3, 3],
        "replays of decode, verification and draft quanta"
    );
    assert_eq!(captured.recorded, 7, "graphs recorded as their keys' second sights");
    let stats = captured.executor.graph_stats();
    assert_eq!(stats.replays as usize, decode + verify + draft, "{stats:?}");
    assert_eq!(stats.records as usize, captured.recorded, "{stats:?}");
    assert_eq!(
        stats.records + stats.replays + stats.directs,
        captured.keyed as u64,
        "every keyed quantum ran as a body: {stats:?}"
    );
    assert_eq!(
        (
            stats.rerecords,
            stats.failed_records,
            stats.failed_rerecords,
            stats.unrecordable_keys
        ),
        (0, 0, 0, 0),
        "{stats:?}"
    );
    assert_eq!(
        captured.executor.graphs().0 as u64,
        stats.records,
        "the cache holds every graph it recorded"
    );
    println!(
        "{} quanta, {} keyed, replayed {:?} (decode, verification, draft), {} recorded",
        scenario().len(),
        captured.keyed,
        captured.replayed,
        captured.recorded
    );
    captured.close(&world);
    reference.close(&world);
    world.close();
}

/// Past 2048 keys decode takes the three-warp GQA kernel, 3 rows the row twin (the fused verifier needs 16384 keys),
/// 5 rows the fused verifier (from 2048 keys): replayed, each equals its stages bit for bit.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn replay_equals_stage_by_stage_for_a_verification_twin_the_fused_verifier_and_deep_decode() {
    let _card = common::card();
    let Some(world) = World::open() else { return };
    let mut steps = vec![Step::Decode; 5];
    for rows in [3usize, 5] {
        steps.extend([Step::Verify { rows, commit: rows }; 5]);
    }
    steps.extend([Step::Decode; 2]);
    let (reference, captured) = compare(&world, |run| run.prefill_to(&world, 2100), &steps);
    assert!(captured.base_next > 2048);
    let [decode, verify, _] = captured.replayed;
    assert!(decode >= 4, "deep decode replays: {:?}", captured.replayed);
    assert!(
        verify >= 4,
        "the twin and the fused verifier replay: {:?}",
        captured.replayed
    );
    captured.close(&world);
    reference.close(&world);
    world.close();
}

/// Runs `steps` on a stage-by-stage run with programmatic launch `pdl`; returns what every step selected and left in the
/// logits, and the GDN states at the end.
fn trace(world: &World, pdl: bool, steps: &[Step]) -> (Vec<Outcome>, Vec<Vec<u8>>) {
    let mut run = Run::new(world, 0);
    run.pdl = pdl;
    let outcomes: Vec<Outcome> = steps.iter().map(|step| run.step(world, *step)).collect();
    let states = run.gdn_state(world);
    run.close(world);
    (outcomes, states)
}

/// A kernel that overlaps its predecessor without waiting for it reads stale data on some runs: twenty runs with
/// programmatic launch and twenty without must leave bit-for-bit the same keys, logits and states.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn decode_with_programmatic_launch_equals_without_bit_for_bit() {
    const RUNS: usize = 20;
    let _card = common::card();
    let Some(world) = World::open() else { return };
    let steps = scenario();
    let (wanted, wanted_states) = trace(&world, false, &steps);
    for (index, step) in steps.iter().enumerate() {
        if !matches!(step, Step::Prefill(_)) {
            assert!(
                wanted[index].keys.iter().all(|key| *key != 0),
                "step {index} {step:?}: the reference selected nothing"
            );
        }
    }
    // The runs without are the reference's repeats: one is enough; the launches that overlap are the ones with.
    for (pdl, name, runs) in [(false, "without", 2), (true, "with", RUNS)] {
        for run in 0..runs {
            if !pdl && run == 0 {
                continue;
            }
            let (actual, states) = trace(&world, pdl, &steps);
            for (index, step) in steps.iter().enumerate() {
                assert_eq!(
                    actual[index].keys, wanted[index].keys,
                    "{name} programmatic launch, run {run}, step {index} {step:?}: the selected tokens"
                );
                assert!(
                    actual[index].logits == wanted[index].logits,
                    "{name} programmatic launch, run {run}, step {index} {step:?}: the logits are bitwise equal"
                );
            }
            assert!(
                states == wanted_states,
                "{name} programmatic launch, run {run}: the GDN states are bitwise equal"
            );
        }
    }
    world.close();
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_key_runs_direct_once_is_recorded_once_and_is_then_replayed() {
    let _card = common::card();
    let Some(world) = World::open() else { return };
    let mut run = Run::new(&world, 8);
    run.step(&world, Step::Prefill(16));
    let counted = |run: &Run| {
        let stats = run.executor.graph_stats();
        (stats.directs, stats.records, stats.replays)
    };
    let mut digests = Vec::new();
    for (expected, recorded) in [
        ((1, 0, 0), false),
        ((1, 1, 0), false),
        ((1, 1, 1), true),
        ((1, 1, 2), true),
    ] {
        let built = run.build(&world, Step::Decode);
        let digest = built.quantum.capture_key().expect("the quantum has a key").digest();
        assert_eq!(
            run.executor.has_graph(digest),
            recorded,
            "before the quantum of {expected:?}"
        );
        digests.push(digest);
        run.run(&world, built);
        assert_eq!(counted(&run), expected);
    }
    assert!(
        digests.iter().all(|digest| *digest == digests[0]),
        "one key for the positions of a span"
    );
    assert_eq!(run.executor.graphs().0, 1);
    run.close(&world);
    world.close();
}

/// A light world: a lane, a workspace and a sequence, no weights and no lattice.
struct Light {
    library: Arc<CudaLibrary>,
    typed: Typed,
    pool: Arc<LanePool>,
    table: LaneTable,
    pinned: Arc<PinnedPool>,
    released: Arc<ReleasedBuffers>,
    config: Arc<ModelConfig>,
    workspace: Arc<Workspace>,
    /// The card, held until the world is gone (see [`World`]).
    _card: Card,
}

fn light() -> Option<Light> {
    let card = common::card();
    let library = library()?;
    let config = reduced_config();
    let typed = Typed::plain(&library, 1, 1024);
    let workspace = Arc::new(
        Workspace::allocate(
            &library,
            &config,
            WorkspaceRows {
                rows: 8,
                logits_rows: 8,
            },
            &[],
        )
        .unwrap(),
    );
    Some(Light {
        table: typed.table.clone(),
        pool: Arc::clone(&typed.queues),
        pinned: PinnedPool::new(&library, 16 << 20),
        released: Arc::new(ReleasedBuffers::new()),
        library,
        typed,
        config,
        workspace,
        _card: card,
    })
}

impl Light {
    /// Queues `work` as one submission of the lane, waits for it and returns its marker.
    fn on_lane<T, E: Display>(&self, work: impl FnOnce(&mut dyn LaneOps) -> Result<T, E>) -> (T, Marker) {
        let made = self.table.submit_ops(self.typed.lane(0), false, work).unwrap();
        self.typed.sync();
        made
    }

    fn sequence(&self, kv_tokens: u64, layers: usize) -> SequenceState {
        self.sequence_with(kv_tokens, layers, false)
    }

    /// A sequence, with an MTP cache of one layer when `mtp`.
    fn sequence_with(&self, kv_tokens: u64, layers: usize, mtp: bool) -> SequenceState {
        self.sequence_around(kv_tokens, layers, mtp, None)
    }

    /// As [`Light::sequence_with`], with the DFlash2 drafter's buffers when `drafter` is given.
    fn sequence_around(
        &self,
        kv_tokens: u64,
        layers: usize,
        mtp: bool,
        drafter: Option<DrafterBuffers>,
    ) -> SequenceState {
        let (gdn, _) = self.on_lane(|lane| GdnStates::allocate(&self.library, &self.config, 8, lane));
        let kv = KvCache::new(
            &self.library,
            &self.released,
            layers,
            self.config.kv_width() as u64,
            KvFormat::Nvfp4,
            kv_tokens,
            0,
        )
        .unwrap();
        let mut scratch = AttentionScratch::allocate(&self.library, &self.config, 8, true, 16).unwrap();
        if let Some(drafter) = drafter {
            scratch = scratch.with_drafter(drafter);
        }
        let mtp_kv = mtp.then(|| {
            KvCache::new(
                &self.library,
                &self.released,
                1,
                self.config.kv_width() as u64,
                KvFormat::Nvfp4,
                kv_tokens,
                0,
            )
            .unwrap()
        });
        SequenceState::from_parts(
            kv,
            mtp_kv,
            Arc::new(SequenceDevice { gdn, scratch }),
            SelectionPool::new(&self.library, 2, 8).unwrap(),
        )
    }

    /// The quantum of `kind` over `rows` rows at `start`, after the one reservation of its cache, with a selection.
    fn quantum(
        &self,
        sequence: &mut SequenceState,
        kind: QuantumKind,
        rows: usize,
        start: u64,
        row_exact_mode: bool,
    ) -> DenseQuantum {
        let quantum = self.bare_quantum(sequence, KvSource::Base, kind, rows, start, row_exact_mode);
        quantum.with_selection_lease(sequence.selections.acquire().unwrap())
    }

    /// Appends single rows to the cache `source` until it holds `to` rows, as the owner's decodes would.
    fn advance(&self, sequence: &mut SequenceState, source: KvSource, to: u64) {
        let held = match source {
            KvSource::Base => sequence.kv.committed(),
            KvSource::Mtp => sequence.mtp_kv.as_ref().unwrap().committed(),
        };
        for position in held..to {
            drop(self.bare_quantum(sequence, source, QuantumKind::Decode, 1, position, false));
            match source {
                KvSource::Base => sequence.kv.commit(1).unwrap(),
                KvSource::Mtp => sequence.mtp_kv.as_mut().unwrap().commit(1).unwrap(),
            };
        }
    }

    /// The quantum with nothing set on it, after the one reservation of the cache `source` it appends to.
    fn bare_quantum(
        &self,
        sequence: &mut SequenceState,
        source: KvSource,
        kind: QuantumKind,
        rows: usize,
        start: u64,
        row_exact_mode: bool,
    ) -> DenseQuantum {
        self.bare_quantum_in(&self.workspace, sequence, source, kind, rows, start, row_exact_mode)
    }

    /// As [`Light::bare_quantum`], over `workspace`.
    #[allow(clippy::too_many_arguments, reason = "the arguments of a quantum's construction")]
    fn bare_quantum_in(
        &self,
        workspace: &Arc<Workspace>,
        sequence: &mut SequenceState,
        source: KvSource,
        kind: QuantumKind,
        rows: usize,
        start: u64,
        row_exact_mode: bool,
    ) -> DenseQuantum {
        let mut retained = KvRetained::default();
        let cache = match source {
            KvSource::Base => &mut sequence.kv,
            KvSource::Mtp => sequence.mtp_kv.as_mut().unwrap(),
        };
        self.on_lane(|lane| cache.reserve(lane, &self.pinned, start, rows as u64, &mut retained));
        cache.appended(rows as u64).unwrap();
        DenseQuantum::new(
            kind,
            rows,
            InputRecordRef::new(start),
            Arc::clone(workspace),
            sequence.refs(source).unwrap(),
            SubmitMode {
                pdl: false,
                row_exact: row_exact_mode,
                prompt: kind == QuantumKind::Prefill,
            },
            Arc::clone(&self.config),
            self.table.clone(),
        )
        .unwrap()
    }
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn page_boundary_quantum_not_captured() {
    let Some(light) = light() else { return };
    let mut sequence = light.sequence(1024, 1);
    let mut keys = Vec::new();
    for start in 0..260u64 {
        let quantum = light.quantum(&mut sequence, QuantumKind::Decode, 1, start, false);
        keys.push(quantum.capture_key());
        sequence.kv.commit(1).unwrap();
    }
    assert!(keys[0].is_none(), "the first reservation allocates the first page");
    assert!(
        keys[1..256].iter().all(Option::is_some),
        "positions 1 to 255 fit the reserved page"
    );
    assert!(
        keys[256].is_none(),
        "position 256 needs a new page and a longer page table"
    );
    assert!(
        keys[257..].iter().all(Option::is_some),
        "the next quantum is captured again"
    );
    assert_ne!(
        keys[255].as_ref().unwrap().buffer_generations,
        keys[257].as_ref().unwrap().buffer_generations,
        "the grown page table is another allocation, so the graph of the first page is not reused"
    );
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn a_selection_is_held_by_its_quantum_until_the_quantum_is_dropped() {
    let Some(light) = light() else { return };
    let pool = SelectionPool::new(&light.library, 2, 8).unwrap();
    let first = pool.acquire().unwrap();
    let second = pool.acquire().unwrap();
    assert!(!Arc::ptr_eq(first.selection(), second.selection()));
    assert!(pool.acquire().is_err(), "every selection is held: the admission waits");
    assert_eq!(pool.leased(), 2);
    let kept = Arc::clone(first.selection());
    drop(first);
    let again = pool.acquire().unwrap();
    assert!(
        Arc::ptr_eq(again.selection(), &kept),
        "the released selection is the one given again"
    );
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn a_reservation_marker_is_kept_until_reached_and_then_dropped() {
    let Some(light) = light() else { return };
    let mut sequence = light.sequence(1024, 1);
    let mut retained = KvRetained::default();
    let ((), reserved) = light
        .table
        .submit_ops(light.typed.lane(0), false, |lane| {
            sequence.kv.reserve(lane, &light.pinned, 0, 8, &mut retained)
        })
        .unwrap();
    let view = sequence.kv.view();
    light.typed.sync();
    assert!(light.pool.reached(reserved), "the reservation has run");
    let unreached = Marker {
        value: reserved.value + 1,
        ..reserved
    };
    assert!(
        !light.pool.reached(unreached),
        "nothing has been submitted past the reservation"
    );
    let kept = view.clone().ordered_after(unreached, &light.pool);
    assert_eq!(kept.ready(), Some(unreached), "work not yet reached is waited for");
    let ((), marker) = light.on_lane(|_| Ok::<(), CudaError>(()));
    assert!(light.pool.reached(marker));
    let done = view.ordered_after(reserved, &light.pool);
    assert_eq!(done.ready(), None, "reached work needs no ordering");
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn a_cache_reserved_twice_or_not_at_all_for_a_quantum_is_refused_its_references() {
    let Some(light) = light() else { return };
    let mut sequence = light.sequence(1024, 1);
    assert_eq!(
        sequence.refs(KvSource::Base).unwrap_err(),
        ReserveEpochError::Calls {
            cache: KvSource::Base,
            calls: 0
        },
        "no reservation yet"
    );
    let mut retained = KvRetained::default();
    let reserve = |sequence: &mut SequenceState, retained: &mut KvRetained, start: u64| {
        light.on_lane(|lane| sequence.kv.reserve(lane, &light.pinned, start, 1, retained));
        sequence.kv.appended(1).unwrap();
        sequence.kv.commit(1).unwrap();
    };
    reserve(&mut sequence, &mut retained, 0);
    assert!(sequence.refs(KvSource::Base).is_ok(), "one reservation, one quantum");
    reserve(&mut sequence, &mut retained, 1);
    reserve(&mut sequence, &mut retained, 2);
    assert!(
        matches!(
            sequence.refs(KvSource::Base),
            Err(ReserveEpochError::Calls { calls: 2, .. })
        ),
        "two reservations for one quantum: the view of the first says nothing about the second"
    );
    assert!(sequence.refs(KvSource::Mtp).is_err(), "this sequence has no MTP cache");
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn a_sequence_closes_only_when_no_quantum_is_in_flight() {
    let Some(light) = light() else { return };
    let mut sequence = light.sequence(1024, 1);
    let mut retained = KvRetained::default();
    light.on_lane(|lane| sequence.kv.reserve(lane, &light.pinned, 0, 1, &mut retained));
    let refs = sequence.refs(KvSource::Base).unwrap();
    assert_eq!(sequence.in_flight(), 1);
    let busy = sequence.close().unwrap_err();
    assert_eq!(busy.in_flight, 1);
    drop(refs);
    assert!(
        busy.state.close().is_ok(),
        "once the quantum is dropped the caches are freed"
    );
}

/// The key of each kind of quantum, field by field, as built from a quantum of one segment. The expected values are
/// written out, not computed with the code under test; the geometry is the number of 48-position tiles the quantum's
/// last row reaches, in bits 8 and up (no fused verifier below 2048 positions).
#[test]
#[ignore = "needs a GPU and the native library"]
fn the_capture_key_of_each_kind_of_quantum_is_pinned() {
    let Some(light) = light() else { return };
    let mut sequence = light.sequence_with(1024, 1, true);
    let vocabulary = light.config.vocab_size;
    // The first row allocates the first page; the quanta after it are inside it. Each cache is advanced row by row
    // to the position of the quantum that follows.
    light.advance(&mut sequence, KvSource::Base, 50);
    light.advance(&mut sequence, KvSource::Mtp, 50);
    let base = |view, kind, rows, logits, geometry| CaptureKey {
        view,
        kind,
        rows,
        logits,
        selects: true,
        copies_rows: None,
        seeds_draft: false,
        draft_seed: None,
        draft_read: None,
        draft_write: None,
        writes_current_token: false,
        input_record: 0,
        token_from: None,
        row_exact: false,
        prompt: false,
        programmatic: false,
        split_geometry: geometry,
        reserved_host_pages: [0, 0],
        replay_rows: Vec::new(),
        buffer_generations: Vec::new(),
    };
    let named = |key: &mut CaptureKey, what: &str, generation| {
        assert!(
            key.buffer_generations.contains(&generation),
            "{what}: the key names the buffer the quantum fills"
        );
        key.buffer_generations.clear();
    };

    // Decode at 50: its last row is position 51, in the second tile of 48.
    let quantum = light.quantum(&mut sequence, QuantumKind::Decode, 1, 50, false);
    let generation = quantum.selection().unwrap().generation();
    let mut key = quantum.capture_key().expect("a decode inside the page has a key");
    named(&mut key, "decode", generation);
    assert_eq!(key, base(View::Decode, QuantumKind::Decode, 1, 1, 2 << 8));
    assert_eq!(quantum.segments().len(), 1);
    drop(quantum);
    sequence.kv.commit(1).unwrap();

    // Decode at 100: the third tile.
    light.advance(&mut sequence, KvSource::Base, 100);
    let quantum = light.quantum(&mut sequence, QuantumKind::Decode, 1, 100, false);
    let key = quantum.capture_key().expect("a decode inside the page has a key");
    assert_eq!(key.split_geometry, 3 << 8);
    drop(quantum);
    sequence.kv.commit(1).unwrap();

    // The verification the engine builds: its tokens read from the step's, and its rows seed drafting.
    let quantum = light.quantum(&mut sequence, QuantumKind::Verify, 3, 101, true);
    let quantum = quantum.reading_draft_tokens(0).unwrap().seeding_draft().unwrap();
    let generation = quantum.selection().unwrap().generation();
    let mut key = quantum.capture_key().expect("a verification inside the page has a key");
    named(&mut key, "verify", generation);
    let expected = CaptureKey {
        row_exact: true,
        seeds_draft: true,
        draft_read: Some(0),
        ..base(View::Verify { rows: 3 }, QuantumKind::Verify, 3, 3, 3 << 8)
    };
    assert_eq!(key, expected);
    drop(quantum);
    sequence.kv.commit(3).unwrap();

    // A verification whose rows the host selects from: it copies them, and selects none.
    let readback = Arc::new(RowReadback::new(&light.library, 8, vocabulary).unwrap());
    let quantum = light.bare_quantum(&mut sequence, KvSource::Base, QuantumKind::Verify, 4, 104, true);
    let quantum = quantum.with_row_readback(Arc::clone(&readback));
    let mut key = quantum.capture_key().expect("a verification inside the page has a key");
    named(&mut key, "readback", readback.generation());
    let expected = CaptureKey {
        row_exact: true,
        selects: false,
        copies_rows: Some(SelectedRows::Each),
        ..base(View::Verify { rows: 4 }, QuantumKind::Verify, 4, 4, 3 << 8)
    };
    assert_eq!(key, expected);
    drop(quantum);
    sequence.kv.commit(4).unwrap();

    // A draft with a seed at an address, over the MTP cache: it names that cache's host pages, not the base's.
    let seed = sequence.device.scratch.draft().unwrap().seed_rows.ptr();
    let quantum = light.bare_quantum(&mut sequence, KvSource::Mtp, QuantumKind::Draft, 1, 50, false);
    let selection = sequence.selections.acquire().unwrap();
    let generation = selection.selection().generation();
    let quantum = quantum
        .with_selection_lease(selection)
        .with_draft_seed(DraftSeed::Address(seed))
        .unwrap();
    let mut key = quantum.capture_key().expect("a draft inside the page has a key");
    named(&mut key, "draft", generation);
    let expected = CaptureKey {
        draft_seed: Some(seed.get()),
        ..base(View::Draft { rows: 1 }, QuantumKind::Draft, 1, 1, 2 << 8)
    };
    assert_eq!(key, expected);
    drop(quantum);
    sequence.mtp_kv.as_mut().unwrap().commit(1).unwrap();

    // A prefill chunk is not captured, and a draft with no seed rows has no key.
    let prefill = light.quantum(&mut sequence, QuantumKind::Prefill, 2, 108, false);
    assert!(prefill.capture_key().is_none());
    let draft = light.bare_quantum(&mut sequence, KvSource::Mtp, QuantumKind::Draft, 1, 51, false);
    let draft = draft.with_selection_lease(sequence.selections.acquire().unwrap());
    assert!(draft.capture_key().is_none());
}

/// A small drafter: its rings hold 64 rows of 64 values.
fn drafter_config() -> Dflash2Config {
    Dflash2Config {
        layers: 2,
        hidden: 64,
        intermediate: 64,
        heads: 1,
        kv_heads: 4,
        head_dim: 16,
        block_size: 8,
        mask_token: 0,
        conv_kernel: 2,
        conv_group: 16,
        selector_top_k: 16,
        selector_rank: 16,
        sliding_window: 64,
        vocab: 1024,
        eps: 1e-6,
        theta: 1e7,
        taps: vec![1, 3],
    }
}

/// The key of the drafter's context and block quanta: a context of up to 8 rows and a block have a key, the key does
/// not depend on the position, it depends on the rows and on the drafter's buffers, and a context of 9 rows has none.
#[test]
#[ignore = "needs a GPU and the native library"]
fn the_capture_key_of_the_drafters_context_and_block_quanta_depends_on_rows_and_buffers_not_on_position() {
    let Some(light) = light() else { return };
    let drafter = drafter_config();
    let buffers = || DrafterBuffers::allocate(&light.library, &drafter, 8).unwrap();
    let mut sequence = light.sequence_around(1024, 1, false, Some(buffers()));
    // A workspace of more rows than a captured quantum has, to build the context that is not captured.
    let rows = WorkspaceRows {
        rows: 16,
        logits_rows: 8,
    };
    let workspace = Arc::new(Workspace::allocate(&light.library, &light.config, rows, &[]).unwrap());
    // Each quantum starts where the cache's frontier is: the cache is advanced to `start` first, row by row.
    let key = |sequence: &mut SequenceState, kind, rows: usize, start| {
        light.advance(sequence, KvSource::Base, start);
        let quantum = light.bare_quantum_in(&workspace, sequence, KvSource::Base, kind, rows, start, false);
        let key = quantum.capture_key();
        drop(quantum);
        sequence.kv.commit(rows as u64).unwrap();
        key
    };

    let three = key(&mut sequence, QuantumKind::Context, 3, 100).expect("a context of 3 rows has a key");
    assert_eq!(
        key(&mut sequence, QuantumKind::Context, 3, 300),
        Some(three.clone()),
        "the position is not in a context's key"
    );
    let four = key(&mut sequence, QuantumKind::Context, 4, 310).expect("a context of 4 rows has a key");
    assert_ne!(three, four, "another row count is another key");
    assert!(
        key(&mut sequence, QuantumKind::Context, 9, 320).is_none(),
        "a context of 9 rows is not captured"
    );

    let block = key(&mut sequence, QuantumKind::Block, 8, 400).expect("a block has a key");
    assert_eq!(
        key(&mut sequence, QuantumKind::Block, 8, 600),
        Some(block),
        "the position is not in a block's key"
    );

    // Only the drafter's buffers are reallocated: every other buffer of the sequence keeps its serial.
    let before = key(&mut sequence, QuantumKind::Context, 3, 700).unwrap();
    assert_eq!(
        before, three,
        "without a reallocation a 3-row context keeps its key at any position"
    );
    let placeholder = light.sequence_around(1024, 1, false, None);
    let held = mem::replace(&mut sequence.device, Arc::clone(&placeholder.device));
    let SequenceDevice { gdn, scratch } = Arc::try_unwrap(held).expect("no quantum holds the sequence's buffers");
    sequence.device = Arc::new(SequenceDevice {
        gdn,
        scratch: scratch.with_drafter(buffers()),
    });
    let after = key(&mut sequence, QuantumKind::Context, 3, 800).unwrap();
    assert_ne!(
        before, after,
        "reallocated drafter buffers are another key (before at 700, after at 800)"
    );
}
