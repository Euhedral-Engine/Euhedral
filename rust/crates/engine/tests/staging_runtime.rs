//! The edges that keep a quantum's first weight copies behind the previous quantum's last readers of the staging
//! slots, on a staged plan's own graph run on the fake backend (no GPU, no wall clock), and the marker rings that hold
//! a staged view's stages. Every wait is bounded, so a mutant that hangs fails fast.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "a test file: a failed unwrap is the failure, and the test locks its records and waits, bounded"
)]

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use euhedral_core::frames::{Failure, FrameBox};
use euhedral_core::generics::{AbstractExecutor, LatticeReceiver, LatticeSource, LatticeTerminal};
use euhedral_core::impls::DefaultExecutor;
use euhedral_data_structures::queues::{Consumer, MpmcQueue, Multi, Producer};
use euhedral_gpu::fake::{FakeGpu, FakeKernel, FakeModule, FakeQueue};
use euhedral_gpu::{Args, CompileOptions, LaneEnqueue, Launch, Module};
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, EdgeKind, ExternalEdge, Gate, GateRef, GraphRuntime, LaneId, QuantumOutcome,
    QuantumRef, Stage, StageCx, StageError, StageGraph, StageId, Submitted,
};
use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_cuda::lanes::open_lane_set;
use euhedral_inference_engine::generation::{check_marker_rings, markers_in_flight, staging_ring};
use euhedral_inference_engine::plan::{Formats, Plan, PlanBuildError, StageKind, StagingRing, View, WeightLookup};
use euhedral_inference_engine::quantum::{Dependency, Predecessor, external_edges};
use euhedral_inference_engine::runtime::stage_ring_for;
use euhedral_inference_engine::stages::{Unmarked, submit_on};
use euhedral_inference_model::config::ModelConfig;
use euhedral_inference_model::formats::{Nvfp4Linear, TrellisLinear};
use euhedral_inference_model::residency::offload::StagingGeometry;
use euhedral_inference_model::residency::planner::{ResidencyPlan, plan as residency};
use euhedral_inference_model::weights::{LayerIndex, Residence, Role, WeightRef, object_key};
use euhedral_inference_settings::TrellisKernelSettings;

mod common;

use common::{config, rco_table, settings};

const SLOTS: usize = 3;

type Logs = (
    Arc<Mutex<Vec<(u32, usize)>>>,
    Arc<Mutex<Vec<(u32, usize)>>>,
    Arc<Mutex<HashMap<(u32, usize), Gate>>>,
);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

struct Described(HashMap<(LayerIndex, Role), WeightRef>);

impl WeightLookup for Described {
    fn weight(&self, layer: LayerIndex, role: Role) -> Option<&WeightRef> {
        self.0.get(&(layer, role))
    }
}

struct Fixture {
    config: Arc<ModelConfig>,
    resident: ResidencyPlan,
    weights: Described,
    formats: Formats,
}

fn fixture() -> Fixture {
    let config = Arc::new(config());
    let resident = residency(&config, &rco_table(), &settings(8192), 15 << 30).unwrap();
    let weights = Described(
        resident
            .device
            .iter()
            .filter_map(|placement| {
                let key = object_key(&placement.name, config.num_hidden_layers)?;
                Some((
                    key,
                    WeightRef {
                        name: placement.name.clone(),
                        shape: placement.shape.clone(),
                        dtype: placement.dtype,
                        format: placement.format,
                        layout: placement.layout,
                        ptr: DevicePtr::NULL,
                        bytes: placement.bytes,
                        residence: Residence::Device,
                        trellis: None,
                    },
                ))
            })
            .collect(),
    );
    let formats = Formats::new(
        Arc::new(TrellisLinear::from_settings(
            &TrellisKernelSettings::default(),
            70,
            2048,
        )),
        Arc::new(Nvfp4Linear::with_native_route(true, 70)),
    );
    Fixture {
        config,
        resident,
        weights,
        formats,
    }
}

impl Fixture {
    /// The names of the projections staged: every mlp down and gdn output.
    fn selection(&self) -> BTreeSet<String> {
        self.resident
            .device
            .iter()
            .filter(|placement| {
                placement.name.starts_with("text/layers/")
                    && (placement.name.ends_with("/mlp/down") || placement.name.ends_with("/gdn/output"))
            })
            .map(|placement| placement.name.clone())
            .collect()
    }

    fn staged(&self, names: &BTreeSet<String>, lane: LaneId) -> Plan {
        self.try_staged(names, lane).unwrap()
    }

    fn try_staged(&self, names: &BTreeSet<String>, lane: LaneId) -> Result<Plan, PlanBuildError> {
        let mut weights = self.weights.0.clone();
        for (index, weight) in weights.values_mut().enumerate() {
            if names.contains(&weight.name) {
                weight.residence = Residence::Host {
                    offset: 4096 * index as u64,
                };
            }
        }
        let slot_bytes = self
            .resident
            .device
            .iter()
            .filter(|placement| names.contains(&placement.name))
            .map(|placement| placement.bytes)
            .max()
            .unwrap();
        let ring = StagingRing {
            base: DevicePtr::NULL.offset(1 << 32),
            slots: SLOTS,
            slot_bytes,
        };
        Plan::build(
            &self.config,
            &Described(weights),
            &self.resident,
            &self.formats,
            Some(&ring),
            Some(lane),
        )
    }

    fn unstaged(&self) -> Plan {
        Plan::build(&self.config, &self.weights, &self.resident, &self.formats, None, None).unwrap()
    }
}

/// What a quantum of `plan`'s `view` offers the quantum behind it, as the executor's `Started` does.
fn offered(plan: &Plan, view: View) -> (StageId, StageId, Vec<Option<StageId>>) {
    let units = plan.unit_stages(view).unwrap().len();
    (StageId(0), StageId(units - 1), plan.slot_readers(view).to_vec())
}

fn predecessor(offer: &(StageId, StageId, Vec<Option<StageId>>)) -> Predecessor<'_> {
    Predecessor {
        root: offer.0,
        sink: offer.1,
        slot_readers: &offer.2,
    }
}

#[test]
fn each_slots_first_transfer_waits_for_the_predecessors_last_reader_of_that_slot() {
    let fixture = fixture();
    let plan = fixture.staged(&fixture.selection(), LaneId(9));
    for (previous, next) in [
        (View::Decode, View::Decode),
        (View::Verify { rows: 2 }, View::Verify { rows: 2 }),
        (View::PrefillChunk, View::Decode),
        (View::Decode, View::PrefillChunk),
    ] {
        let offer = offered(&plan, previous);
        let first = plan.first_transfers(next);
        assert_eq!(first.len(), SLOTS, "{next:?}");
        let kinds = plan.kinds(next).expect("the view is planned");
        assert!(
            !matches!(kinds[0], StageKind::WeightTransfer),
            "{next:?}: the first stage is not a transfer"
        );
        assert!(first.iter().all(|&(_, unit)| unit != StageId(0)), "{next:?}");
        let edges = external_edges(first, &[predecessor(&offer)]);
        assert_eq!(
            edges[0],
            Dependency {
                predecessor: 0,
                from_stage: offer.1,
                to_stage: StageId(0)
            },
            "the first stage waits for the predecessor's sink"
        );
        assert_eq!(edges.len(), 1 + SLOTS, "{previous:?} then {next:?}");
        for &(slot, transfer) in first {
            let reader = offer.2[slot].expect("the predecessor reads every slot");
            assert!(
                edges.contains(&Dependency {
                    predecessor: 0,
                    from_stage: reader,
                    to_stage: transfer
                }),
                "slot {slot} of {next:?} after {previous:?}: an edge from its last reader {reader:?}"
            );
            assert_ne!(
                reader, offer.1,
                "the reader is a unit before the sink: the copies overlap the tail"
            );
        }
    }
}

#[test]
fn an_mtp_draft_predecessor_gives_its_root() {
    let fixture = fixture();
    let plan = fixture.staged(&fixture.selection(), LaneId(9));
    let draft = offered(&plan, View::Draft { rows: 1 });
    assert!(draft.2.is_empty(), "a draft reads no staging slot");
    let first = plan.first_transfers(View::Verify { rows: 2 });
    let edges = external_edges(first, &[predecessor(&draft)]);
    for &(_, transfer) in first {
        assert!(
            edges.contains(&Dependency {
                predecessor: 0,
                from_stage: draft.0,
                to_stage: transfer
            }),
            "the transfer {transfer:?} is ordered behind the draft's root"
        );
    }
    assert_eq!(edges.len(), 1 + first.len());
}

/// Two sequences share the ring: a quantum behind both has edges from each, and from each one's own last reader.
#[test]
fn a_quantum_behind_two_predecessors_waits_for_each_ones_last_reader() {
    let fixture = fixture();
    let plan = fixture.staged(&fixture.selection(), LaneId(9));
    let one = offered(&plan, View::Decode);
    let mut two = offered(&plan, View::Verify { rows: 2 });
    two.0 = StageId(one.0.0 + 7);
    two.1 = StageId(one.1.0 + 5);
    two.2 = one
        .2
        .iter()
        .map(|reader| reader.map(|stage| StageId(stage.0 + 1)))
        .collect();
    assert_ne!(one.2, two.2, "the predecessors' readers differ");
    for next in [View::Decode, View::Verify { rows: 2 }] {
        let first = plan.first_transfers(next);
        let edges = external_edges(first, &[predecessor(&one), predecessor(&two)]);
        assert_eq!(edges.len(), 2 * (1 + first.len()), "{next:?}");
        for (index, offer) in [&one, &two].into_iter().enumerate() {
            assert!(
                edges.contains(&Dependency {
                    predecessor: index,
                    from_stage: offer.1,
                    to_stage: StageId(0)
                }),
                "{next:?}: the sink of predecessor {index}"
            );
            for &(slot, transfer) in first {
                assert!(
                    edges.contains(&Dependency {
                        predecessor: index,
                        from_stage: offer.2[slot].expect("every slot is read"),
                        to_stage: transfer
                    }),
                    "{next:?}: slot {slot} waits for predecessor {index}'s last reader"
                );
            }
        }
    }
}

#[test]
fn with_no_ring_the_edge_set_is_todays() {
    let fixture = fixture();
    let plan = fixture.unstaged();
    let (one, two) = (offered(&plan, View::Decode), offered(&plan, View::Verify { rows: 2 }));
    assert!(one.2.is_empty() && two.2.is_empty());
    for view in [View::Decode, View::PrefillChunk, View::Verify { rows: 2 }] {
        assert!(plan.first_transfers(view).is_empty());
        let edges = external_edges(plan.first_transfers(view), &[predecessor(&one), predecessor(&two)]);
        let today: Vec<Dependency> = [&one, &two]
            .iter()
            .enumerate()
            .map(|(predecessor, offer)| Dependency {
                predecessor,
                from_stage: offer.1,
                to_stage: StageId(0),
            })
            .collect();
        assert_eq!(
            edges.to_vec(),
            today,
            "{view:?}: each predecessor's sink to the first stage, and no more"
        );
    }
}

#[test]
fn the_marker_rings_hold_a_staged_views_stages() {
    let fixture = fixture();
    let (staged, unstaged) = (fixture.staged(&fixture.selection(), LaneId(9)), fixture.unstaged());
    let total: usize = staged.stages(View::Decode).unwrap().len();
    for sequences in [1, 2, 4] {
        let compute = markers_in_flight(&staged, sequences, false);
        assert_eq!(
            compute,
            markers_in_flight(&unstaged, sequences, false),
            "the stage lanes' markers are the unstaged view's: the transfers are not on them"
        );
        let transfers = markers_in_flight(&staged, sequences, true);
        assert!(
            transfers > 0 && transfers <= compute,
            "{transfers} transfers, {compute} compute"
        );
        assert_eq!(markers_in_flight(&unstaged, sequences, true), 0);
    }
    let compute_stages = unstaged.stages(View::Decode).unwrap().len();
    assert!(
        total > compute_stages,
        "the staged view has {total} stages, more than the {compute_stages} the rings are sized from"
    );
}

/// With every stageable projection staged, the markers fit the rings the engine sizes for the sequences, and a ring
/// one event short of them is refused with the lane named.
#[test]
fn the_marker_check_holds_every_staged_projection() {
    let fixture = fixture();
    let mut all: BTreeSet<String> = fixture
        .resident
        .device
        .iter()
        .filter(|placement| placement.name.starts_with("text/layers/"))
        .map(|placement| placement.name.clone())
        .collect();
    // Every object the plan can stage: those it names as not stageable (norms, convolutions) stay on the device.
    let plan = loop {
        match fixture.try_staged(&all, LaneId(9)) {
            Ok(plan) => break plan,
            Err(PlanBuildError::NotStageable { name }) => assert!(all.remove(&name), "{name}"),
            Err(error) => panic!("{error}"),
        }
    };
    assert!(
        all.len() > fixture.selection().len(),
        "more is staged than the usual selection"
    );
    for sequences in [1, 2, 4] {
        let ring = stage_ring_for(sequences);
        let (compute, transfers) = (
            markers_in_flight(&plan, sequences, false),
            markers_in_flight(&plan, sequences, true),
        );
        assert!(transfers > 0, "{sequences} sequences");
        assert_eq!(
            check_marker_rings(&plan, sequences, ring),
            Ok(()),
            "{sequences} sequences"
        );
        // The transfers are fewer than the compute stages, so the stage lanes' ring bounds the staging lane's too: the
        // staging check cannot trip before the stage check, and a ring one short of the compute markers is refused.
        assert!(transfers < compute, "{transfers} transfers, {compute} compute markers");
        let error = check_marker_rings(&plan, sequences, compute - 1).unwrap_err();
        assert!(error.contains("on a stage lane"), "{error}");
    }
}

#[test]
fn the_staging_ring_is_refused_without_the_buffer_or_the_host_arena() {
    let geometry = Some(StagingGeometry {
        slots: 4,
        slot_bytes: 1 << 20,
    });
    let base = Some(DevicePtr::NULL.offset(1 << 32));
    assert_eq!(staging_ring(None, None, false), Ok(None));
    let ring = staging_ring(geometry, base, true).unwrap().unwrap();
    assert_eq!((ring.slots, ring.slot_bytes), (4, 1 << 20));
    assert!(staging_ring(geometry, base, false).unwrap_err().contains("host arena"));
    assert!(staging_ring(geometry, None, true).is_err());
}

// The staged plan's own graph on the fake backend.

struct Q(u32);

/// One unit of the graph: logs that it ran, after a submission on its lane. A unit named in `held` is held at its gate
/// for the quantum until the test releases it.
struct Unit {
    index: usize,
    kernel: FakeKernel,
    word: u64,
    log: Arc<Mutex<Vec<(u32, usize)>>>,
    held: Arc<Mutex<Vec<(u32, usize)>>>,
    gates: Arc<Mutex<HashMap<(u32, usize), Gate>>>,
}

impl Stage<Q, FakeQueue> for Unit {
    fn run(&self, quantum: &Q, cx: &StageCx<'_, FakeQueue>) -> Result<Submitted, StageError> {
        let lane = cx.lane_handle().expect("a stage with a lane");
        let word = self.word;
        let made = submit_on(&**lane, cx.waits.iter().copied(), &Unmarked::new(16), |queue| {
            // SAFETY: a live fake allocation.
            unsafe {
                queue.launch(
                    &self.kernel,
                    Launch::linear(1, 1),
                    &Args::new().device(word).device(word).device(word).arg(2u32),
                )
            }
            .map_err(|error| StageError::Fatal(error.to_string()))
        });
        if made.is_ok() {
            lock(&self.log).push((quantum.0, self.index));
        }
        made.map(Submitted::marker)
    }

    fn pass_gate(&self, quantum: &Q, gate: GateRef<'_>) -> bool {
        if lock(&self.held).contains(&(quantum.0, self.index)) {
            lock(&self.gates).insert((quantum.0, self.index), gate.hold());
            return false;
        }
        true
    }
}

/// The receiver of the graph's source: the frames a request delivers wait in its queue for the test thread.
struct Collect(Producer<FrameBox, Multi>);

impl LatticeTerminal for Collect {
    fn add_upstream(&self, _upstream: Arc<dyn LatticeSource>) {}
}

impl LatticeReceiver for Collect {
    fn push(&self, frame: FrameBox) {
        assert!(self.0.offer(frame).is_ok(), "the delivery queue has room");
    }

    fn on_complete(&self) {}

    fn on_error(&self, _failure: Failure) {}
}

struct Rig {
    gpu: Arc<FakeGpu>,
    graph: Arc<StageGraph<Q, FakeQueue>>,
    source: Arc<dyn LatticeSource>,
    frames: Consumer<FrameBox, Multi>,
    log: Arc<Mutex<Vec<(u32, usize)>>>,
    held: Arc<Mutex<Vec<(u32, usize)>>>,
    gates: Arc<Mutex<HashMap<(u32, usize), Gate>>>,
    retired: Arc<Mutex<Vec<(u32, QuantumOutcome)>>>,
    view: View,
    plan: Arc<Plan>,
}

fn rig(view: View) -> Rig {
    let fixture = fixture();
    let compute = Plan::lane_width(false);
    // Two transfer lanes: the last is the staging lane.
    let gpu = FakeGpu::new();
    gpu.define("combine", |memory, _launch, args| {
        let at = args.read::<u64>(0).unwrap();
        let x = u32::from_le_bytes(memory.bytes_mut(at, 4)?.try_into().unwrap());
        memory.bytes_mut(at, 4)?.copy_from_slice(&(x + 1).to_le_bytes());
        Ok(())
    });
    let kernel = FakeModule::from_source(&gpu, "combine", &CompileOptions::default())
        .unwrap()
        .kernel("combine")
        .unwrap();
    let lanes = open_lane_set(&gpu, compute, 4096, 2, 4).unwrap().lanes;
    let staging_lane = LaneId((compute + 2) as u16);
    let plan = Arc::new(fixture.staged(&fixture.selection(), staging_lane));
    let units = plan.unit_stages(view).unwrap().len();
    let word = gpu.alloc(4);
    let (log, held, gates): Logs = Default::default();
    let stages: Vec<Arc<dyn Stage<Q, FakeQueue>>> = (0..units)
        .map(|index| {
            Arc::new(Unit {
                index,
                kernel: kernel.clone(),
                word,
                log: Arc::clone(&log),
                held: Arc::clone(&held),
                gates: Arc::clone(&gates),
            }) as Arc<dyn Stage<Q, FakeQueue>>
        })
        .collect();
    let retired: Arc<Mutex<Vec<(u32, QuantumOutcome)>>> = Arc::default();
    let record = Arc::clone(&retired);
    let graph = StageGraph::new_unattached(
        plan.spec_homed(view, 0, compute).unwrap().unwrap(),
        stages,
        GraphRuntime {
            lanes: Arc::clone(&lanes.pool),
            clock: Clock::wall(),
            retries: Arc::default(),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        move |quantum: Q, outcome| lock(&record).push((quantum.0, outcome)),
    )
    .unwrap();
    let source = graph.source().expect("an unattached graph has a source");
    let queue = MpmcQueue::<FrameBox>::bounded(256);
    Arc::clone(&source).add_downstream(Arc::new(Collect(queue.producer())));
    Rig {
        gpu,
        graph,
        source,
        frames: queue.consumer(),
        log,
        held,
        gates,
        retired,
        view,
        plan,
    }
}

impl Rig {
    /// Starts quantum `id` behind `after` (each with the quantum it names), with the edges the executor gives it.
    fn start(&self, id: u32, after: &[(&QuantumRef, &Offer)]) -> QuantumRef {
        let predecessors: Vec<Predecessor<'_>> = after.iter().map(|(_, offer)| predecessor(offer)).collect();
        let external = external_edges(self.plan.first_transfers(self.view), &predecessors)
            .into_iter()
            .map(|edge| ExternalEdge {
                from: after[edge.predecessor].0.clone(),
                from_stage: edge.from_stage,
                to_stage: edge.to_stage,
                kind: EdgeKind::Submission,
            });
        self.graph
            .start(Q(id), external, Some(0))
            .unwrap_or_else(|_| panic!("the graph refused quantum {id}"))
    }

    fn offer(&self) -> Offer {
        offered(&self.plan, self.view)
    }

    /// Runs the frames the graph has ready, on this thread; whether any ran.
    fn pump(&self) -> bool {
        let mut ran = false;
        loop {
            let mut frame = self.frames.poll();
            if frame.is_none() {
                self.source.pull(&mut |next| frame = Some(next), &mut |_| false, 1);
            }
            if frame.is_none() {
                self.source.request(1);
                frame = self.frames.poll();
            }
            let Some(frame) = frame else { return ran };
            DefaultExecutor::new().run(frame);
            ran = true;
        }
    }

    /// Runs the device and the frames until nothing moves: what can run has run.
    fn settle(&self) {
        for _ in 0..10_000 {
            let ran = self.gpu.run_until_idle();
            if !self.pump() && ran == 0 {
                return;
            }
        }
        panic!("the device never went idle: work keeps being submitted");
    }

    /// Settles, then checks `done`: nothing is left that could still make it true.
    fn settle_until(&self, done: impl Fn() -> bool) {
        self.settle();
        assert!(
            done(),
            "the quanta did not finish: {} units ran of {} per quantum, {:?} retired, {} held, last {:?}",
            lock(&self.log).len(),
            self.plan.unit_stages(self.view).unwrap().len(),
            lock(&self.retired).iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            lock(&self.gates).len(),
            lock(&self.log).last().copied()
        );
    }

    fn ran(&self, quantum: u32, unit: usize) -> bool {
        lock(&self.log).contains(&(quantum, unit))
    }

    fn release(&self, quantum: u32, unit: usize) {
        lock(&self.held).retain(|held| *held != (quantum, unit));
        lock(&self.gates)
            .remove(&(quantum, unit))
            .expect("the unit was held")
            .release();
    }
}

type Offer = (StageId, StageId, Vec<Option<StageId>>);
/// The unit of the predecessor whose slot is read last, and the other first transfers of the next quantum.
#[test]
fn a_copy_overlaps_the_tail_of_the_previous_quantum_and_never_its_reader() {
    let rig = rig(View::Decode);
    let offer = rig.offer();
    let (late_slot, late_reader) = offer
        .2
        .iter()
        .enumerate()
        .filter_map(|(slot, reader)| reader.map(|reader| (slot, usize::from(reader.0))))
        .max_by_key(|&(_, reader)| reader)
        .unwrap();
    let transfers: Vec<(usize, usize)> = rig
        .plan
        .first_transfers(rig.view)
        .iter()
        .map(|&(slot, unit)| (slot, usize::from(unit.0)))
        .collect();
    lock(&rig.held).push((1, late_reader));
    let first = rig.start(1, &[]);
    rig.settle();
    assert!(rig.ran(1, 0), "the first quantum started");
    assert!(!rig.ran(1, late_reader), "its last reader is held");
    let second = rig.start(2, &[(&first, &offer)]);
    drop(first);
    rig.settle_until(|| {
        transfers
            .iter()
            .filter(|&&(slot, _)| slot != late_slot)
            .all(|&(_, unit)| rig.ran(2, unit))
    });
    rig.settle();
    for &(slot, unit) in &transfers {
        if slot == late_slot {
            assert!(
                !rig.ran(2, unit),
                "the copy into slot {slot} ran while the previous quantum's last reader of it is held"
            );
        } else {
            assert!(
                rig.ran(2, unit),
                "the copy into slot {slot} waits only for its own reader, which has run: it overlaps the tail"
            );
        }
    }
    assert!(!rig.ran(2, 0), "the first stage waits for the previous quantum's sink");
    rig.release(1, late_reader);
    drop(second);
    rig.settle_until(|| lock(&rig.retired).len() == 2);
    assert!(
        lock(&rig.retired)
            .iter()
            .all(|(_, outcome)| *outcome == QuantumOutcome::Completed)
    );
}

#[test]
fn control_one_quantum_alone_retires() {
    let rig = rig(View::Decode);
    drop(rig.start(1, &[]));
    rig.settle_until(|| lock(&rig.retired).len() == 1);
}

#[test]
fn control_a_second_quantum_after_a_finished_one_retires() {
    let rig = rig(View::Decode);
    let offer = rig.offer();
    let first = rig.start(1, &[]);
    rig.settle();
    let second = rig.start(2, &[(&first, &offer)]);
    drop((first, second));
    rig.settle_until(|| lock(&rig.retired).len() == 2);
}

#[test]
fn control_a_second_quantum_with_no_edges_retires() {
    let rig = rig(View::Decode);
    let first = rig.start(1, &[]);
    let second = rig.start(2, &[]);
    drop((first, second));
    rig.settle_until(|| lock(&rig.retired).len() == 2);
}

impl Drop for Rig {
    fn drop(&mut self) {
        self.graph.complete();
    }
}
