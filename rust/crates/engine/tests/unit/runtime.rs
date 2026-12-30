use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use test_host::host_settings;

use euhedral_core::frames::FrameBox;

const HANG: Duration = Duration::from_secs(60);
use euhedral_core::ingest::DeadLetterReason;
use euhedral_graph::testing::{FakeTimeline, StepClock};
use euhedral_graph::{Stage, StageCx, StageError, StageGraphSpec, StageSpec, Submitted};
use euhedral_inference_settings::Auto;

use super::*;
use crate::composite::Replacement;
use crate::frames::{Kind, step, transition};
use crate::residency::disk::{DiskUse, ReadDone, ReadPort, ReadSpec};
use euhedral_inference_edrl::WriteClaim;
use euhedral_inference_model::residency::offload::WindowGeometry;

fn composite_of(sources: &[&Path]) -> Composite {
    Composite {
        replacements: sources
            .iter()
            .map(|source| Replacement {
                source: source.to_path_buf(),
                objects: Vec::new(),
            })
            .collect(),
        ..Composite::default()
    }
}

fn file_in(directory: &tempfile::TempDir, name: &str) -> PathBuf {
    let path = directory.path().join(name);
    fs::write(&path, b"bytes").unwrap();
    path
}

#[test]
fn the_base_and_every_source_of_a_composite_are_held() {
    let directory = tempfile::tempdir().unwrap();
    let (base, first, second) = (
        file_in(&directory, "base.edrl"),
        file_in(&directory, "first.edrl"),
        file_in(&directory, "second.edrl"),
    );
    let held = hold_artifacts(&base, &composite_of(&[&first, &second])).unwrap();
    for path in [&base, &first, &second] {
        assert!(
            matches!(WriteClaim::take(path), Err(GuardError::Held { .. })),
            "{} is held",
            path.display()
        );
    }
    drop(held);
    for path in [&base, &first, &second] {
        WriteClaim::take(path).unwrap();
    }
}

#[test]
fn a_composite_without_replacements_holds_the_base_alone() {
    let directory = tempfile::tempdir().unwrap();
    let (base, other) = (file_in(&directory, "base.edrl"), file_in(&directory, "other.edrl"));
    let held = hold_artifacts(&base, &Composite::default()).unwrap();
    assert_eq!(held.len(), 1);
    assert!(WriteClaim::take(&base).is_err());
    WriteClaim::take(&other).unwrap();
}

#[test]
fn a_missing_source_refuses_the_start_by_path_and_releases_the_holds_taken_before_it() {
    let directory = tempfile::tempdir().unwrap();
    let (base, first) = (file_in(&directory, "base.edrl"), file_in(&directory, "first.edrl"));
    let missing = directory.path().join("missing.edrl");
    let refusal = hold_artifacts(&base, &composite_of(&[&first, &missing])).unwrap_err();
    assert!(
        refusal.to_string().contains(&missing.display().to_string()),
        "{refusal}"
    );
    WriteClaim::take(&base).unwrap();
    WriteClaim::take(&first).unwrap();
}

#[test]
fn the_stage_ring_holds_the_quanta_in_flight_in_a_power_of_two() {
    let bound = Plan::stage_bound();
    let one = stage_ring(quanta_for(1));
    assert!(one.is_power_of_two() && one >= bound * STAGE_RING_QUANTA);
    for sequences in [1, 2, 3, 8, 100] {
        let ring = stage_ring(quanta_for(sequences));
        assert!(ring.is_power_of_two(), "{sequences}");
        assert!(ring >= bound * STAGE_RING_QUANTA * sequences, "{sequences}");
        assert!(
            ring / 2 < bound * STAGE_RING_QUANTA * sequences,
            "{sequences}: the smallest power of two"
        );
    }
    assert_eq!(
        stage_ring(usize::MAX),
        MAX_STAGE_RING,
        "a count too large for the ring is bounded, not wrapped"
    );
}

#[test]
fn a_count_beyond_the_rows_of_a_pass_is_refused_before_anything_opens() {
    let mut settings = BatchingSettings {
        max_sequences: 100_000,
        ..BatchingSettings::default()
    };
    assert!(
        check_stated_sequences(&settings).is_ok(),
        "an unresolved chunk bounds nothing; the check runs again once it is resolved"
    );
    settings.prefill_chunk_tokens = Auto::Value(512);
    settings.max_sequences = 1;
    assert!(check_stated_sequences(&settings).is_ok());
    settings.max_sequences = 0;
    assert!(
        check_stated_sequences(&settings).is_ok(),
        "automatic is bounded by the plan"
    );
    settings.max_sequences = 512;
    assert!(check_stated_sequences(&settings).is_ok());
    settings.max_sequences = 100_000;
    let error = check_stated_sequences(&settings).unwrap_err().to_string();
    assert!(error.contains("batching.max-sequences"), "{error}");
    settings.max_sequences = 5;
    settings.max_tokens_per_pass = Auto::Value(4);
    assert!(check_stated_sequences(&settings).is_err());
}

/// A port whose reads end when the test says.
#[derive(Default)]
struct Reads(Mutex<Vec<ReadDone>>);

impl ReadPort for Arc<Reads> {
    fn start(&self, _spec: ReadSpec, done: ReadDone) -> io::Result<()> {
        self.0.lock().unwrap().push(done);
        Ok(())
    }
    fn has_direct(&self) -> bool {
        false
    }
    fn file_len(&self) -> u64 {
        u64::MAX
    }
}

fn teardown_with_disk(bound: Duration) -> (Arc<Teardown>, DiskReader, Arc<Reads>) {
    let geometry = WindowGeometry {
        slots: 1,
        slot_bytes: 4096,
    };
    let reads = Arc::new(Reads::default());
    let reader = DiskReader::new(
        Arc::new(Arc::clone(&reads)),
        geometry,
        Box::new(|work| {
            work();
            true
        }),
    );
    let (host, tasks, ..) = host_and_tasks(|_frame, _reason| {});
    let teardown = Teardown::with_cancel_bound(host, tasks, bound);
    teardown.hold_disk(reader.clone());
    (teardown, reader, reads)
}

/// A host runtime whose dead letters go to `dead_letter`, and an engine pool on it that waits on one stepped lane.
fn host_and_tasks(
    dead_letter: impl Fn(FrameBox, DeadLetterReason) + Send + Sync + 'static,
) -> (Arc<HostRuntime>, Arc<Tasks>, Arc<StepClock>, Arc<FakeTimeline>) {
    let settings = host_settings();
    let host =
        Arc::new(HostRuntime::start(&settings, AsyncIoOptions::default(), dead_letter).expect("the host starts"));
    let tasks = Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false)
        .map(Arc::new)
        .expect("the pool attaches");
    let clock = StepClock::new();
    let (lanes, mut timelines) = FakeTimeline::pool_stepped(&["lane"], &clock);
    tasks.watch(lanes).expect("the lanes open once");
    (host, tasks, clock, timelines.remove(0))
}

/// A layer that says when it was told to drain, and ends when the test says.
struct Gate {
    name: &'static str,
    order: Arc<Mutex<Vec<&'static str>>>,
    drained: Arc<Handoff<()>>,
    forced: Arc<Handoff<&'static str>>,
    ended: Mutex<Option<Callback>>,
}

impl Gate {
    fn end(&self) {
        let callback = self.ended.lock().unwrap().take().expect("the close asked for the end");
        callback();
    }
}

impl Drains for Gate {
    fn drain(&self) {
        self.order.lock().unwrap().push(self.name);
        self.drained.send(());
    }

    fn when_drained(&self, callback: Callback) -> Result<(), Callback> {
        *self.ended.lock().unwrap() = Some(callback);
        Ok(())
    }

    fn force(&self) {
        self.forced.send(self.name);
    }
}

#[test]
fn a_graceful_close_drains_each_layer_only_after_the_one_above_it_ended_and_the_pool_last() {
    let letters = Handoff::<DeadLetterReason>::new();
    let heard = Arc::clone(&letters);
    let (host, tasks, clock, timeline) = host_and_tasks(move |frame, reason| {
        // Dropping the frame tells its work that it never ran.
        drop(frame);
        heard.send(reason);
    });
    let teardown = Teardown::with_cancel_bound(host, Arc::clone(&tasks), Duration::from_secs(60));
    let order = Arc::new(Mutex::new(Vec::new()));
    let gates: Vec<Arc<Gate>> = ["top", "bottom"]
        .into_iter()
        .map(|name| {
            Arc::new(Gate {
                name,
                order: Arc::clone(&order),
                drained: Handoff::new(),
                forced: Handoff::new(),
                ended: Mutex::new(None),
            })
        })
        .collect();
    teardown.hold_layers(gates.iter().map(|gate| Arc::clone(gate) as Arc<dyn Drains>).collect());
    // A task the pool holds until the lane reaches its marker keeps the pool from ending.
    let held = Handoff::<bool>::new();
    let marker = timeline.submit(Duration::from_millis(1), &[]);
    let work = Arc::clone(&held);
    assert!(tasks.after(marker, step(Kind::Startup, 0, move || work.send(true))));
    let closed = Handoff::<()>::new();
    let signal = Arc::clone(&closed);
    let closer = Arc::clone(&teardown);
    let thread = thread::spawn(move || {
        closer.close();
        signal.send(());
    });
    assert!(
        gates[0].drained.wait(HANG).is_ok(),
        "the top layer was never told to drain"
    );
    assert_eq!(
        *order.lock().unwrap(),
        ["top"],
        "the layer below drained before the top one ended"
    );
    let early = Handoff::<bool>::new();
    let work = Arc::clone(&early);
    assert!(
        tasks.run(Kind::Startup, 1, move || work.send(true)),
        "the pool closed while a layer above it was still draining"
    );
    assert_eq!(early.wait(HANG).ok(), Some(true));
    gates[0].end();
    assert!(
        gates[1].drained.wait(HANG).is_ok(),
        "the bottom layer was never told to drain"
    );
    gates[1].end();
    // The last layer ended, so the pool is closing; it still holds the task behind the marker, so it has not
    // ended and still takes a task.
    let late = Handoff::<bool>::new();
    let work = Arc::clone(&late);
    assert!(
        tasks.offer(transition(
            Kind::Startup,
            0,
            (),
            |_| (),
            move |(), ran| work.send(ran.is_some())
        )),
        "the pool refused a task before it ended"
    );
    assert_eq!(
        late.wait(HANG).ok(),
        Some(true),
        "the task the closing pool took never ran"
    );
    clock.advance_by(Duration::from_millis(1));
    assert_eq!(held.wait(HANG).ok(), Some(true), "the task the pool held never ran");
    assert!(closed.wait(HANG).is_ok(), "the close never reached the lattice");
    thread.join().expect("the closer ended");
}

/// What a quantum holds: tells `released` when it is dropped.
struct Lease {
    released: Arc<Handoff<()>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.released.send(());
    }
}

/// A stage that waits for a time the stepped clock never reaches.
struct Waits {
    until: Instant,
}

impl Stage<Lease> for Waits {
    fn run(&self, _quantum: &Lease, _cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        Err(StageError::RetryAt(self.until))
    }
}

/// A graph of one `stage` on `host`'s lattice.
fn graph_of<Q: Send + Sync + 'static>(
    host: &HostRuntime,
    clock: &Arc<StepClock>,
    stage: Arc<dyn Stage<Q>>,
) -> Arc<StageGraph<Q>> {
    let (lanes, _timelines) = FakeTimeline::pool_stepped(&["lane"], clock);
    let graph_clock = Clock::stepped(Arc::clone(clock));
    let mut spec = StageGraphSpec::new();
    spec.stage(StageSpec {
        name: "waits",
        lanes: Vec::new(),
    });
    StageGraph::new(
        spec,
        vec![stage],
        GraphRuntime {
            lanes,
            clock: graph_clock,
            retries: Arc::new(RetryCounts::default()),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        host.lattice(),
        NonZeroUsize::MIN,
        |quantum, _outcome| drop(quantum),
    )
    .expect("the graph is built")
}

/// A graph whose one quantum waits for ever.
fn waiting_graph(host: &HostRuntime, clock: &Arc<StepClock>) -> Arc<StageGraph<Lease>> {
    let until = Clock::stepped(Arc::clone(clock)).now() + Duration::from_secs(3600);
    graph_of(host, clock, Arc::new(Waits { until }))
}

#[test]
fn a_forced_close_releases_what_the_quantum_of_a_graph_that_waits_for_ever_holds() {
    let (host, tasks, clock, _timeline) = host_and_tasks(|frame, _reason| drop(frame));
    let released = Handoff::<()>::new();
    let graph = waiting_graph(&host, &clock);
    drop(
        graph
            .start(
                Lease {
                    released: Arc::clone(&released),
                },
                [],
                None,
            )
            .expect("the quantum starts"),
    );
    let teardown = Teardown::with_cancel_bound(host, tasks, Duration::from_millis(10));
    teardown.hold_layers(vec![Arc::clone(&graph) as Arc<dyn Drains>]);
    // The graph holds a quantum that never ends, so the graceful close never reaches the lattice: it is forced.
    teardown.close();
    assert!(
        released.wait(HANG).is_ok(),
        "the forced close left the quantum alive, holding what it held"
    );
}

#[test]
fn a_forced_close_ends_the_layers_from_the_bottom_up_and_the_task_pool_last() {
    let letters = Handoff::<DeadLetterReason>::new();
    let heard = Arc::clone(&letters);
    let (host, tasks, clock, timeline) = host_and_tasks(move |frame, reason| {
        drop(frame);
        heard.send(reason);
    });
    let teardown = Teardown::with_cancel_bound(host, Arc::clone(&tasks), Duration::from_millis(10));
    let order = Arc::new(Mutex::new(Vec::new()));
    let gates: Vec<Arc<Gate>> = ["top", "bottom"]
        .into_iter()
        .map(|name| {
            Arc::new(Gate {
                name,
                order: Arc::clone(&order),
                drained: Handoff::new(),
                forced: Handoff::new(),
                ended: Mutex::new(None),
            })
        })
        .collect();
    teardown.hold_layers(gates.iter().map(|gate| Arc::clone(gate) as Arc<dyn Drains>).collect());
    let held = Handoff::<bool>::new();
    let marker = timeline.submit(Duration::from_millis(1), &[]);
    let work = Arc::clone(&held);
    assert!(tasks.after(
        marker,
        transition(Kind::Startup, 0, (), |_| (), move |(), ran| work.send(ran.is_some()))
    ));
    // The top layer never ends, so the close is forced.
    teardown.close();
    assert_eq!(
        gates[1].forced.wait(HANG).ok(),
        Some("bottom"),
        "the bottom layer was never forced"
    );
    assert_eq!(
        gates[0].forced.wait(HANG).ok(),
        Some("top"),
        "the top layer was never forced"
    );
    assert_eq!(
        held.wait(HANG).ok(),
        Some(false),
        "the task the forced close found in the pool ran, or was lost without being told"
    );
    drop((clock, letters));
}

fn read_of_one_use(reader: &DiskReader) -> Arc<Mutex<Vec<String>>> {
    let failures = Arc::new(Mutex::new(Vec::new()));
    let told = Arc::clone(&failures);
    let use_ = DiskUse {
        name: "w".to_string(),
        file_offset: 0,
        bytes: 100,
        slot: 0,
    };
    reader
        .enqueue(1, vec![use_], Arc::new(move |why| told.lock().unwrap().push(why)))
        .expect("accepted");
    failures
}

#[test]
fn closing_the_teardown_closes_the_disk_reader_once() {
    let (teardown, reader, reads) = teardown_with_disk(Duration::from_secs(10));
    teardown.close();
    assert!(!teardown.disk_stuck(), "no read was in flight");
    // A closed reader reads nothing more: a use posted to it is failed, and no read starts.
    let failures = read_of_one_use(&reader);
    assert_eq!(failures.lock().unwrap().len(), 1);
    assert!(reads.0.lock().unwrap().is_empty());
    // The reader was taken: a second close has none to close and is harmless.
    teardown.close();
    assert!(!teardown.disk_stuck());
}

#[test]
fn a_read_still_in_flight_when_the_close_gives_up_marks_the_disk_stuck() {
    let (teardown, reader, reads) = teardown_with_disk(Duration::from_millis(1));
    let _failures = read_of_one_use(&reader);
    assert_eq!(reads.0.lock().unwrap().len(), 1);
    teardown.close();
    assert!(teardown.disk_stuck(), "the window may still be written to");
}

#[test]
fn a_forced_close_with_a_read_in_flight_marks_the_disk_stuck_and_one_without_does_not() {
    let (teardown, reader, reads) = teardown_with_disk(Duration::from_secs(10));
    let _failures = read_of_one_use(&reader);
    assert_eq!(reads.0.lock().unwrap().len(), 1);
    teardown.close_by(Closing::Forced);
    assert!(teardown.disk_stuck(), "the window may still be written to");
    let (clean, _reader, _reads) = teardown_with_disk(Duration::from_secs(10));
    clean.close_by(Closing::Forced);
    assert!(!clean.disk_stuck(), "no read was in flight");
}

#[path = "runtime/overlap.rs"]
mod overlap;

#[test]
fn dense_start_requests_the_dense_source_catalog() {
    let (_, ready) = EngineRuntime::start_composite_with(
        &host_settings(),
        Path::new("unused"),
        None,
        Composite::default(),
        None,
        None,
        |_, _, _, _, images, modules, opened| {
            assert!(opened.is_none());
            assert!(images.is_none());
            assert!(matches!(modules, ModuleSet::Dense));
            Err(EngineError::Runtime("build observed".into()))
        },
    );
    assert!(matches!(ready.take(), Some(Err(EngineError::Runtime(message))) if message == "build observed"));
}

#[test]
fn flash_build_requests_only_flash_source_modules() {
    let result = build_flash_with(
        &host_settings(),
        Path::new("unused"),
        None,
        None,
        |_, _, _, composite, images, modules, opened| {
            assert!(opened.is_none());
            assert!(composite.is_empty());
            assert!(images.is_none());
            assert!(matches!(modules, ModuleSet::Flash));
            Err(EngineError::Runtime("build observed".into()))
        },
    );
    assert!(matches!(result, Err(EngineError::Runtime(message)) if message == "build observed"));
}

#[path = "runtime/failed_startup_release.rs"]
mod failed_startup_release;

#[test]
fn the_dense_public_entry_refuses_a_qwen4_companion_before_loading_cuda() {
    let mut settings = Settings::with_model(Default::default());
    settings.qwen4_compact_expert_bank = Some("unused-companion.bank".into());
    let (owner, startup) = EngineRuntime::start(&settings, Path::new("unused-native-library"));
    let Err(error) = startup.wait(HANG).expect("dense startup never reported its refusal") else {
        panic!("a dense runtime accepted the Qwen4-only companion");
    };
    assert!(
        error
            .to_string()
            .contains("compact expert companion requires the Qwen4 Flash engine")
    );
    drop(owner);
}

#[test]
fn a_flash_start_with_a_companion_requests_the_compact_source_catalog() {
    let mut settings = host_settings();
    settings.qwen4_compact_expert_bank = Some("experts.bank".into());
    let result = build_flash_with(
        &settings,
        Path::new("unused"),
        None,
        None,
        |_, _, _, _, images, modules, opened| {
            assert!(opened.is_none());
            assert!(images.is_none());
            assert!(matches!(modules, ModuleSet::FlashCompact));
            Err(EngineError::Runtime("build observed".into()))
        },
    );
    assert!(matches!(result, Err(EngineError::Runtime(message)) if message == "build observed"));
}
