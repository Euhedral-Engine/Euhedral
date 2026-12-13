//! The forward pipeline's contract on the fake device: each sequence runs head, sequence, tail in order across its
//! batch's lanes, the batches in order, a failure ends the pass with its error without stalling it, a graceful close
//! of the host waits for a pass in flight, and a forced close frees what the pipeline holds.

#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a test: the calls record what they were given under a mutex the test reads once the pass has ended"
)]

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use euhedral_gpu::fake::{FakeEnqueue, FakeGpu, FakeLaneEnqueue, FakeQueue};
use euhedral_gpu::{GpuError, GraphHold, Lane, StreamOptions, open_shared_lanes};
use euhedral_graph::{ControlError, LaneControl, LaneId, LanePool, Marker, QueueId, RetireSlot, Timeline};
use euhedral_inference_cuda::lanes::Unmarked;
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

use super::{CallError, Calls, Done, ForwardError, Pass, Pipeline, Shared, Site};

const HANG: Duration = Duration::from_secs(60);
const SLOTS: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Empty,
    Loaded,
    Ran,
}

/// How many retirements the graph armed on the lanes, which it does for a batch only once every stage of the batch
/// submitted: from then on a forced close cannot end the batch killed.
#[derive(Debug, Default)]
struct Retirements {
    armed: Mutex<usize>,
    changed: Condvar,
}

impl Retirements {
    fn arm(&self) {
        *self.armed.lock().expect("the count is never poisoned") += 1;
        self.changed.notify_all();
    }

    /// Waits for `count` retirements to be armed, up to the hang deadline.
    fn wait_for(&self, count: usize) {
        let armed = self.armed.lock().expect("the count is never poisoned");
        let (_armed, timeout) = self
            .changed
            .wait_timeout_while(armed, HANG, |armed| *armed < count)
            .expect("the count is never poisoned");
        assert!(
            !timeout.timed_out(),
            "the graph never armed the retirement of {count} batches"
        );
    }
}

/// A fake lane whose device runs what a retirement queued on it as soon as it is queued, while the device is
/// `running`: the notification the graph arms behind a stage's marker is work of the device, which the fake does not
/// run by itself.
#[derive(Debug)]
struct Stepped {
    queue: Arc<FakeQueue>,
    gpu: Arc<FakeGpu>,
    running: Arc<AtomicBool>,
    retirements: Arc<Retirements>,
}

impl Timeline for Stepped {
    fn id(&self) -> QueueId {
        Timeline::id(&*self.queue)
    }

    fn completed(&self) -> u64 {
        self.queue.completed()
    }

    fn issued(&self) -> u64 {
        self.queue.issued()
    }

    fn name(&self) -> &str {
        self.queue.name()
    }

    fn control(&self) -> Option<&dyn LaneControl> {
        Some(self)
    }
}

impl LaneControl for Stepped {
    fn await_marker(&self, marker: Marker) -> Result<(), ControlError> {
        self.queue.await_marker(marker)
    }

    fn notify_retired(&self, slot: &Arc<RetireSlot>) -> Result<(), ControlError> {
        let queued = self.queue.notify_retired(slot);
        self.retirements.arm();
        if self.running.load(Ordering::SeqCst) {
            self.gpu.run_until_idle();
        }
        queued
    }

    fn confirm_retired(&self, status: i32) -> Option<ControlError> {
        self.queue.confirm_retired(status)
    }
}

impl Lane for Stepped {
    type Gpu = FakeGpu;
    type Enqueue<'a> = FakeLaneEnqueue<'a>;
    type Held<'a> = FakeEnqueue<'a>;

    fn lane(&self) -> LaneId {
        Lane::lane(&*self.queue)
    }

    fn submit<R>(&self, f: impl FnOnce(&mut FakeLaneEnqueue<'_>) -> Result<R, GpuError>) -> Result<R, GpuError> {
        self.queue.submit(f)
    }

    fn submit_marked_after<R>(
        &self,
        waits: &[Marker],
        f: impl FnOnce(&mut FakeLaneEnqueue<'_>) -> Result<R, GpuError>,
    ) -> Result<(R, Marker), GpuError> {
        self.queue.submit_marked_after(waits, f)
    }

    fn submit_held<R>(
        &self,
        hold: &mut GraphHold,
        f: impl FnOnce(&mut FakeEnqueue<'_>) -> Result<R, GpuError>,
    ) -> Result<R, GpuError> {
        self.queue.submit_held(hold, f)
    }

    fn mark(&self) -> Result<Marker, GpuError> {
        self.queue.mark()
    }
}

/// One call as the pipeline made it: the call, the batch it was for, and what it waited for and produced.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Event {
    call: &'static str,
    first: u32,
    index: u32,
    waits: Vec<Marker>,
    marker: Marker,
}

/// What one pass reads and writes on the host: the sequences' inputs, the batch buffer the calls share and the
/// outputs, with the calls' record.
struct Script {
    inputs: Vec<u64>,
    batch: usize,
    buffer: Mutex<Vec<u64>>,
    stages: Mutex<Vec<Stage>>,
    outputs: Mutex<Vec<Option<u64>>>,
    events: Mutex<Vec<Event>>,
    tails: AtomicU32,
    heads: AtomicU32,
    /// How many heads answer `Busy` before one is queued.
    busy: AtomicU32,
    /// The sequence whose `sequence` call fails.
    failing: Option<u32>,
    /// Told when the last batch's tail was queued.
    queued: Handoff<()>,
    /// Told when the failing sequence failed.
    raised: Handoff<()>,
    /// How many holders of the script there were when the caller was told: the test's own is one.
    holders_at_done: Arc<AtomicUsize>,
}

impl Script {
    fn new(sequences: u32, batch: usize) -> Arc<Script> {
        Script::with_failure(sequences, batch, None)
    }

    fn with_failure(sequences: u32, batch: usize, failing: Option<u32>) -> Arc<Script> {
        Arc::new(Script {
            inputs: (0..sequences).map(|index| u64::from(index) * 10 + 1).collect(),
            batch,
            buffer: Mutex::new(vec![0; batch]),
            stages: Mutex::new(vec![Stage::Empty; batch]),
            outputs: Mutex::new(vec![None; sequences as usize]),
            events: Mutex::new(Vec::new()),
            tails: AtomicU32::new(0),
            heads: AtomicU32::new(0),
            busy: AtomicU32::new(0),
            failing,
            queued: Handoff::empty(),
            raised: Handoff::empty(),
            holders_at_done: Arc::new(AtomicUsize::new(usize::MAX)),
        })
    }

    /// What the layer does to one sequence's state.
    fn layer(state: u64) -> u64 {
        state * 3 + 7
    }

    fn reference(&self) -> Vec<Option<u64>> {
        self.inputs.iter().map(|&state| Some(Self::layer(state))).collect()
    }

    fn record(&self, call: &'static str, first: u32, index: u32, site: &Site<'_, Stepped>, marker: Marker) {
        self.events.lock().expect("the record is never poisoned").push(Event {
            call,
            first,
            index,
            waits: site.waits.to_vec(),
            marker,
        });
    }
}

/// A slot that counts when it is dropped, which is when its KV lease is released.
struct Probe {
    drops: Arc<AtomicUsize>,
    /// The pipeline's shared state, once the pipeline is built, and whether the caller was still owed its answer when
    /// a slot was freed.
    shared: Arc<OnceLock<Weak<Shared<Fake>>>>,
    owed: Arc<AtomicBool>,
}

impl Drop for Probe {
    fn drop(&mut self) {
        let shared = self.shared.get().and_then(Weak::upgrade);
        if shared.is_some_and(|shared| shared.done.is_set()) {
            self.owed.store(true, Ordering::SeqCst);
        }
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

fn wrong(what: &str) -> CallError {
    CallError::Failed(ForwardError::Invalid(what.to_owned()))
}

/// The calls on the fake device. While `running`, the device runs everything queued as soon as a call queued it.
struct Fake {
    gpu: Arc<FakeGpu>,
    running: Arc<AtomicBool>,
    retired: Arc<AtomicUsize>,
}

impl Fake {
    fn queue(&self, site: &Site<'_, Stepped>) -> Result<Marker, CallError> {
        let marker = site.submit(|_| Ok(()))?;
        if self.running.load(Ordering::SeqCst) {
            self.gpu.run_until_idle();
        }
        Ok(marker)
    }
}

impl Calls for Fake {
    type Lane = Stepped;
    type Main = ();
    type Slot = Probe;
    type Pass = Arc<Script>;

    fn head(
        &self,
        pass: &Arc<Script>,
        _: &mut (),
        site: &Site<'_, Stepped>,
        first: u32,
        count: u32,
    ) -> Result<Marker, CallError> {
        if pass
            .busy
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |busy| busy.checked_sub(1))
            .is_ok()
        {
            return Err(CallError::Busy);
        }
        if pass.tails.load(Ordering::SeqCst) != first / pass.batch as u32 {
            return Err(wrong("a head ran before the tail of the batch before it"));
        }
        pass.heads.fetch_add(1, Ordering::SeqCst);
        let marker = self.queue(site)?;
        let mut buffer = pass.buffer.lock().expect("the buffer is never poisoned");
        let mut stages = pass.stages.lock().expect("the stages are never poisoned");
        for index in 0..count as usize {
            buffer[index] = pass.inputs[first as usize + index];
            stages[index] = Stage::Loaded;
        }
        pass.record("head", first, 0, site, marker);
        Ok(marker)
    }

    fn sequence(
        &self,
        pass: &Arc<Script>,
        _: &mut Probe,
        site: &Site<'_, Stepped>,
        index: u32,
    ) -> Result<Marker, CallError> {
        if pass.failing == Some(index) {
            pass.raised.send(());
            return Err(wrong("the sequence failed"));
        }
        let marker = self.queue(site)?;
        let mut stages = pass.stages.lock().expect("the stages are never poisoned");
        if stages[index as usize] != Stage::Loaded {
            return Err(wrong("a sequence ran before its head"));
        }
        stages[index as usize] = Stage::Ran;
        let mut buffer = pass.buffer.lock().expect("the buffer is never poisoned");
        buffer[index as usize] = Script::layer(buffer[index as usize]);
        pass.record("sequence", 0, index, site, marker);
        Ok(marker)
    }

    fn tail(
        &self,
        pass: &Arc<Script>,
        _: &mut (),
        site: &Site<'_, Stepped>,
        first: u32,
        count: u32,
    ) -> Result<Marker, CallError> {
        let marker = self.queue(site)?;
        let mut stages = pass.stages.lock().expect("the stages are never poisoned");
        let buffer = pass.buffer.lock().expect("the buffer is never poisoned");
        let mut outputs = pass.outputs.lock().expect("the outputs are never poisoned");
        for index in 0..count as usize {
            if stages[index] != Stage::Ran {
                return Err(wrong("a tail ran before every sequence of its batch"));
            }
            outputs[first as usize + index] = Some(buffer[index]);
            stages[index] = Stage::Empty;
        }
        pass.record("tail", first, 0, site, marker);
        pass.tails.fetch_add(1, Ordering::SeqCst);
        if first as usize + count as usize == pass.inputs.len() {
            pass.queued.send(());
        }
        Ok(marker)
    }

    fn retire(&self, slots: &mut [Probe]) {
        self.retired.fetch_add(slots.len(), Ordering::SeqCst);
    }
}

struct Rig {
    gpu: Arc<FakeGpu>,
    host: Arc<HostRuntime>,
    pipeline: Pipeline<Fake>,
    running: Arc<AtomicBool>,
    retirements: Arc<Retirements>,
    retired: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
    /// A slot was freed while the caller was still owed its answer.
    owed: Arc<AtomicBool>,
}

fn rig(running: bool) -> Rig {
    let gpu = FakeGpu::new();
    let names: Vec<String> = (0..=SLOTS).map(|lane| format!("lane{lane}")).collect();
    let named: Vec<(&str, StreamOptions)> = names
        .iter()
        .map(|name| (name.as_str(), StreamOptions::default()))
        .collect();
    let lanes = open_shared_lanes(&gpu, &named).expect("the fake device opens its lanes");
    let host = Arc::new(
        HostRuntime::start(
            &Settings::with_model(ModelSettings::default()),
            AsyncIoOptions::default(),
            |frame, _| drop(frame),
        )
        .expect("the host starts"),
    );
    let (running, retired, drops) = (
        Arc::new(AtomicBool::new(running)),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let retirements = Arc::new(Retirements::default());
    let stepped: Vec<Arc<Stepped>> = (0..lanes.pool.len())
        .map(|lane| {
            let queue = lanes.pool.lane(LaneId(lane as u16)).expect("the lane exists");
            Arc::new(Stepped {
                queue: Arc::clone(queue),
                gpu: Arc::clone(&gpu),
                running: Arc::clone(&running),
                retirements: Arc::clone(&retirements),
            })
        })
        .collect();
    let pool = Arc::new(LanePool::typed(stepped).expect("the lanes make a pool"));
    let calls = Fake {
        gpu: Arc::clone(&gpu),
        running: Arc::clone(&running),
        retired: Arc::clone(&retired),
    };
    let (shared, owed) = (Arc::new(OnceLock::new()), Arc::new(AtomicBool::new(false)));
    let slots = (0..SLOTS)
        .map(|_| Probe {
            drops: Arc::clone(&drops),
            shared: Arc::clone(&shared),
            owed: Arc::clone(&owed),
        })
        .collect();
    let pipeline = Pipeline::new(
        calls,
        (),
        slots,
        &gpu,
        pool,
        NonZeroUsize::new(2).expect("two partitions"),
        Arc::clone(&host),
    )
    .expect("the pipeline is built");
    assert!(shared.set(Arc::downgrade(&pipeline.shared)).is_ok());
    Rig {
        gpu,
        host,
        pipeline,
        running,
        retirements,
        retired,
        drops,
        owed,
    }
}

impl Rig {
    /// Starts a pass over the script's sequences; the handoff holds how it ended.
    fn start(&self, script: &Arc<Script>) -> Result<Arc<Handoff<Result<(), ForwardError>>>, ForwardError> {
        let ended = Handoff::new();
        let tell = Arc::clone(&ended);
        let (watched, holders) = (Arc::downgrade(script), Arc::clone(&script.holders_at_done));
        let done: Done = Box::new(move |result| {
            holders.store(watched.strong_count(), Ordering::SeqCst);
            tell.send(result);
        });
        self.pipeline.run(
            Arc::clone(script),
            script.inputs.len() as u32,
            script.batch as u32,
            done,
        )?;
        Ok(ended)
    }

    fn pass(&self, script: &Arc<Script>) -> Result<(), ForwardError> {
        self.start(script)
            .expect("the pass starts")
            .wait(HANG)
            .expect("the pass never ended")
    }

    /// Hears that the host's close has run to the lattice, which it does once every layer above it is empty.
    fn drained(&self) -> Arc<Handoff<()>> {
        let reached = Handoff::new();
        let tell = Arc::clone(&reached);
        assert!(self.host.on_complete(Box::new(move || tell.send(()))).is_ok());
        reached
    }
}

fn position(events: &[Event], call: &str, first: u32) -> usize {
    events
        .iter()
        .position(|event| event.call == call && event.first == first)
        .unwrap_or_else(|| panic!("no {call} of the batch at {first}"))
}

#[test]
fn a_pass_over_several_batches_gives_every_sequence_the_layer_of_its_own_state() {
    let rig = rig(true);
    // Seven sequences in batches of three: two full batches and a short one.
    let script = Script::new(7, SLOTS);
    assert!(rig.pass(&script).is_ok());
    assert_eq!(*script.outputs.lock().expect("never poisoned"), script.reference());
    assert_eq!(
        rig.retired.load(Ordering::SeqCst),
        SLOTS,
        "the pass published every slot once"
    );
}

#[test]
fn the_stages_of_a_sequence_run_head_then_sequence_then_tail_and_the_batches_in_order() {
    let rig = rig(true);
    let script = Script::new(7, SLOTS);
    assert!(rig.pass(&script).is_ok());
    let events = script.events.lock().expect("never poisoned").clone();
    for first in [0, 3, 6] {
        let head = &events[position(&events, "head", first)];
        let tail = &events[position(&events, "tail", first)];
        let count = (7 - first).min(3);
        let sequences: Vec<&Event> = events
            .iter()
            .filter(|event| event.call == "sequence" && event.waits.contains(&head.marker))
            .collect();
        // Each of the batch's sequences waits for its head's marker on its own lane, and the tail waits for each
        // sequence's marker.
        assert_eq!(
            sequences.len(),
            count as usize,
            "the sequences of the batch at {first} wait for its head"
        );
        for sequence in sequences {
            assert!(
                tail.waits.contains(&sequence.marker),
                "the tail of the batch at {first} does not wait for sequence {}",
                sequence.index
            );
            assert_eq!(
                sequence.marker.lane,
                LaneId(1 + sequence.index as u16),
                "sequence {} is on its slot's lane",
                sequence.index
            );
        }
        assert_eq!(head.marker.lane, LaneId(0));
        assert_eq!(tail.marker.lane, LaneId(0));
    }
    for batch in [(0, 3), (3, 6)] {
        assert!(
            position(&events, "tail", batch.0) < position(&events, "head", batch.1),
            "the batch at {} started before the batch at {} was through",
            batch.1,
            batch.0
        );
    }
}

#[test]
fn a_head_that_answers_busy_is_made_again_and_nothing_is_lost() {
    let rig = rig(true);
    let script = Script::new(4, 2);
    script.busy.store(3, Ordering::SeqCst);
    assert!(rig.pass(&script).is_ok());
    assert_eq!(*script.outputs.lock().expect("never poisoned"), script.reference());
    assert_eq!(
        script.heads.load(Ordering::SeqCst),
        2,
        "each batch's head was queued once"
    );
}

#[test]
fn a_failed_sequence_ends_the_pass_with_its_error_and_the_pipeline_runs_the_next_pass() {
    let rig = rig(true);
    // Sequence 1 of the first batch fails: the second batch is refused at its start.
    let script = Script::with_failure(6, 3, Some(1));
    let ended = rig.pass(&script);
    assert!(matches!(&ended, Err(ForwardError::Invalid(message)) if message == "the sequence failed"));
    assert_eq!(
        script.heads.load(Ordering::SeqCst),
        1,
        "the batch after the failure never started"
    );
    assert_eq!(rig.retired.load(Ordering::SeqCst), 0, "a failed pass publishes nothing");
    assert_eq!(rig.drops.load(Ordering::SeqCst), 0, "the slots stay with the pipeline");
    let next = Script::new(6, 3);
    assert!(rig.pass(&next).is_ok());
    assert_eq!(*next.outputs.lock().expect("never poisoned"), next.reference());
}

#[test]
fn a_second_pass_is_refused_while_one_runs() {
    let rig = rig(false);
    let script = Script::new(3, 3);
    let ended = rig.start(&script).expect("the first pass starts");
    let refused = rig.start(&Script::new(3, 3));
    assert!(matches!(refused, Err(ForwardError::Invalid(_))));
    script.queued.wait(HANG).expect("the tail was never queued");
    rig.running.store(true, Ordering::SeqCst);
    rig.gpu.run_until_idle();
    assert!(ended.wait(HANG).expect("the pass never ended").is_ok());
}

#[test]
fn a_graceful_close_of_the_host_lets_a_pass_in_flight_finish_first() {
    let rig = rig(false);
    let script = Script::new(5, 3);
    let ended = rig.start(&script).expect("the pass starts");
    script.queued.wait(HANG).expect("the last tail was never queued");
    // Everything is queued and the device has run none of it.
    let reached = rig.drained();
    rig.host.close_gracefully(Instant::now() + HANG);
    assert!(rig.host.admit().is_some(), "the pass in flight holds the host open");
    assert!(!ended.is_set());
    rig.running.store(true, Ordering::SeqCst);
    rig.gpu.run_until_idle();
    assert!(ended.wait(HANG).expect("the pass never ended").is_ok());
    reached.wait(HANG).expect("the host never drained after the pass");
    assert_eq!(*script.outputs.lock().expect("never poisoned"), script.reference());
}

#[test]
fn a_forced_close_frees_the_slots_only_once_the_device_is_through_with_the_pass() {
    let rig = rig(false);
    let script = Script::new(5, 3);
    let ended = rig.start(&script).expect("the pass starts");
    script.queued.wait(HANG).expect("the last tail was never queued");
    // The last tail returning is not the batch being through its stages: a close before the graph took the tail's
    // submission ends the batch killed. Both batches retire (and so submitted every stage) once armed.
    rig.retirements.wait_for(2);
    rig.pipeline.close();
    assert_eq!(
        rig.drops.load(Ordering::SeqCst),
        0,
        "the slots stay allocated while the device may still use them"
    );
    assert!(!ended.is_set(), "the pass ended before the device ran what it queued");
    rig.running.store(true, Ordering::SeqCst);
    rig.gpu.run_until_idle();
    ended
        .wait(HANG)
        .expect("the pass never ended")
        .expect("everything was queued: the pass completes");
    assert_eq!(
        rig.drops.load(Ordering::SeqCst),
        SLOTS,
        "the slots are freed once the device is through with the pass"
    );
    assert!(
        !rig.owed.load(Ordering::SeqCst),
        "a slot was freed before the caller's answer was taken from the pipeline"
    );
}

#[test]
fn closing_the_host_first_then_the_pipeline_tells_the_caller_unfenced_and_leaks_the_state() {
    let rig = rig(false);
    let script = Script::new(5, 3);
    let ended = rig.start(&script).expect("the pass starts");
    script.queued.wait(HANG).expect("the last tail was never queued");
    rig.host.close();
    rig.pipeline.strand();
    rig.gpu.run_until_idle();
    let result = ended.wait(HANG).expect("the pass never ended");
    assert!(matches!(result, Err(ForwardError::Unfenced(_))), "{result:?}");
    assert_eq!(
        rig.drops.load(Ordering::SeqCst),
        0,
        "the state the device may still use is leaked"
    );
    assert_eq!(
        rig.retired.load(Ordering::SeqCst),
        0,
        "a pass that was not fenced publishes nothing"
    );
}

#[test]
fn the_caller_is_told_after_the_job_of_the_pass_is_dropped() {
    let rig = rig(true);
    // Three batches: the job is shared by all of them, and the last to retire lets go of it first.
    let script = Script::new(7, SLOTS);
    assert!(rig.pass(&script).is_ok());
    assert_eq!(
        script.holders_at_done.load(Ordering::SeqCst),
        1,
        "the job is still held when the caller is told"
    );
}

#[test]
fn a_failed_pass_reports_its_error_only_after_the_device_is_through() {
    let rig = rig(false);
    let script = Script::with_failure(3, 3, Some(1));
    let ended = rig.start(&script).expect("the pass starts");
    script.raised.wait(HANG).expect("the sequence never failed");
    assert!(!ended.is_set(), "the pass ended before the device ran what it queued");
    rig.running.store(true, Ordering::SeqCst);
    rig.gpu.run_until_idle();
    let result = ended.wait(HANG).expect("the pass never ended");
    assert!(matches!(&result, Err(ForwardError::Invalid(message)) if message == "the sequence failed"));
    assert_eq!(script.holders_at_done.load(Ordering::SeqCst), 1);
}

#[test]
fn a_failed_launch_keeps_its_marker_for_the_retirement() {
    let rig = rig(true);
    let lane = rig
        .pipeline
        .shared
        .lanes
        .lane(LaneId(1))
        .expect("lane 1 exists")
        .clone();
    let unmarked = Unmarked::new(rig.pipeline.shared.lanes.len());
    let site = Site {
        lane: &*lane,
        waits: &[],
        unmarked: &unmarked,
    };
    let made = site.submit(|_| Err(ForwardError::Invalid("the launch failed".to_owned())));
    assert!(matches!(made, Err(CallError::Failed(ForwardError::Invalid(message))) if message == "the launch failed"));
    assert_eq!(
        unmarked.latest(Lane::lane(&*lane)),
        Some(1),
        "the marker of the failed submission is kept"
    );
}

#[test]
fn a_forced_close_of_an_idle_pipeline_frees_its_state_at_once_and_tells_no_one() {
    for strand in [false, true] {
        let rig = rig(true);
        let script = Script::new(4, 2);
        assert!(rig.pass(&script).is_ok());
        assert_eq!(rig.drops.load(Ordering::SeqCst), 0, "the slots rest between passes");
        if strand {
            rig.host.close();
            rig.pipeline.strand();
        } else {
            rig.pipeline.close();
        }
        assert_eq!(rig.drops.load(Ordering::SeqCst), SLOTS, "strand: {strand}");
    }
}

#[test]
fn closing_the_host_and_stranding_lets_go_of_the_owner_the_caller_held_and_tells_it_unfenced() {
    let owner = Arc::new(rig(false));
    let script = Script::new(5, 3);
    let (ended, watched) = (Handoff::new(), Arc::downgrade(&owner));
    let (tell, held) = (Arc::clone(&ended), Arc::clone(&owner));
    // The caller's continuation holds the owner of the pipeline, as a run does.
    let done: Done = Box::new(move |result| {
        let _ = &held;
        tell.send(result);
    });
    owner
        .pipeline
        .run(Arc::clone(&script), 5, 3, done)
        .expect("the pass starts");
    script.queued.wait(HANG).expect("the last tail was never queued");
    owner.host.close();
    owner.pipeline.strand();
    let result = ended.wait(HANG).expect("the caller was never told");
    assert!(matches!(result, Err(ForwardError::Unfenced(_))), "{result:?}");
    drop(owner);
    assert!(
        watched.upgrade().is_none(),
        "the owner is still held after the pass was ended"
    );
}

/// A pass whose batch `index` was refused after an earlier one retired: the caller hears the refusal.
fn refused_after_a_batch_retired(close_the_host_first: bool) {
    let rig = rig(true);
    let ended = Handoff::new();
    let tell = Arc::clone(&ended);
    rig.pipeline.shared.done.send(Box::new(move |result| tell.send(result)));
    assert!(rig.pipeline.shared.idle.take().is_some());
    let pass = Arc::new(Pass::<Fake> {
        state: Arc::clone(&rig.pipeline.shared),
        failed: AtomicBool::new(false),
        failure: Handoff::empty(),
        // Three batches, the first started and retired: the two that were refused are all that is left.
        remaining: AtomicU32::new(2),
        told: AtomicBool::new(false),
        _admission: rig.host.admit().expect("the host admits"),
    });
    if close_the_host_first {
        rig.host.close();
    }
    assert!(rig.pipeline.refused(&pass, 1, 3, "the graph is closed").is_ok());
    let result = ended.wait(HANG).expect("the caller was never told");
    assert!(
        matches!(&result, Err(ForwardError::Invalid(message)) if message.contains("took no more batches")),
        "{result:?}"
    );
    assert!(
        rig.pipeline.shared.idle.is_set(),
        "the pipeline is free for the next pass"
    );
}

#[test]
fn a_refusal_after_the_first_batch_ends_the_pass_with_it_from_a_frame() {
    refused_after_a_batch_retired(false);
}

#[test]
fn a_refusal_after_the_first_batch_still_tells_the_caller_when_the_host_has_closed() {
    refused_after_a_batch_retired(true);
}
