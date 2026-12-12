// The host runtime's lifecycle: start refusals, spawn, and the shutdown's own steps (intake denied, the pool's queued
// frames dropped unrun, a return at once inside a frame, and the drop of an open runtime starting the shutdown).

use std::path::Path;
#[allow(
    clippy::disallowed_types,
    reason = "the gate below blocks one worker on a lock the test opens"
)]
use std::sync::{Condvar, Mutex};

use euhedral_core::frames::FrameBox;
use euhedral_hardware_utils::affinity;
use euhedral_hardware_utils::util::CpuSet;
use euhedral_inference_settings::{CpuList, ModelSettings};
use euhedral_io::OpenSpec;

use super::*;
use crate::Handoff;

/// The longest a test waits for work that must finish; a miss means the work never happened.
const HANG: Duration = Duration::from_secs(60);

fn settings() -> Settings {
    Settings::with_model(ModelSettings::default())
}

fn started() -> HostRuntime {
    HostRuntime::start(&settings(), AsyncIoOptions::default()).expect("the runtime starts with default settings")
}

/// A runtime with one worker, which takes one frame at a time. Its shutdown timeout is far beyond [`HANG`], so a
/// close that waited for the lattice inside a frame would hang the test into its hang guard.
fn one_worker() -> HostRuntime {
    let mut settings = settings();
    // A CPU this process may run on: the one the test thread is on now.
    let cpu = affinity::current_cpu().unwrap_or(0);
    settings.host.cpus = Auto::Value(CpuList::parse(&cpu.to_string()).expect("a CPU list"));
    settings.host.max_batch_size = Auto::Value(1);
    settings.server.shutdown_timeout = HANG * 60;
    HostRuntime::start(&settings, AsyncIoOptions::default()).expect("the runtime starts on one CPU")
}

/// Whether `io` refuses a new operation.
fn io_refuses(io: &AsyncIo) -> bool {
    io.open_path(
        Path::new("unused"),
        OpenSpec::default(),
        Box::new(|_| OnceFrame::ordered(0, |_| {}).into()),
    )
    .is_err()
}

/// Whether the shutdown of `lattice` has begun: a running lattice refuses a placement policy as running, a closing
/// one as closed.
fn lattice_closing(lattice: &ControlPlaneLattice) -> bool {
    let policy = |_: &mut FrameBox, _: &CpuSet| false;
    matches!(lattice.set_placement_policy(policy), Err(LatticeError::Closed))
}

#[test]
fn start_refuses_zero_task_parallelism_naming_the_value() {
    let mut settings = settings();
    settings.host.task_parallelism = 0;
    let error = HostRuntime::start(&settings, AsyncIoOptions::default()).expect_err("zero partitions are refused");
    assert!(matches!(error, StartError::TaskParallelism(0)), "refused as {error:?}");
    assert!(
        error.to_string().contains("got 0"),
        "the message names the value: {error}"
    );
}

#[test]
fn start_refuses_cpus_that_leave_no_worker_naming_the_value() {
    let mut settings = settings();
    settings.host.cpus = Auto::Value(CpuList::parse("100000").expect("a CPU list"));
    let error = HostRuntime::start(&settings, AsyncIoOptions::default()).expect_err("no worker can run");
    assert!(matches!(error, StartError::NoWorkers { .. }), "refused as {error:?}");
    assert!(
        error.to_string().contains("100000"),
        "the message names the value: {error}"
    );
}

/// A gate a worker blocks on until the test opens it. A worker cannot wait on a `Handoff` (only threads outside the
/// lattice may), so the gate is a lock and a condition variable; the wait has a hang deadline.
#[allow(
    clippy::disallowed_types,
    reason = "the test blocks one worker on a gate it opens itself"
)]
struct Gate {
    open: Mutex<bool>,
    changed: Condvar,
}

#[allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "the test blocks one worker on a gate it opens itself, with a hang deadline"
)]
impl Gate {
    fn new() -> Arc<Gate> {
        Arc::new(Gate {
            open: Mutex::new(false),
            changed: Condvar::new(),
        })
    }

    fn open(&self) {
        *self.open.lock().expect("the gate's lock") = true;
        self.changed.notify_all();
    }

    /// Whether the gate opened within the hang deadline.
    fn wait(&self) -> bool {
        let open = self.open.lock().expect("the gate's lock");
        let (open, _) = self
            .changed
            .wait_timeout_while(open, HANG, |open| !*open)
            .expect("the gate's lock");
        *open
    }
}

/// Opens a gate when dropped, so a failed assertion cannot leave a worker blocked.
struct Release(Arc<Gate>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// Starts a frame that blocks the only worker until `gate` opens, and returns once it runs.
fn block_worker(runtime: &HostRuntime, gate: &Arc<Gate>) {
    let started = Handoff::new();
    let (sender, gate) = (Arc::clone(&started), Arc::clone(gate));
    let spawned = runtime.spawn_unordered(move |ran| {
        sender.send(ran);
        assert!(
            gate.wait(),
            "the gate never opened: the test did not release the worker"
        );
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    assert!(
        started.wait(HANG).expect("the blocking frame started"),
        "the blocking frame ran"
    );
}

#[test]
fn a_spawned_frame_runs_on_a_worker() {
    let runtime = started();
    let done = Handoff::new();
    let sender = Arc::clone(&done);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "an open runtime takes work"
    );
    assert!(done.wait(HANG).expect("the frame was called"), "the frame ran");
    runtime.close().wait();
}

#[test]
fn close_denies_new_io_and_begins_the_lattice_shutdown() {
    let runtime = started();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    assert!(!io_refuses(&io), "an open runtime's I/O takes operations");
    assert!(!lattice_closing(&lattice), "an open runtime's lattice is running");

    let closing = runtime.close();
    assert!(io_refuses(&io), "the I/O refuses new operations once close returned");
    assert!(lattice_closing(&lattice), "the lattice's shutdown began");
    closing.wait();
}

#[test]
fn a_frame_queued_in_the_pool_at_close_never_runs_and_hears_false() {
    let runtime = one_worker();
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    // The only worker is inside the blocking frame, so this frame stays queued in the pool.
    let behind = Handoff::new();
    let sender = Arc::clone(&behind);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "a frame queues behind the busy worker"
    );

    let closing = runtime.close();
    assert_eq!(
        behind.take(),
        Some(false),
        "close dropped the queued frame unrun before it returned"
    );
    drop(release);
    closing.wait();
    assert!(!behind.is_set(), "the dropped frame was called once");
}

/// Runs `end` on the runtime inside a frame on its only worker, and returns once the frame finished. The frame takes
/// the runtime only after the test handed it over, behind a gate.
fn end_inside_a_frame(runtime: HostRuntime, end: impl FnOnce(HostRuntime) + Send + 'static) {
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let slot = Handoff::new();
    let finished = Handoff::new();
    let (inside, taken, signal) = (Arc::clone(&gate), Arc::clone(&slot), Arc::clone(&finished));
    let spawned = runtime.spawn_unordered(move |ran| {
        assert!(ran, "the frame ran");
        assert!(
            inside.wait(),
            "the gate never opened: the test did not hand the runtime over"
        );
        end(taken
            .take()
            .expect("the runtime was handed over before the gate opened"));
        signal.send(());
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    slot.send(runtime);
    drop(release);
    finished
        .wait(HANG)
        .expect("the frame never finished: ending the runtime inside it blocked");
}

#[test]
fn close_inside_a_frame_returns_and_the_frame_finishes() {
    let runtime = one_worker();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    let handle = Arc::new(Handoff::new());
    let sender = Arc::clone(&handle);
    end_inside_a_frame(runtime, move |runtime| sender.send(runtime.close()));
    assert!(io_refuses(&io), "the close inside the frame stopped the I/O's intake");
    assert!(
        lattice_closing(&lattice),
        "the close inside the frame began the lattice's shutdown"
    );
    assert!(handle.take().is_some(), "close returned its handle inside the frame");
    lattice.close().wait();
}

#[test]
fn dropping_an_open_runtime_starts_the_shutdown() {
    let runtime = started();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    drop(runtime);
    assert!(io_refuses(&io), "the drop stopped the I/O's intake");
    assert!(lattice_closing(&lattice), "the drop began the lattice's shutdown");
    lattice.close().wait();
}

#[test]
fn dropping_an_open_runtime_inside_a_frame_returns_and_starts_the_shutdown() {
    let runtime = one_worker();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    end_inside_a_frame(runtime, drop);
    assert!(io_refuses(&io), "the drop inside the frame stopped the I/O's intake");
    assert!(
        lattice_closing(&lattice),
        "the drop inside the frame began the lattice's shutdown"
    );
    lattice.close().wait();
}
