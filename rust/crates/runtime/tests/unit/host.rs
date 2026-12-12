// The host runtime's lifecycle on a real lattice: start refusals, spawn, a graceful close that waits for the pool's
// frames and their follow-ups, a continuation the ended pool refuses reaching the dead letters, a forced close that
// drops them, either close inside a frame, and the drop. The order
// and once-only steps of the closes are proved over fake layers in `closing.rs`.

use std::path::Path;
#[allow(
    clippy::disallowed_types,
    reason = "the gate below blocks one worker on a lock the test opens"
)]
use std::sync::{Condvar, Mutex};
use std::time::Duration;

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

/// A dead-letter handler that drops the frame, which tells its closure it never ran.
fn drop_letter(frame: FrameBox, _reason: DeadLetterReason) {
    drop(frame);
}

fn started() -> HostRuntime {
    HostRuntime::start(&settings(), AsyncIoOptions::default(), drop_letter)
        .expect("the runtime starts with default settings")
}

/// A runtime with one worker, which takes one frame at a time. Only workers visit the pool, so while that worker is
/// inside a frame the pool's partitions are not visited and a graceful close stays at the pool.
fn one_worker() -> HostRuntime {
    let mut settings = settings();
    // A CPU this process may run on: the one the test thread is on now.
    let cpu = affinity::current_cpu().unwrap_or(0);
    settings.host.cpus = Auto::Value(CpuList::parse(&cpu.to_string()).expect("a CPU list"));
    settings.host.max_batch_size = Auto::Value(1);
    HostRuntime::start(&settings, AsyncIoOptions::default(), drop_letter).expect("the runtime starts on one CPU")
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
    let error =
        HostRuntime::start(&settings, AsyncIoOptions::default(), drop_letter).expect_err("zero partitions are refused");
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
    let error = HostRuntime::start(&settings, AsyncIoOptions::default(), drop_letter).expect_err("no worker can run");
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

/// Registers the runtime's completion; it sends what `probe` says at the moment it runs.
fn completion_probe(runtime: &HostRuntime, probe: impl FnOnce() -> bool + Send + 'static) -> Arc<Handoff<bool>> {
    let heard = Handoff::new();
    let sender = Arc::clone(&heard);
    assert!(
        runtime.on_complete(Box::new(move || sender.send(probe()))).is_ok(),
        "the first registration is taken"
    );
    heard
}

/// Spawns a frame that reports whether it ran, and returns its report.
fn spawn_reporting(runtime: &HostRuntime) -> Arc<Handoff<bool>> {
    let report = Handoff::new();
    let sender = Arc::clone(&report);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "an open runtime takes work"
    );
    report
}

#[test]
fn a_spawned_frame_runs_on_a_worker() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let done = spawn_reporting(&runtime);
    assert!(done.wait(HANG).expect("the frame was called"), "the frame ran");
    runtime.close();
    lattice.close().wait();
}

#[test]
fn a_graceful_close_of_an_idle_runtime_reaches_the_lattice() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    runtime.close_gracefully();
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close of an idle runtime never reached the lattice"),
        "the completion ran"
    );
    assert!(lattice_closing(&lattice), "the lattice's close began");
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_graceful_close_runs_the_frame_queued_in_the_pool_before_it_ends_the_io() {
    let runtime = one_worker();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    // The only worker is inside the blocking frame, so this frame stays queued in the pool.
    let behind = spawn_reporting(&runtime);
    let probe = Arc::clone(&behind);
    let heard = completion_probe(&runtime, move || probe.is_set());

    runtime.close_gracefully();
    assert!(
        !io_refuses(&io),
        "the I/O is not asked to end while the pool holds a frame"
    );
    assert!(!heard.is_set(), "nothing completes while the pool holds a frame");

    drop(release);
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the gate opened"),
        "the queued frame had run when the lattice's close started"
    );
    assert_eq!(behind.take(), Some(true), "the queued frame ran");
    assert!(io_refuses(&io), "the I/O ended before the lattice's close");
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_frame_running_during_a_graceful_close_spawns_a_follow_up_that_runs_before_the_close_moves_on() {
    let runtime = Arc::new(one_worker());
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let started = Handoff::new();
    let accepted = Handoff::new();
    let follow_up = Handoff::new();
    let (inside, runner, entered, told, ran) = (
        Arc::clone(&gate),
        Arc::clone(&runtime),
        Arc::clone(&started),
        Arc::clone(&accepted),
        Arc::clone(&follow_up),
    );
    let spawned = runtime.spawn_unordered(move |_| {
        entered.send(());
        assert!(
            inside.wait(),
            "the gate never opened: the test did not release the worker"
        );
        told.send(runner.spawn_unordered(move |done| ran.send(done)).is_ok());
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    started.wait(HANG).expect("the first frame never started");
    let probe = Arc::clone(&follow_up);
    let heard = completion_probe(&runtime, move || probe.is_set());

    runtime.close_gracefully();
    drop(release);
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the gate opened"),
        "the follow-up had run when the lattice's close started"
    );
    assert_eq!(
        accepted.take(),
        Some(true),
        "the follow-up was accepted during the graceful close"
    );
    assert_eq!(follow_up.take(), Some(true), "the follow-up ran");
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn close_ends_the_io_starts_the_lattice_close_and_completes_before_it_returns() {
    let runtime = started();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    let heard = completion_probe(&runtime, || true);
    assert!(!io_refuses(&io), "an open runtime's I/O takes operations");
    assert!(!lattice_closing(&lattice), "an open runtime's lattice is running");

    runtime.close();
    assert_eq!(heard.take(), Some(true), "the completion ran before close returned");
    assert!(io_refuses(&io), "the I/O refuses new operations once close returned");
    assert!(lattice_closing(&lattice), "the lattice's close began");
    lattice.close().wait();
}

#[test]
fn a_frame_queued_in_the_pool_at_close_never_runs_and_hears_false() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    // The only worker is inside the blocking frame, so this frame stays queued in the pool.
    let behind = spawn_reporting(&runtime);

    runtime.close();
    assert_eq!(
        behind.take(),
        Some(false),
        "close dropped the queued frame unrun before it returned"
    );
    drop(release);
    lattice.close().wait();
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
    end_inside_a_frame(runtime, HostRuntime::close);
    assert!(io_refuses(&io), "the close inside the frame ended the I/O");
    assert!(
        lattice_closing(&lattice),
        "the close inside the frame began the lattice's close"
    );
    lattice.close().wait();
}

#[test]
fn close_gracefully_inside_a_frame_returns_and_the_close_finishes_after_the_frame() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    end_inside_a_frame(runtime, |runtime| runtime.close_gracefully());
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close begun inside a frame never reached the lattice"),
        "the completion ran"
    );
    lattice.close().wait();
}

#[test]
fn dropping_an_open_runtime_starts_the_forced_close() {
    let runtime = started();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    drop(runtime);
    assert!(io_refuses(&io), "the drop ended the I/O");
    assert!(lattice_closing(&lattice), "the drop began the lattice's close");
    lattice.close().wait();
}

#[test]
fn dropping_an_open_runtime_inside_a_frame_returns_and_starts_the_forced_close() {
    let runtime = one_worker();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    end_inside_a_frame(runtime, drop);
    assert!(io_refuses(&io), "the drop inside the frame ended the I/O");
    assert!(
        lattice_closing(&lattice),
        "the drop inside the frame began the lattice's close"
    );
    lattice.close().wait();
}

#[test]
fn dropping_a_runtime_closing_gracefully_leaves_the_graceful_close_to_finish() {
    let runtime = one_worker();
    let (io, lattice) = (Arc::clone(runtime.io()), Arc::clone(runtime.lattice()));
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    let behind = spawn_reporting(&runtime);
    let probe = Arc::clone(&behind);
    let heard = completion_probe(&runtime, move || probe.is_set());
    runtime.close_gracefully();

    drop(runtime);
    assert!(!behind.is_set(), "the drop did not drop the queued frame");
    assert!(!io_refuses(&io), "the drop did not end the I/O");

    drop(release);
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the drop and the gate opening"),
        "the queued frame had run when the lattice's close started"
    );
    assert_eq!(behind.take(), Some(true), "the queued frame ran");
    lattice.close().wait();
}

#[test]
fn a_spawn_after_the_graceful_close_finished_comes_back_to_the_caller() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    runtime.close_gracefully();
    heard
        .wait(HANG)
        .expect("the graceful close of an idle runtime never reached the lattice");

    let report = Handoff::new();
    let sender = Arc::clone(&report);
    let refused = runtime.spawn_unordered(move |ran| sender.send(ran));
    assert!(refused.is_err(), "the ended pool and dead letters hand the frame back");
    assert!(!report.is_set(), "the frame handed back is not called");
    drop(refused);
    assert_eq!(
        report.take(),
        Some(false),
        "dropping the frame handed back tells it it never ran"
    );
    drop(runtime);
    lattice.close().wait();
}

#[cfg(unix)]
#[test]
fn a_continuation_an_io_completion_spawns_after_the_pool_ended_reaches_the_dead_letters() {
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;

    use euhedral_io::IoBuf;

    let lettered = Handoff::new();
    let letter = Arc::clone(&lettered);
    let mut settings = settings();
    // One partition, so its source ending is the pool ending.
    settings.host.task_parallelism = 1;
    let runtime = Arc::new(
        HostRuntime::start(&settings, AsyncIoOptions::default(), move |frame, reason| {
            drop(frame);
            letter.send(reason);
        })
        .expect("the runtime starts with one partition"),
    );
    let lattice = Arc::clone(runtime.lattice());
    let pool_ended = Handoff::new();
    let ended = Arc::clone(&pool_ended);
    assert!(
        runtime.closing.layers().pool.sources()[0]
            .on_complete(Box::new(move || ended.send(())))
            .is_ok(),
        "the pool's source has a free registration"
    );
    let heard = completion_probe(&runtime, || true);

    // A receive the I/O holds until the test writes: the graceful close stops at the I/O step.
    let (ours, mut theirs) = UnixStream::pair().expect("a socket pair");
    let (accepted, continuation) = (Handoff::new(), Handoff::new());
    let (spawner, told, called) = (Arc::clone(&runtime), Arc::clone(&accepted), Arc::clone(&continuation));
    let submitted = runtime.io().recv(
        ours.as_raw_fd(),
        IoBuf {
            bytes: vec![0; 1],
            filled: 0,
        },
        Box::new(move |_done| {
            told.send(spawner.spawn_unordered(move |ran| called.send(ran)).is_ok());
            OnceFrame::ordered(0, |_| {}).into()
        }),
    );
    assert!(submitted.is_ok(), "an open I/O takes a receive");

    runtime.close_gracefully();
    pool_ended.wait(HANG).expect("the idle pool never ended");
    theirs.write_all(b"x").expect("the write that completes the receive");

    assert!(
        accepted
            .wait(HANG)
            .expect("the I/O completion never ran its continuation"),
        "the dead letters took the continuation the ended pool refused"
    );
    assert_eq!(
        lettered.wait(HANG).expect("the dead-letter handler never ran"),
        DeadLetterReason::SourceCompleted,
        "the handler got the continuation as refused by a completed source"
    );
    assert_eq!(
        continuation.take(),
        Some(false),
        "the continuation was not run by the pool, and heard it never ran when the handler dropped it"
    );
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the dead letters"),
        "the completion ran"
    );
    drop(runtime);
    lattice.close().wait();
}
