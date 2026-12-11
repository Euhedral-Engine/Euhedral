// The host runtime's lifecycle: start refusals, spawn, refusal after drain, and close with callers' handles alive.

use std::fs;
use std::net::UdpSocket;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
#[allow(
    clippy::disallowed_types,
    reason = "the gate below blocks one worker on a lock the test opens"
)]
use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use euhedral_hardware_utils::affinity;
use euhedral_inference_settings::{CpuList, ModelSettings};
use euhedral_io::{IoBuf, IoDone, OpenSpec, OwnedFile, OwnedSock, RawSock, UdpSocketOptions};
use tempfile::{TempDir, tempdir};

use super::*;
use crate::{Handoff, raw_file};

/// The longest a test waits for work that must finish; a miss means the work never happened.
const HANG: Duration = Duration::from_secs(60);

fn settings() -> Settings {
    Settings::with_model(ModelSettings::default())
}

/// Asserts that a close forced nothing.
fn clean(result: Result<(), ShutdownError>, why: &str) {
    assert!(result.is_ok(), "{why}: {result:?}");
}

/// Asserts that a close forced exactly `host_frames` frames and `io_operations` operations.
fn forced(result: Result<(), ShutdownError>, host_frames: usize, io_operations: usize) {
    match result {
        Err(ShutdownError::Forced {
            host_frames: frames,
            io_operations: operations,
        }) => assert_eq!((frames, operations), (host_frames, io_operations), "what close forced"),
        other => panic!("close did not report a forced close: {other:?}"),
    }
}

fn started() -> HostRuntime {
    HostRuntime::start(&settings(), AsyncIoOptions::default()).expect("the runtime starts with default settings")
}

/// The answers the closures of one test were called with.
#[derive(Default)]
struct Answers {
    ran: AtomicUsize,
    did_not_run: AtomicUsize,
}

impl Answers {
    fn work(self: &Arc<Self>) -> impl FnOnce(bool) + Send + 'static {
        let answers = Arc::clone(self);
        move |ran| {
            let counter = if ran { &answers.ran } else { &answers.did_not_run };
            counter.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn seen(&self) -> (usize, usize) {
        (self.ran.load(Ordering::SeqCst), self.did_not_run.load(Ordering::SeqCst))
    }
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

#[test]
fn a_spawned_frame_runs_on_a_worker_and_the_runtime_closes_clean() {
    let runtime = started();
    let done = Handoff::new();
    let sender = Arc::clone(&done);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "an open runtime takes work"
    );
    assert!(done.wait(HANG).expect("the frame was called"), "the frame ran");
    clean(runtime.close(HANG), "nothing was left unfinished");
}

#[test]
fn a_frame_offered_after_drain_comes_back_uncalled() {
    let runtime = started();
    runtime.drain();
    runtime.drain();
    let answers = Arc::new(Answers::default());
    let Err(frame) = runtime.spawn_unordered(answers.work()) else {
        panic!("a drained runtime took work");
    };
    assert_eq!(answers.seen(), (0, 0), "the refused frame was returned, not dropped");
    drop(frame);
    assert_eq!(
        answers.seen(),
        (0, 1),
        "dropped by its owner it reports that it did not run"
    );
    clean(
        runtime.close(HANG),
        "a drained runtime with nothing admitted closes clean",
    );
}

/// A runtime with one worker, which takes one frame at a time.
fn one_worker() -> HostRuntime {
    let mut settings = settings();
    // A CPU this process may run on: the one the test thread is on now.
    let cpu = affinity::current_cpu().unwrap_or(0);
    settings.host.cpus = Auto::Value(CpuList::parse(&cpu.to_string()).expect("a CPU list"));
    settings.host.max_batch_size = Auto::Value(1);
    HostRuntime::start(&settings, AsyncIoOptions::default()).expect("the runtime starts on one CPU")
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
fn drain_stops_intake_and_lets_the_admitted_frame_finish() {
    let runtime = one_worker();
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    let behind = Handoff::new();
    let sender = Arc::clone(&behind);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "a frame queues behind the busy worker"
    );

    runtime.drain();
    let answers = Arc::new(Answers::default());
    let refused = runtime.spawn_unordered(answers.work());
    assert!(refused.is_err(), "a draining runtime refuses new frames");
    assert_eq!(answers.seen(), (0, 0), "the refused frame was returned, not dropped");

    drop(release);
    assert!(
        behind.wait(HANG).expect("the queued frame was called"),
        "the admitted frame still ran"
    );
    drop(refused);
    clean(runtime.close(HANG), "everything admitted had finished");
}

/// A runtime whose one worker is blocked, and a frame queued behind it; `behind` gets the frame's answer.
fn blocked_with_queued_frame() -> (HostRuntime, Release, Arc<Handoff<bool>>) {
    let runtime = one_worker();
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    let behind = Handoff::new();
    let sender = Arc::clone(&behind);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "a frame queues behind the busy worker"
    );
    (runtime, release, behind)
}

/// Waits until the closing thread has stopped the pool's intake. Admitting a unit and giving it back leaves the pool as
/// it was (the queued frame keeps the pool from completing).
fn wait_for_pool_refusal(pool: &TrackedWorkPool<(), OnceFrame>) {
    let deadline = Instant::now() + HANG;
    while pool.admit() {
        pool.retire();
        assert!(Instant::now() < deadline, "close never stopped the pool's intake");
        thread::yield_now();
    }
}

#[test]
fn close_waits_for_a_queued_frame_and_it_runs() {
    let (runtime, release, behind) = blocked_with_queued_frame();
    let pool = Arc::clone(&runtime.parts.pool);
    // The frame is queued before the closing thread starts, and the worker is released only once that thread has
    // stopped the pool's intake: `close` must then wait for the frame, which runs because it was kept.
    // The lattice's close waits for the busy worker, so close runs on a thread of its own.
    let closer = thread::spawn(move || runtime.close(HANG));
    wait_for_pool_refusal(&pool);
    drop(release);
    assert!(
        behind.wait(HANG).expect("the queued frame was called"),
        "the queued frame ran"
    );
    clean(closer.join().expect("close returned"), "nothing was forced");
}

#[test]
fn close_with_no_bound_forces_a_queued_frame_and_counts_it() {
    let (runtime, release, behind) = blocked_with_queued_frame();
    let closer = thread::spawn(move || runtime.close(Duration::ZERO));
    assert!(
        !behind.wait(HANG).expect("close ended the queued frame"),
        "the queued frame was ended without running"
    );
    drop(release);
    forced(closer.join().expect("close returned"), 1, 0);
}

#[test]
fn dropping_the_runtime_forces_a_queued_frame_and_closes_the_io() {
    let (runtime, release, behind) = blocked_with_queued_frame();
    let held = Arc::clone(runtime.io());
    let dropper = thread::spawn(move || drop(runtime));
    assert!(
        !behind.wait(HANG).expect("dropping ended the queued frame"),
        "the queued frame was ended without running"
    );
    drop(release);
    dropper.join().expect("the drop returned");
    let refused = held.open_path(
        Path::new("unused"),
        OpenSpec::default(),
        Box::new(|_| OnceFrame::ordered(0, |_| {}).into()),
    );
    assert!(refused.is_err(), "the I/O of a dropped runtime refuses new operations");
}

/// Opens `path` through `io` and returns the file.
fn open_file(io: &AsyncIo, path: &Path) -> OwnedFile {
    let opened = Handoff::new();
    let sender = Arc::clone(&opened);
    let started = io.open_path(
        path,
        OpenSpec::default(),
        Box::new(move |file| {
            sender.send(file.expect("the file opened"));
            OnceFrame::ordered(0, |_| {}).into()
        }),
    );
    assert!(started.is_ok(), "an open runtime takes an open");
    opened.wait(HANG).expect("the open was called")
}

/// A file of 16 bytes in a new directory.
fn data_file() -> (TempDir, PathBuf) {
    let directory = tempdir().expect("a temporary directory");
    let path = directory.path().join("data");
    fs::write(&path, b"0123456789abcdef").expect("write the file");
    (directory, path)
}

/// A read of the whole file whose continuation's frame sends on `finished`.
fn read_then_signal(io: &AsyncIo, file: &OwnedFile, finished: Arc<Handoff<()>>) -> bool {
    io.read(
        raw_file(file),
        0,
        IoBuf {
            bytes: vec![0; 16],
            filled: 0,
        },
        Box::new(move |done: IoDone| {
            assert_eq!(
                done.result.expect("the read finished"),
                16,
                "the read moved the whole file"
            );
            OnceFrame::ordered(0, move |_| finished.send(())).into()
        }),
    )
    .is_ok()
}

#[test]
fn close_drains_the_io_with_callers_holding_handles() {
    let runtime = started();
    let held = Arc::clone(runtime.io());
    let (_directory, path) = data_file();
    let file = open_file(&held, &path);

    // The continuation's frame is handed out once the read is no longer in flight, so its body marks the end.
    let finished = Handoff::new();
    assert!(
        read_then_signal(&held, &file, Arc::clone(&finished)),
        "an open runtime takes a read"
    );
    finished.wait(HANG).expect("the read's frame ran");

    clean(runtime.close(HANG), "the read had finished");
    assert!(
        !read_then_signal(&held, &file, Handoff::new()),
        "a handle kept past close refuses new operations"
    );
}

/// A socket that receives, and one that sends to it. The pair lives outside the I/O under test, so a datagram can be
/// sent after that I/O stopped taking operations.
#[allow(
    clippy::disallowed_types,
    reason = "the test feeds a receive from outside the I/O it closes"
)]
fn udp_pair() -> (UdpSocket, UdpSocket) {
    let receiver = UdpSocket::bind("127.0.0.1:0").expect("a receiving socket");
    let sender = UdpSocket::bind("127.0.0.1:0").expect("a sending socket");
    sender
        .connect(receiver.local_addr().expect("the receiver's address"))
        .expect("connect the sender");
    (receiver, sender)
}

/// Waits until the I/O stopped taking operations.
fn wait_for_io_refusal(io: &AsyncIo) {
    let deadline = Instant::now() + HANG;
    while io
        .open_path(
            Path::new("unused"),
            OpenSpec::default(),
            Box::new(|_| OnceFrame::ordered(0, |_| {}).into()),
        )
        .is_ok()
    {
        assert!(Instant::now() < deadline, "close never stopped the I/O's intake");
        thread::yield_now();
    }
}

#[test]
fn a_queued_frame_that_submits_io_inside_the_bound_has_its_io_run_and_close_is_clean() {
    let runtime = one_worker();
    let io = Arc::clone(runtime.io());
    let observer = Arc::clone(runtime.io());
    let (receiver, sender) = udp_pair();
    let pool = Arc::clone(&runtime.parts.pool);
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);

    let submitted = Handoff::new();
    let finished = Handoff::new();
    let (answer, signal) = (Arc::clone(&submitted), Arc::clone(&finished));
    let socket = raw_socket_of(&receiver);
    let spawned = runtime.spawn_unordered(move |ran| {
        let accepted = ran
            && io
                .recv(
                    socket,
                    IoBuf {
                        bytes: vec![0; 16],
                        filled: 0,
                    },
                    Box::new(move |done: IoDone| {
                        assert_eq!(
                            done.result.expect("the receive finished"),
                            4,
                            "the datagram arrived whole"
                        );
                        OnceFrame::ordered(0, move |_| signal.send(())).into()
                    }),
                )
                .is_ok();
        answer.send(accepted);
    });
    assert!(spawned.is_ok(), "the frame queues behind the busy worker");

    // The frame is queued before `close` starts. The worker is released once `close` has stopped the pool's intake;
    // the datagram that ends the receive is sent once `close` has stopped the I/O's intake, which it does only after
    // the frame finished: so `close` must wait for the receive, which was still in flight when it stopped the intake.
    let closer = thread::spawn(move || runtime.close(HANG));
    wait_for_pool_refusal(&pool);
    drop(release);
    assert!(
        submitted.wait(HANG).expect("the frame was called"),
        "the frame ran and its I/O was accepted inside the bound"
    );
    wait_for_io_refusal(&observer);
    assert_eq!(
        sender.send(b"data").expect("send the datagram"),
        4,
        "the datagram was sent"
    );
    finished.wait(HANG).expect("the I/O's continuation ran");
    clean(closer.join().expect("close returned"), "all the work was kept");
}

#[cfg(unix)]
fn raw_socket_of(socket: &UdpSocket) -> RawSock {
    use std::os::fd::AsRawFd;

    socket.as_raw_fd()
}

#[cfg(windows)]
fn raw_socket_of(socket: &UdpSocket) -> RawSock {
    use std::os::windows::io::AsRawSocket;

    socket.as_raw_socket()
}

#[cfg(unix)]
fn raw_sock(socket: &OwnedSock) -> RawSock {
    use std::os::fd::AsRawFd;

    socket.as_raw_fd()
}

#[cfg(windows)]
fn raw_sock(socket: &OwnedSock) -> RawSock {
    use std::os::windows::io::AsRawSocket;

    socket.as_raw_socket()
}

#[test]
fn close_forces_an_io_operation_still_in_flight_and_counts_it() {
    let runtime = started();
    let held = Arc::clone(runtime.io());
    // Nothing is ever sent to the socket, so the receive stays in flight.
    let (socket, _) = held
        .udp_socket_bind("127.0.0.1:0".parse().expect("an address"), UdpSocketOptions::default())
        .expect("a bound socket");
    let told = Handoff::new();
    let sender = Arc::clone(&told);
    let receive = held.recv(
        raw_sock(&socket),
        IoBuf {
            bytes: vec![0; 16],
            filled: 0,
        },
        Box::new(move |_| {
            sender.send(());
            OnceFrame::ordered(0, |_| {}).into()
        }),
    );
    assert!(receive.is_ok(), "an open runtime takes a receive");
    assert_eq!(held.pending(), 1, "the receive is in flight");

    forced(runtime.close(Duration::ZERO), 0, 1);
    assert!(
        !told.is_set(),
        "a forced operation's continuation is never called, so nothing may wait for it"
    );
}

#[test]
fn close_from_inside_a_frame_is_refused_and_hands_the_runtime_back() {
    let runtime = started();
    let to_frame = Handoff::new();
    let from_frame = Handoff::new();
    let (receiver, sender) = (Arc::clone(&to_frame), Arc::clone(&from_frame));
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let frame_gate = Arc::clone(&gate);
    let spawned = runtime.spawn_unordered(move |ran| {
        assert!(ran, "the frame was forced");
        // A worker cannot wait on a hand-off, so the frame waits on the gate until the runtime is in the hand-off.
        assert!(
            frame_gate.wait(),
            "the gate never opened: the test did not hand the runtime over"
        );
        let runtime: HostRuntime = receiver.take().expect("the test handed the runtime over");
        sender.send(runtime.close(HANG));
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    to_frame.send(runtime);
    drop(release);

    let result = from_frame.wait(HANG).expect("the frame closed the runtime");
    let Err(ShutdownError::OnWorker(runtime)) = result else {
        panic!("close on a worker was not refused: {result:?}");
    };
    clean(
        runtime.close(HANG),
        "the runtime handed back closes from a thread outside the lattice",
    );
}

#[test]
fn dropping_a_closed_runtime_leaves_the_pool_alone() {
    let mut runtime = started();
    let pool = Arc::clone(&runtime.parts.pool);
    // `close` marks the runtime closed before it drops; a runtime already marked drops without stopping anything.
    runtime.closed = true;
    drop(runtime);
    assert!(
        pool.admit(),
        "the drop of a closed runtime did not stop the pool's intake"
    );
    pool.retire();
}

#[test]
fn dropping_on_a_worker_forces_the_pool_and_the_io_without_closing_the_lattice() {
    let runtime = started();
    let held = Arc::clone(runtime.io());
    let lattice = Arc::clone(runtime.lattice());
    let to_frame = Handoff::new();
    let dropped = Handoff::new();
    let (receiver, sender) = (Arc::clone(&to_frame), Arc::clone(&dropped));
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let frame_gate = Arc::clone(&gate);
    let spawned = runtime.spawn_unordered(move |_| {
        assert!(
            frame_gate.wait(),
            "the gate never opened: the test did not hand the runtime over"
        );
        drop(receiver.take().expect("the test handed the runtime over"));
        sender.send(());
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    to_frame.send(runtime);
    drop(release);
    dropped.wait(HANG).expect("the drop on the worker returned");

    let refused = held.open_path(
        Path::new("unused"),
        OpenSpec::default(),
        Box::new(|_| OnceFrame::ordered(0, |_| {}).into()),
    );
    assert!(refused.is_err(), "the drop on the worker forced the I/O");
    // The worker did not close the lattice: it is closed here, from outside.
    lattice.close();
}
