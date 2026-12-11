// The host runtime's lifecycle: start refusals, spawn, refusal after drain, and close with callers' handles alive.

use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use euhedral_inference_settings::{CpuList, ModelSettings};
use euhedral_io::{IoBuf, IoDone, OpenSpec, OwnedFile};
use tempfile::tempdir;

use super::*;
use crate::{Handoff, raw_file};

/// The longest a test waits for work that must finish; a miss means the work never happened.
const HANG: Duration = Duration::from_secs(60);

fn settings() -> Settings {
    Settings::with_model(ModelSettings::default())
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
    assert_eq!(runtime.close(), Ok(()), "nothing was left unfinished");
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
    assert_eq!(
        runtime.close(),
        Ok(()),
        "a drained runtime with nothing admitted closes clean"
    );
}

/// A runtime with one worker, which takes one frame at a time.
fn one_worker() -> HostRuntime {
    let mut settings = settings();
    settings.host.cpus = Auto::Value(CpuList::parse("0").expect("a CPU list"));
    settings.host.max_batch_size = Auto::Value(1);
    HostRuntime::start(&settings, AsyncIoOptions::default()).expect("the runtime starts on one CPU")
}

/// Releases a gate when dropped, so a failed assertion cannot leave a worker blocked.
struct Release(Arc<Handoff<()>>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.send(());
    }
}

/// Starts a frame that blocks the only worker until `gate` is sent, and returns once it runs.
fn block_worker(runtime: &HostRuntime, gate: &Arc<Handoff<()>>) {
    let started = Handoff::new();
    let (sender, gate) = (Arc::clone(&started), Arc::clone(gate));
    let spawned = runtime.spawn_unordered(move |ran| {
        sender.send(ran);
        // Only this test's worker waits here, on a gate the test sends; no other frame needs this thread.
        gate.wait(HANG).expect("the test released the worker");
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
    let gate = Handoff::new();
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
    assert_eq!(runtime.close(), Ok(()), "everything admitted had finished");
}

#[test]
fn close_forces_a_frame_still_queued_and_reports_it() {
    let runtime = one_worker();
    let gate = Handoff::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    let behind = Handoff::new();
    let sender = Arc::clone(&behind);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "a frame queues behind the busy worker"
    );

    // The lattice's close waits for the busy worker, so close runs on a thread of its own and the gate opens once
    // close has ended the queued frame.
    let closer = thread::spawn(move || runtime.close());
    assert!(
        !behind.wait(HANG).expect("close ended the queued frame"),
        "the queued frame was ended without running"
    );
    drop(release);
    let closed = closer.join().expect("close returned");
    assert_eq!(
        closed,
        Err(ShutdownError {
            host_frames: 1,
            io_operations: 0
        }),
        "close names the frame it forced"
    );
}

#[test]
fn close_drains_the_io_with_callers_holding_handles() {
    let runtime = started();
    let held = Arc::clone(runtime.io());
    let directory = tempdir().expect("a temporary directory");
    let path = directory.path().join("data");
    fs::write(&path, b"0123456789abcdef").expect("write the file");

    let opened = Handoff::new();
    let sender = Arc::clone(&opened);
    let started = held.open_path(
        &path,
        OpenSpec::default(),
        Box::new(move |file| {
            sender.send(file.expect("the file opened"));
            OnceFrame::ordered(0, |_| {}).into()
        }),
    );
    assert!(started.is_ok(), "an open runtime takes an open");
    let file: OwnedFile = opened.wait(HANG).expect("the open was called");

    // The continuation's frame is handed out once the read is no longer in flight, so its body marks the end.
    let finished = Handoff::new();
    let sender = Arc::clone(&finished);
    let read = held.read(
        raw_file(&file),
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
            OnceFrame::ordered(0, move |_| sender.send(())).into()
        }),
    );
    assert!(read.is_ok(), "an open runtime takes a read");
    finished.wait(HANG).expect("the read's frame ran");

    assert_eq!(runtime.close(), Ok(()), "the read had finished");
    let after = held.read(
        raw_file(&file),
        0,
        IoBuf {
            bytes: vec![0; 16],
            filled: 0,
        },
        Box::new(|_| OnceFrame::ordered(0, |_| {}).into()),
    );
    assert!(after.is_err(), "a handle kept past close refuses new operations");
}
