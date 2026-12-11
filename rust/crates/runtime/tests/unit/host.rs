// The host runtime's lifecycle: start refusals, spawn, refusal after drain, and close with callers' handles alive.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use euhedral_inference_settings::{CpuList, ModelSettings};
use euhedral_io::{IoBuf, IoDone, OwnedFile};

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
fn a_frame_offered_after_drain_comes_back_uncalled_and_closes_nothing_twice() {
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

#[test]
fn close_ends_every_admitted_frame_exactly_once_and_reports_what_it_forced() {
    const FRAMES: usize = 64;
    let runtime = started();
    let answers = Arc::new(Answers::default());
    for _ in 0..FRAMES {
        assert!(
            runtime.spawn_unordered(answers.work()).is_ok(),
            "an open runtime takes work"
        );
    }
    let closed = runtime.close();
    let (ran, did_not_run) = answers.seen();
    assert_eq!(
        ran + did_not_run,
        FRAMES,
        "every frame was called once: ran {ran}, did not run {did_not_run}"
    );
    if let Err(error) = closed {
        assert!(error.host_frames > 0, "an unclean close names what it forced: {error}");
        assert!(
            error.host_frames <= did_not_run + ran,
            "it cannot force more than it admitted: {error}"
        );
    }
}

#[test]
fn close_drains_the_io_before_the_lattice_with_callers_holding_handles() {
    let runtime = started();
    let held = Arc::clone(runtime.io());
    let mut file = tempfile::tempfile().expect("a temporary file");
    file.write_all(b"0123456789abcdef").expect("write the file");
    let file = OwnedFile::from(file);
    let read = Handoff::new();
    let sender = Arc::clone(&read);
    let buf = IoBuf {
        bytes: vec![0; 16],
        filled: 0,
    };
    let started = held.read(
        raw_file(&file),
        0,
        buf,
        Box::new(move |done: IoDone| {
            let bytes = done.result.expect("the read finished");
            sender.send(bytes);
            OnceFrame::ordered(0, |_| {}).into()
        }),
    );
    assert!(started.is_ok(), "an open runtime takes a read");
    assert_eq!(
        read.wait(HANG).expect("the read was called"),
        16,
        "the read moved the whole file"
    );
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
    assert_eq!(held.pending(), 0, "nothing of the handle is left in flight");
}
