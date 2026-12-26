use euhedral_core::generics::LatticeSource;
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use test_host::host_settings;

use euhedral_io::AsyncIoOptions;

use super::*;

fn started() -> Arc<HostRuntime> {
    let settings = host_settings();
    let host = HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _| drop(frame));
    Arc::new(host.unwrap())
}

// Mutant caught: a run dropped inside a discard that offers the removal of its output to the host runtime's I/O
// engine (a push where a worker must not push), or that calls `done` more than once or without saying the file was left.
#[test]
fn a_dropped_run_offers_no_removal_and_says_its_output_was_left() {
    let host = started();
    let directory = tempfile::tempdir().unwrap();
    let part = directory.path().join("out.edrl.part");
    fs::write(&part, b"partial").unwrap();

    let (sender, receiver) = mpsc::channel();
    let mut end = RunEnd {
        io: Arc::clone(host.io()),
        part: None,
        cut: false,
        claim: None,
        completion: Some(Completion {
            done: Some(Box::new(move |result| sender.send(result).unwrap())),
        }),
    };
    end.arm(part.clone());
    drop(end);

    // `done` was called inside the drop: the answer is already there, and nothing was offered to the host runtime that
    // could still remove the file.
    let result = receiver.try_recv().expect("the drop reports at once");
    assert!(
        matches!(&result, Err(PackageError::PartLeft { part: left, cause, .. })
            if *left == part && matches!(**cause, PackageError::Lost)),
        "{result:?}"
    );
    assert!(receiver.try_recv().is_err(), "the run reports once");
    host.close_gracefully(Instant::now() + Duration::from_secs(60));
    assert!(part.exists(), "the drop removed the output");
}

/// A job holding the armed `.part` file `part`, and the channel its `done` reports into.
fn armed_job(
    host: &Arc<HostRuntime>,
    io: Arc<AsyncIo>,
    part: &Path,
) -> (Job, mpsc::Receiver<Result<Packaged, PackageError>>) {
    let (sender, receiver) = mpsc::channel();
    let mut end = RunEnd {
        io: Arc::clone(host.io()),
        part: None,
        cut: false,
        claim: None,
        completion: Some(Completion {
            done: Some(Box::new(move |result| sender.send(result).unwrap())),
        }),
    };
    end.arm(part.to_owned());
    let job = Job {
        io,
        host: Arc::clone(host),
        request: PackageRequest::in_place(PathBuf::from("artifact"), PathBuf::from("checkpoint")),
        end,
    };
    (job, receiver)
}

// Mutant caught: a host frame or an accepted I/O step that is discarded unrun and offers the removal of the output
// (a push inside the discard), or that ends the run twice or not at all.
#[test]
fn a_host_frame_or_an_io_step_discarded_unrun_ends_the_run_once_and_offers_nothing() {
    let host = started();
    let io = AsyncIo::open().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let part = directory.path().join("out.edrl.part");
    fs::write(&part, b"partial").unwrap();

    let (job, receiver) = armed_job(&host, Arc::clone(&io), &part);
    // A closed runtime refuses the step: its work is dropped unrun.
    host.close();
    drop(host.spawn_then(move |ran| ran.then_some(job), Job::read_checkpoint));
    let (job, other) = armed_job(&host, Arc::clone(&io), &part);
    submit(
        job,
        |_, _| panic!("an accepted step is not refused"),
        |parked| {
            drop(parked);
            Ok::<(), io::Error>(())
        },
    );

    for reports in [receiver, other] {
        let result = reports.try_recv().expect("the discard reports at once");
        assert!(matches!(&result, Err(PackageError::PartLeft { .. })), "{result:?}");
        assert!(reports.try_recv().is_err(), "the run reports once");
    }
    host.close_gracefully(Instant::now() + Duration::from_secs(60));
    io.complete();
    assert!(part.exists(), "a discard removed the output");
}

// Mutant caught: a refused length step that drops its continuation instead of calling it with the refusal. The I/O
// closes after the open was accepted and before it is reaped, so the length is the operation that is refused.
#[test]
fn a_length_step_the_io_refuses_calls_its_continuation_once_with_the_error() {
    let io = AsyncIo::open().unwrap();
    // A file that exists in a sandboxed run too, so the open is accepted and the length is what is refused.
    let present = tempfile::NamedTempFile::new().unwrap();
    let (sender, receiver) = mpsc::channel();
    read_all(
        &io,
        present.path(),
        Box::new(move |result| sender.send(result).unwrap()),
    );
    // Graceful: the accepted open still completes, and the length step after it is the one refused.
    io.complete_gracefully();
    let begun = Instant::now();
    let result = loop {
        match receiver.try_recv() {
            Ok(result) => break result,
            Err(mpsc::TryRecvError::Disconnected) => {
                panic!("the length step's continuation was dropped without being called")
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
        assert!(
            begun.elapsed() < Duration::from_secs(30),
            "the refused length step never called its continuation"
        );
        io.reap();
        io.pull(&mut |frame| drop(frame), &mut |_| false, u64::MAX);
    };
    assert!(result.is_err(), "the length step was accepted");
    assert!(receiver.try_recv().is_err(), "the continuation ran twice");
}

// Mutant caught: a refused rename that leaves the output, or reports `Lost` instead of the refusal.
#[test]
fn a_rename_the_io_refuses_removes_the_output_and_ends_the_run_once_with_the_error() {
    let host = started();
    let io = AsyncIo::open().unwrap();
    io.complete();
    let directory = tempfile::tempdir().unwrap();
    let part = directory.path().join("out.edrl.part");
    fs::write(&part, b"partial").unwrap();
    let (job, receiver) = armed_job(&host, Arc::clone(&io), &part);
    job.finish(
        Written::Part {
            part: part.clone(),
            out: directory.path().join("out.edrl"),
        },
        0,
        0,
    );
    let result = receiver
        .recv_timeout(Duration::from_secs(30))
        .expect("the refused rename never ended the run");
    assert!(matches!(&result, Err(PackageError::Io { .. })), "{result:?}");
    assert!(receiver.try_recv().is_err(), "the run reported twice");
    assert!(!part.exists(), "the output was left");
    host.close_gracefully(Instant::now() + Duration::from_secs(60));
}

// Mutant caught: a refused step that drops its continuation (the step is never told, and reports `Lost`) instead
// of calling it with the refusal; a step that is refused and also called a second time.
#[test]
fn a_step_the_io_refuses_calls_its_continuation_once_with_the_error() {
    let io = AsyncIo::open().unwrap();
    io.complete();
    // An anonymous temporary file: a path under the crate is not there in a sandboxed test run.
    let file = Arc::new(OwnedFile::from(tempfile::tempfile().unwrap()));
    let calls = Arc::new(AtomicUsize::new(0));
    fn counted<T: 'static>(calls: &Arc<AtomicUsize>) -> Then<T> {
        let calls = Arc::clone(calls);
        Box::new(move |result| {
            assert!(result.is_err(), "a refused step has an error");
            calls.fetch_add(1, Ordering::SeqCst);
        })
    }
    open(&io, Path::new("absent"), OpenSpec::default(), counted(&calls));
    read_exact(&io, Arc::clone(&file), 0, 4, Vec::new(), counted(&calls));
    write_all(&io, Arc::clone(&file), 0, vec![1], counted(&calls));
    read_all(&io, Path::new("absent"), counted(&calls));
    assert_eq!(calls.load(Ordering::SeqCst), 4);
}

/// A run dropped after the artifact was cut says the artifact has no section, not just that it was lost.
#[test]
fn a_run_dropped_after_the_cut_reports_the_cut() {
    let host = started();
    let (sender, receiver) = mpsc::channel();
    let end = RunEnd {
        io: AsyncIo::open().unwrap(),
        part: None,
        cut: true,
        claim: None,
        completion: Some(Completion {
            done: Some(Box::new(move |result| sender.send(result).unwrap())),
        }),
    };
    drop(end);
    let result = receiver.recv_timeout(Duration::from_secs(30)).expect("the run reports");
    assert!(
        matches!(&result, Err(PackageError::Cut(cause)) if matches!(**cause, PackageError::Lost)),
        "{result:?}"
    );
    host.close_gracefully(Instant::now() + Duration::from_secs(60));
}
