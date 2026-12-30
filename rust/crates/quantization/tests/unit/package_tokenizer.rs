use euhedral_core::frames::FrameBox;
use euhedral_core::generics::{AbstractExecutor, LatticeSource};
use euhedral_core::impls::DefaultExecutor;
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
        temporary: None,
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
        temporary: Some(WriteClaim::take(part).unwrap()),
        cut: false,
        claim: Some(WriteClaim::take(&part.with_extension("")).unwrap()),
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

/// Collects the next completion without executing it, as a worker would before dispatch.
fn pull_completion(io: &AsyncIo) -> FrameBox {
    let started = Instant::now();
    loop {
        io.reap();
        let mut frame = None;
        io.pull(&mut |ready| frame = Some(ready), &mut |_| false, 1);
        if let Some(frame) = frame {
            return frame;
        }
        assert!(
            started.elapsed() < Duration::from_secs(30),
            "the I/O operation never supplied its completion frame"
        );
    }
}

#[test]
fn reading_a_file_hands_off_from_open_to_length_to_content() {
    let io = AsyncIo::open().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("present");
    fs::write(&path, b"content").unwrap();
    let (sender, receiver) = mpsc::channel();
    read_all(&io, &path, Box::new(move |result| sender.send(result).unwrap()));

    let executor = DefaultExecutor::new();
    executor.run(pull_completion(&io));
    assert!(matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
    executor.run(pull_completion(&io));
    assert!(matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
    executor.run(pull_completion(&io));
    assert_eq!(receiver.try_recv().unwrap().unwrap(), b"content");
    assert!(matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Disconnected)));
}

#[test]
fn a_length_step_the_io_refuses_calls_its_continuation_once_with_the_error() {
    let io = AsyncIo::open().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("present");
    fs::write(&path, b"content").unwrap();
    let file = OwnedFile::from(fs::File::open(&path).unwrap());
    let (sender, receiver) = mpsc::channel();
    read_all(&io, &path, Box::new(move |result| sender.send(result).unwrap()));

    let opened = pull_completion(&io);
    assert!(matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Empty)));
    io.complete_gracefully();
    let expected = io
        .file_len(
            raw_file(&file),
            Box::new(|_| panic!("a refused length query must never complete")),
        )
        .expect_err("the closed I/O source still accepted a length query")
        .into_error();

    DefaultExecutor::new().run(opened);
    let actual = receiver
        .try_recv()
        .expect("the refused length step never reported")
        .unwrap_err();
    assert_eq!(actual.kind(), expected.kind());
    assert_eq!(actual.to_string(), expected.to_string());
    assert!(matches!(receiver.try_recv(), Err(mpsc::TryRecvError::Disconnected)));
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
        temporary: None,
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

#[cfg(unix)]
#[test]
fn packaging_holds_the_destination_until_temporary_cleanup_finishes() {
    use euhedral_inference_edrl::{ArtifactGuard, GuardError};

    let host = started();
    let io = AsyncIo::open().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let out = directory.path().join("out.edrl");
    let part = directory.path().join("out.edrl.part");
    fs::write(&out, b"original").unwrap();
    fs::write(&part, b"partial").unwrap();
    let (mut job, receiver) = armed_job(&host, Arc::clone(&io), &part);
    job.end.io = Arc::clone(&io);
    job.end.remove_then_fail(PackageError::Lost);
    assert!(matches!(ArtifactGuard::hold(&out), Err(GuardError::Held { .. })));
    DefaultExecutor::new().run(pull_completion(&io));
    assert!(matches!(receiver.try_recv(), Ok(Err(PackageError::Lost))));
    ArtifactGuard::hold(&out).expect("the destination is available once cleanup reports");
    assert_eq!(fs::read(out).unwrap(), b"original");
    assert!(!part.exists());
    io.complete();
    host.close_gracefully(Instant::now() + Duration::from_secs(60));
}

#[test]
fn failed_packaging_leaves_a_displaced_temporary_name_intact() {
    let host = started();
    let directory = tempfile::tempdir().unwrap();
    let part = directory.path().join("out.edrl.part");
    let displaced = directory.path().join("displaced");
    fs::write(&part, b"writer").unwrap();
    let (mut job, receiver) = armed_job(&host, Arc::clone(host.io()), &part);
    fs::rename(&part, &displaced).unwrap();
    fs::write(&part, b"other").unwrap();
    job.end.remove_then_fail(PackageError::Lost);
    assert!(matches!(receiver.try_recv(), Ok(Err(PackageError::Guard(_)))));
    host.close_gracefully(Instant::now() + Duration::from_secs(60));
    assert_eq!(fs::read(&part).unwrap(), b"other");
    assert_eq!(fs::read(displaced).unwrap(), b"writer");
}
