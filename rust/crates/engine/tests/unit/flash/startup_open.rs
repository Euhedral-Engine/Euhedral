use super::*;

use euhedral_inference_edrl::tiny_flash::tiny_config;

#[cfg(unix)]
#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "the test creates and replaces both file handles before driving startup"
)]
fn flash_continues_to_the_index_only_for_the_held_artifact() {
    use std::fs::{self, File};

    use euhedral_inference_edrl::tiny_flash::TinyFlash;
    use euhedral_inference_runtime::{Handoff, HostRuntime};
    use euhedral_io::AsyncIoOptions;
    use test_host::host_settings;

    use crate::tasks::Tasks;

    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("model.edrl");
    let other = directory.path().join("replacement.edrl");
    let artifact = TinyFlash::new(tiny_config()).image();
    fs::write(&path, &artifact.bytes).unwrap();
    fs::write(&other, &artifact.bytes).unwrap();
    let held_file = File::open(&path).unwrap();
    let guards = Arc::new([ArtifactGuard::hold(&path).unwrap()]);
    fs::rename(other, &path).unwrap();
    let replacement = File::open(&path).unwrap();

    let host = HostRuntime::start(&host_settings(), AsyncIoOptions::default(), |frame, _| drop(frame)).unwrap();
    let tasks = Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false).unwrap();
    for (held, opened) in [(true, held_file), (false, replacement)] {
        let outcome = Handoff::new();
        let report = Arc::clone(&outcome);
        assert!(tasks.offer(continue_open(
            Arc::clone(&guards),
            path.clone(),
            Ok(OwnedFile::from(opened)),
            |guards| &guards[..],
            move |_, _, result| report.send(result),
        )));
        let result = outcome
            .wait(Duration::from_secs(60))
            .expect("the Flash open continuation never finished");
        if held {
            let (_, length, regions) = result.unwrap();
            assert_eq!(length, artifact.file_len());
            assert_eq!(
                regions.iter().map(|(_, name)| *name).collect::<Vec<_>>(),
                ["header", "footer"]
            );
        } else {
            let error = result.unwrap_err().to_string();
            assert!(error.contains("not the file the engine holds"), "{error}");
        }
    }
    host.close();
}

#[test]
fn compact_and_fixed_uploads_reuse_one_ring_even_when_the_full_host_budget_is_larger() {
    let compact = Ring::sized(8, 64 << 20, 8 << 20, 8);
    let ordinary = fixed_upload_ring(None, 8, 64 << 20, 64 << 20, 8);
    assert!(ordinary.piece_bytes > compact.piece_bytes);
    let fixed = fixed_upload_ring(Some(compact), 8, 64 << 20, 64 << 20, 8);
    assert_eq!(fixed, compact);
    assert_eq!(fixed.pinned_bytes(), 8 << 20);
}
