use std::fs;
use std::sync::atomic::AtomicUsize;
use std::thread;
use std::time::Duration;

use euhedral_inference_settings::ModelSettings;

use super::*;
use euhedral_inference_model::residency::offload::{StagingGeometry, WindowGeometry};

/// A held file, and the same name after another file was renamed over it.
#[cfg(unix)]
fn held_then_replaced() -> (tempfile::TempDir, PathBuf, Vec<ArtifactGuard>) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("model.edrl");
    fs::write(&path, b"held").unwrap();
    let guards = vec![ArtifactGuard::hold(&path).unwrap()];
    let replacement = directory.path().join("replacement.edrl");
    fs::write(&replacement, b"other").unwrap();
    fs::rename(&replacement, &path).unwrap();
    (directory, path, guards)
}

#[cfg(unix)]
#[test]
fn an_index_open_that_found_another_file_is_refused_by_path_and_the_held_one_is_admitted() {
    let (_directory, path, guards) = held_then_replaced();
    let (refusal, _file) = admitted(&guards, &path, OwnedFile::from(File::open(&path).unwrap()));
    let refusal = refusal.unwrap_err();
    assert!(matches!(refusal, GuardError::Replaced { .. }));
    assert!(refusal.to_string().contains(&path.display().to_string()));
    let held = guards[0].path().to_path_buf();
    assert_eq!(held, path);
}

#[cfg(unix)]
#[test]
fn a_disk_tier_open_that_found_another_file_is_refused_by_path() {
    let (_directory, path, guards) = held_then_replaced();
    let refusal = open_artifact(&guards, &path).unwrap_err().to_string();
    assert!(refusal.contains(&path.display().to_string()), "{refusal}");
    assert!(refusal.contains("not the file the engine holds"), "{refusal}");
}

#[test]
fn a_disk_tier_open_of_the_held_file_is_admitted() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("model.edrl");
    fs::write(&path, b"held").unwrap();
    let guards = vec![ArtifactGuard::hold(&path).unwrap()];
    assert_eq!(open_artifact(&guards, &path).unwrap().len(), 4);
    let (admitted, _file) = admitted(&guards, &path, OwnedFile::from(File::open(&path).unwrap()));
    admitted.unwrap();
}

#[test]
fn the_transfer_lane_cap_follows_the_librarys_lane_limit() {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.host.task_parallelism = 1000;
    assert_eq!(transfer_lanes(&settings, 64, 4), (64 - 5) / 2);
    assert_eq!(transfer_lanes(&settings, 32, 4), (32 - 5) / 2);
    assert_eq!(transfer_lanes(&settings, 8, 4), 2);
}

#[test]
fn a_plan_with_weights_outside_the_device_is_refused_naming_the_host_bytes() {
    assert_eq!(refuse_offload(&Offload::default()), Ok(()));
    let offload = Offload {
        host: vec!["text/token_embedding".to_string()],
        disk: vec!["text/layers/0/mlp/down".to_string()],
        staging: None,
        window: Some(WindowGeometry {
            slots: 8,
            slot_bytes: 1 << 20,
        }),
        host_arena_bytes: 3 << 20,
    };
    let error = refuse_offload(&offload).unwrap_err();
    assert!(matches!(error, PlanError::WeightsOutsideDevice { arena_bytes, .. } if arena_bytes == 3 << 20));
    let refusal = error.to_string();
    assert!(
        refusal.contains(&format!("needs {} bytes of pinned host memory", 11 << 20)),
        "{refusal}"
    );
    assert!(
        refusal.contains("1 in host memory, 1 in the artifact file"),
        "{refusal}"
    );
}

#[test]
fn objects_read_in_place_from_host_memory_are_not_refused_and_staged_or_disk_ones_are() {
    let host = |names: &[&str]| Offload {
        host: names.iter().map(ToString::to_string).collect(),
        host_arena_bytes: 4096,
        ..Offload::default()
    };
    assert_eq!(refuse_offload(&host(&["text/token_embedding"])), Ok(()));
    assert_eq!(
        refuse_offload(&host(&["text/token_embedding", "text/output_head"])),
        Ok(())
    );
    // A staged object needs the ring the plan carries, and the arena it is read from.
    assert!(refuse_offload(&host(&["text/token_embedding", "text/layers/0/mlp/down"])).is_err());
    let mut staged = host(&["text/token_embedding", "text/layers/0/mlp/down"]);
    staged.staging = Some(StagingGeometry {
        slots: 4,
        slot_bytes: 4096,
    });
    assert_eq!(refuse_offload(&staged), Ok(()));
    staged.host_arena_bytes = 0;
    assert!(refuse_offload(&staged).is_err());
    let mut with_disk = host(&["text/token_embedding"]);
    with_disk.disk = vec!["text/layers/0/mlp/down".to_string()];
    assert!(refuse_offload(&with_disk).is_err());
    // Disk objects are in reach once the plan carries the ring and the window that read them.
    with_disk.staging = Some(StagingGeometry {
        slots: 4,
        slot_bytes: 4096,
    });
    assert!(
        refuse_offload(&with_disk).is_err(),
        "a ring alone does not read the file"
    );
    with_disk.window = Some(WindowGeometry {
        slots: 8,
        slot_bytes: 8192,
    });
    assert_eq!(refuse_offload(&with_disk), Ok(()));
    let bare = Offload {
        disk: vec!["text/layers/0/mlp/down".to_string()],
        window: with_disk.window,
        ..Offload::default()
    };
    assert!(
        refuse_offload(&bare).is_err(),
        "a window without a ring has nowhere to copy to"
    );
}

/// A fan-in of `count` parts whose continuation hands over what it was given and counts its runs.
fn fan_in(count: usize) -> (Arc<SegmentReads>, Arc<Handoff<SegmentParts>>, Arc<AtomicUsize>) {
    let seen = Handoff::new();
    let runs = Arc::new(AtomicUsize::new(0));
    let reads = SegmentReads::new(count, {
        let (seen, runs) = (Arc::clone(&seen), Arc::clone(&runs));
        move |parts| {
            runs.fetch_add(1, Ordering::SeqCst);
            seen.send(parts);
        }
    });
    (reads, seen, runs)
}

#[test]
fn the_continuation_runs_once_when_every_part_arrived() {
    let (reads, seen, runs) = fan_in(3);
    for part in 0..3 {
        assert_eq!(runs.load(Ordering::SeqCst), 0, "not before the last part");
        Arrival::new(&reads, part).arrive(Ok(vec![part as u8]));
    }
    let parts = seen.wait(Duration::from_secs(5)).expect("the continuation ran");
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    for (part, bytes) in parts.into_iter().enumerate() {
        assert_eq!(bytes.unwrap().unwrap(), vec![part as u8]);
    }
}

#[test]
fn a_part_dropped_unrun_still_counts_and_reaches_the_continuation_empty() {
    let (reads, seen, runs) = fan_in(2);
    Arrival::new(&reads, 0).arrive(Ok(vec![7]));
    drop(Arrival::new(&reads, 1));
    let parts = seen.wait(Duration::from_secs(5)).expect("the continuation ran");
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert!(matches!(&parts[0], Some(Ok(bytes)) if bytes == &[7]));
    assert!(parts[1].is_none(), "a part that never ran is told apart");
}

#[test]
fn parts_arriving_from_many_threads_run_the_continuation_once() {
    const PARTS: usize = 8;
    for _ in 0..200 {
        let (reads, seen, runs) = fan_in(PARTS);
        let arrivals: Vec<Arrival> = (0..PARTS).map(|part| Arrival::new(&reads, part)).collect();
        let threads: Vec<_> = arrivals
            .into_iter()
            .enumerate()
            .map(|(part, arrival)| thread::spawn(move || arrival.arrive(Ok(vec![part as u8]))))
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }
        let parts = seen.wait(Duration::from_secs(5)).expect("the continuation ran");
        assert_eq!(runs.load(Ordering::SeqCst), 1);
        assert!(
            parts.iter().all(Option::is_some),
            "every part's bytes arrived before the continuation"
        );
    }
}
