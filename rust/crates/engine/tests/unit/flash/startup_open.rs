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
    use euhedral_inference_edrl::tiny_flash::TinyFlash;
    use euhedral_inference_model::residency::accounting::MemoryAccount;
    use euhedral_inference_settings::MemorySettings;

    let mut config = tiny_config();
    config.attention.head_dim = 256;
    config.qsa.head_dim = 128;
    config.gdn.key_head_dim = 128;
    config.gdn.value_head_dim = 128;
    let fixture = TinyFlash::new(config);
    let plan = plan_flash_with_compact(
        &FlashModelConfig::from_flash(&fixture.config).unwrap(),
        &fixture.tensors,
        &fixture.banks,
        &MemorySettings::default(),
        FlashPlanInputs {
            kv_format: KvFormat::Fp8,
            device_free: 24 << 30,
            host: HostBudget::stated(0),
            max_context_tokens: 256,
            mode: FlashMode::TEXT,
        },
        4096,
        false,
        1 << 20,
    )
    .unwrap();

    let compact = Ring::sized(8, 64 << 20, 8 << 20, 8);
    let spec = sequence_spec(&fixture.config, 256).unwrap();
    let geometry = Geometry::new(&spec, 128, 256, KvFormat::Fp8, 2).unwrap();
    for checkpoint in [None, Some(geometry)] {
        let account = MemoryAccount::open(24 << 30);
        let bytes = checkpoint
            .as_ref()
            .map_or(LocationBytes { device: 0, host: 0 }, |geometry| {
                geometry.charges().unwrap()
            });
        let total_host = compact.pinned_bytes() + bytes.host;
        let mut reservation = account.admit_flash_with(&plan, bytes.device, total_host).unwrap();
        assert_eq!(reservation.admitted().host, total_host);
        let admitted = Admitted::claim(checkpoint, &mut reservation).unwrap();
        assert_eq!(admitted.is_some(), bytes.host > 0);
        let uploaded = UploadRing::admit(compact, &mut reservation).unwrap();
        assert!(UploadRing::admit(compact, &mut reservation).is_err());
        let (ordinary, claim) = fixed_upload_ring(None, 8, 64 << 20, 64 << 20, 8);
        assert!(claim.is_none() && ordinary.piece_bytes > compact.piece_bytes);
        let (fixed, claim) = fixed_upload_ring(Some(uploaded), 8, 64 << 20, 64 << 20, 8);
        assert_eq!(fixed, compact);
        assert_eq!(claim.as_ref().unwrap().bytes(), fixed.pinned_bytes());
        drop(claim);
        drop(admitted);
        drop(reservation);
        assert!(account.close().is_clean());
    }
}
