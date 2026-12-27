use super::*;

#[test]
fn prefill_host_workspace_counts_all_simultaneous_pinned_loans_and_gather_buffers() {
    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    config.ngram.size = 3;
    config.ngram.heads_per_ngram = 8;

    // Eight PLE loans of 1 or 2 MiB, three router loans and the 32 KiB input record loan.
    for (rows, pinned, resident) in [(4096, 9_142_272, 31_080_456), (7936, 18_251_776, 60_757_000)] {
        assert_eq!(prefill_host_workspace(&config, rows), Some((pinned, resident)));
    }
}

#[test]
#[ignore = "requires the exported Qwen4 artifact"]
#[allow(
    clippy::disallowed_methods,
    reason = "the artifact proof opens the file and reads only its tables before binding"
)]
fn the_exported_qwen4_artifact_binds_fixed_projections_and_file_backed_fp8_ple() {
    use std::env::var_os;
    use std::fs::File;
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::OnceLock;
    use std::time::Instant;

    use euhedral_core::generics::{AbstractExecutor, LatticeSource};
    use euhedral_core::impls::DefaultExecutor;
    use euhedral_inference_model::flash::seq_state::SequenceLayout;
    use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;
    use euhedral_inference_model::residency::flash::plan_flash;
    use euhedral_inference_settings::MemorySettings;

    use crate::flash::assembly::{Blueprint, Ingredients, ngram_ids, sequence_spec};
    use crate::flash::load::FixedLinear;
    use crate::flash::ple::NgramEncoding;
    use crate::flash::start::family_at;
    use crate::flash::step::Buckets;
    use crate::frames::step;

    let path = PathBuf::from(var_os("EUHEDRAL_TEST_QWEN4_ARTIFACT").expect("Qwen4 artifact path"));
    assert_eq!(family_at(&path).unwrap(), ModelFamily::Qwen4MoeV3);
    let mut reader = File::open(&path).unwrap();
    let length = reader.metadata().unwrap().len();
    let artifact = Arc::new(
        FlashArtifact::open(length, |range| {
            let mut bytes = vec![0; (range.end - range.start) as usize];
            reader.seek(SeekFrom::Start(range.start)).unwrap();
            reader.read_exact(&mut bytes).unwrap();
            Ok(bytes)
        })
        .unwrap(),
    );
    let config = artifact.config();
    let dimensions = FlashModelConfig::from_flash(config).unwrap();
    assert!(dimensions.calibrated_experts);
    let host = HostBudget::stated(12 << 30);
    let plan = plan_flash(
        &dimensions,
        artifact.tables().tensors(),
        artifact.tables().banks(),
        &MemorySettings::default(),
        FlashPlanInputs {
            kv_format: KvFormat::Fp8,
            device_free: 20 << 30,
            host,
            max_context_tokens: 256,
            mode: FlashMode::TEXT,
        },
    )
    .unwrap();
    refuse_unserved(&plan, &host).unwrap();
    let layout = FixedLayout::of(&plan, artifact.tables().tensors()).unwrap();
    check_ngram(config, |name| layout.home(name)).unwrap();
    assert!(scale_ranges(config, |name| layout.home(name)).unwrap().is_empty());

    let io = AsyncIo::open().unwrap();
    let wait = |done: &dyn Fn() -> bool, description| {
        let deadline = Instant::now() + Duration::from_secs(30);
        while !done() {
            assert!(Instant::now() < deadline, "{description} never completed");
            io.reap();
            io.pull(&mut |frame| DefaultExecutor::new().run(frame), &mut |_| false, u64::MAX);
        }
    };
    let opened = Arc::new(OnceLock::new());
    let completed = Arc::clone(&opened);
    io.open_path(
        &path,
        OpenSpec::default(),
        Box::new(move |result| {
            let _ = completed.set(result);
            step(Kind::NgramRead, 0, || {}).into_box()
        }),
    )
    .unwrap();
    wait(&|| opened.get().is_some(), "open");
    let file = Arc::new(Arc::try_unwrap(opened).unwrap().into_inner().unwrap().unwrap());
    let experts = Arc::new(ExpertLayout::new(artifact.tables().banks(), length).unwrap());
    let planned = Planned {
        static_plan: None,
        opened: Opened {
            file,
            length,
            artifact: Arc::clone(&artifact),
        },
        dimensions,
        plan,
        layout,
        experts,
        piece: DiskReadPiece::from_setting(MemorySettings::default().disk_read_piece).unwrap(),
    };
    let tables = ngram_tables(&planned, &io, &[]).unwrap();
    assert_eq!(tables.len(), 1);
    let (layer, table) = &tables[0];
    assert_eq!(*layer, 1);
    assert_eq!(table.encoding(), NgramEncoding::Fp8 { scale: 0.005126953 });
    assert_eq!(table.record_bytes(), 128);

    // SAFETY: the test only compares and offsets these addresses.
    let at = |address| unsafe { DevicePtr::from_raw(address) };
    let weights = planned.layout.resolve(at(1 << 40), Some(at(2 << 40))).unwrap();
    assert!(matches!(
        weights.linear("text/layers/0/gdn/in_proj_qkv").unwrap(),
        FixedLinear::Bf16(_)
    ));
    assert!(matches!(
        weights.linear("text/layers/3/attention/q_proj").unwrap(),
        FixedLinear::Bf16(_)
    ));
    assert_eq!(padding(&weights, 40, 2048, 512, 768).1, 0);
    let sequence = SequenceLayout::over(&sequence_spec(config, 256).unwrap(), at(3 << 40)).unwrap();
    let blueprint = Blueprint::new(&Ingredients {
        config,
        weights: &weights,
        padded_down: &PaddedDown::none(),
        tables: &tables,
        banks: artifact.tables().banks(),
        layout: &sequence,
        buckets: Buckets::new(16, config.moe.num_experts, config.moe.experts_per_token).unwrap(),
        device: Nvfp4Device::with_native_route(true, 170),
        max_tokens: 256,
    })
    .unwrap();
    assert_eq!(blueprint.scratch().expansion, 0);

    let tokens = [248045, 8678, 198, 24342, 248044, 286, 4879, 369, 716, 310, 974];
    let hash = ngram_ids(config).unwrap();
    let (ids, _) = hash.compute(&hash.fresh_context(), &tokens).unwrap();
    // The first head at BOS and just after EOS agrees with the upstream prompt reference.
    assert_eq!(ids[0], 9_099_422);
    assert_eq!(ids[5 * hash.heads()], 6_747_695);
    let gathered = Arc::new(OnceLock::new());
    let completed = Arc::clone(&gathered);
    table
        .gather(
            &ids,
            0..ids.len(),
            Box::new(move |result| {
                let _ = completed.set(result);
            }),
        )
        .unwrap();
    wait(&|| gathered.get().is_some(), "sparse row gather");
    let gathered = gathered.get().unwrap().as_ref().unwrap();
    assert_eq!(gathered.len(), ids.len() * 128);

    // A direct file read on the test thread independently locates the same rows.
    let geometry = NgramGeometry::of(config).unwrap();
    for (id, row) in ids.into_iter().zip(gathered.as_chunks::<128>().0) {
        let shard = id / geometry.shard_rows;
        let name = ngram_shard(*layer, shard as u32);
        let (offset, _) = weights.file_range(&name).unwrap();
        let mut expected = [0; 128];
        reader
            .seek(SeekFrom::Start(offset + (id % geometry.shard_rows) * 128))
            .unwrap();
        reader.read_exact(&mut expected).unwrap();
        assert_eq!(row, &expected);
    }
}
