//! The contracts of the pieces of the startup that need no device: the refusals of a plan the start cannot serve, the
//! widened-weight lookup, the admission of a plan and the pool of the expert cache, and the owner of a start that never
//! got a lattice.

use euhedral_inference_edrl::tiny_flash::tiny_config;
use euhedral_inference_settings::KvFormat;

use super::*;

fn job(layer: u32, offset: u64) -> PadJob {
    let source = Weight {
        // SAFETY: the address is only compared, never dereferenced.
        address: unsafe { DevicePtr::from_raw(0x1000) },
        bytes: 64,
    };
    PadJob {
        layer,
        source,
        target_offset: offset,
        target_bytes: 96,
    }
}

#[test]
fn a_widened_weight_is_found_by_layer_at_its_offset() {
    // SAFETY: the address is only compared, never dereferenced.
    let base = unsafe { DevicePtr::from_raw(0x10_0000) };
    let padded = PaddedDown {
        jobs: vec![job(3, 0), job(7, 256)],
        base: Some(base),
    };
    let weight = padded.weight(7).expect("layer 7 has a widened weight");
    assert_eq!(weight.address.get(), base.get() + 256);
    assert_eq!(weight.bytes, 96);
    assert!(padded.weight(4).is_none(), "layer 4 has none");
}

#[test]
fn no_widened_region_means_no_widened_weight() {
    let padded = PaddedDown {
        jobs: Vec::new(),
        base: None,
    };
    assert!(padded.weight(0).is_none());
}

#[test]
fn an_idle_owner_runs_the_free_and_returns_its_result() {
    assert_eq!(RuntimeOwner::idle().shutdown_with(Closing::Forced, || 41 + 1), 42);
}

use euhedral_inference_edrl::{
    ComponentGroup, ExpertBank, ExpertProjection, ExpertRecord, TensorDataType, WeightFormat, WeightLayout,
};

use euhedral_inference_model::residency::accounting::MemoryAccount;
use euhedral_inference_model::residency::flash::{DeviceBytes, ExpertCacheGeometry, ExpertStagingGeometry, HostBytes};

const RECORD: u64 = 4096;

fn plan_with(store: ExpertStoreMode, ngram: NgramMode, slots: usize, slot_bytes: u64) -> FlashPlan {
    FlashPlan {
        kv_format: KvFormat::Nvfp4,
        max_context_tokens: 1,
        mode: FlashMode::TEXT,
        objects: Vec::new(),
        banks: Vec::new(),
        device: DeviceBytes {
            free: 1 << 30,
            kv: 0,
            indexer: 0,
            gdn_state: 0,
            workspace: 0,
            runtime_reserve: 0,
            fixed_resident: 0,
            staging_ring: 0,
            expert_cache: slots as u64 * slot_bytes,
            slack: 0,
        },
        host: HostBytes {
            mapped: 0,
            staged: 0,
            expert_staging_pinned: 0,
            expert_ram: 0,
            expert_ram_slots: 0,
            expert_file: 0,
            ngram_pinned: 0,
            ngram_file: 0,
            deferred_mtp: 0,
            deferred_vision: 0,
        },
        expert_cache: ExpertCacheGeometry {
            slot_bytes,
            slot_count: slots,
            total_experts: 8,
            minimum_slots: 1,
        },
        staging: None,
        expert_staging: ExpertStagingGeometry {
            slots: 2,
            slot_bytes: RECORD,
        },
        expert_store: store,
        ngram,
        prefill_chunk_tokens: 1,
        lanes: 1,
    }
}

fn experts() -> ExpertLayout {
    let projection = ExpertProjection {
        name: "gate".to_owned(),
        shape: vec![1],
        dtype: TensorDataType::Bf16,
        format: WeightFormat::Nvfp4,
        layout: WeightLayout::RowSplitK128V1,
        record_offset: 0,
        bytes: 1,
    };
    let records = (0..4)
        .map(|index| ExpertRecord {
            offset: RECORD * (index + 1),
            bytes: RECORD,
            crc32: 0,
        })
        .collect();
    let bank = ExpertBank::new("experts", ComponentGroup::RoutedExpert, 0, vec![projection], records).expect("a bank");
    ExpertLayout::new(&[bank], RECORD * 5).expect("a layout")
}

#[test]
fn a_plan_that_holds_every_expert_record_in_memory_is_refused() {
    let held = plan_with(ExpertStoreMode::RamResident, NgramMode::MappedFile, 2, RECORD);
    let error = refuse_unserved(&held, &HostBudget::stated(24 << 30)).expect_err("the records are not preloaded");
    let message = error.to_string();
    assert!(message.contains("expert records"), "{message}");
    assert!(
        message.contains(&(24u64 << 30).to_string()),
        "the stated budget is named: {message}"
    );
    assert!(message.contains("memory.host-limit"), "{message}");
    // The plan holds every record when the host budget is large: the advice shrinks it, never grows it.
    assert!(message.contains("lower memory.host-limit"), "{message}");
    assert!(message.contains("raise memory.host-margin"), "{message}");
    assert!(!message.contains("raise memory.host-limit"), "{message}");
}

#[test]
fn a_plan_that_pins_the_ngram_tables_is_refused() {
    let pinned = plan_with(ExpertStoreMode::FileBacked, NgramMode::PinnedArena, 2, RECORD);
    let error = refuse_unserved(&pinned, &HostBudget::stated(24 << 30)).expect_err("the tables are read from the file");
    assert!(error.to_string().contains("n-gram"), "{error}");
}

#[test]
fn a_plan_that_caches_or_reads_records_and_maps_the_tables_is_served() {
    for store in [ExpertStoreMode::RamCached, ExpertStoreMode::FileBacked] {
        refuse_unserved(
            &plan_with(store, NgramMode::MappedFile, 2, RECORD),
            &HostBudget::stated(24 << 30),
        )
        .expect("served");
    }
}

#[test]
fn a_cache_sized_for_other_records_than_the_layouts_is_refused() {
    let layout = experts();
    let good = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 2, RECORD);
    check_cache(&good, &layout, 1, 1).expect("the slots hold the largest record");
    let small = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 2, RECORD / 2);
    assert!(check_cache(&small, &layout, 1, 1).is_err(), "device slots too small");
    let mut staged = good;
    staged.expert_staging.slot_bytes = RECORD * 2;
    assert!(
        check_cache(&staged, &layout, 1, 1).is_err(),
        "staging slots of another size"
    );
}

#[test]
fn a_read_setting_of_zero_is_refused_by_name() {
    let layout = experts();
    let good = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 2, RECORD);
    let split = check_cache(&good, &layout, 0, 1).expect_err("no parts");
    assert!(split.to_string().contains("read-split"), "{split}");
    let reads = check_cache(&good, &layout, 1, 0).expect_err("no reads");
    assert!(reads.to_string().contains("concurrent-reads"), "{reads}");
}

#[test]
fn the_expert_pool_is_leased_whole_and_the_account_closes_clean() {
    let account = MemoryAccount::open(1 << 30);
    let admitted = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 4, RECORD);
    let mut reservation = account.admit_flash(&admitted).expect("admitted");
    let pool = account
        .expert_pool(&mut reservation, 0x1000_0000, RECORD, 4)
        .expect("the plan admitted the pool");
    let slots = DeviceSlots::lease(&pool, account.holders(), 4).expect("every slot leased");
    drop((slots, pool, reservation));
    assert!(account.close().is_clean(), "no claim is left");
}

#[test]
fn a_pool_larger_than_the_plan_admitted_is_refused() {
    let account = MemoryAccount::open(1 << 30);
    let admitted = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 4, RECORD);
    let mut reservation = account.admit_flash(&admitted).expect("admitted");
    let error = account
        .expert_pool(&mut reservation, 0x1000_0000, RECORD, 5)
        .expect_err("a fifth slot was not admitted");
    assert!(error.to_string().contains("expert cache"), "{error}");
}

#[test]
fn a_pool_whose_size_overflows_is_refused() {
    let account = MemoryAccount::open(1 << 30);
    let admitted = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 4, RECORD);
    let mut reservation = account.admit_flash(&admitted).expect("admitted");
    let error = account
        .expert_pool(&mut reservation, 0, u64::MAX, 2)
        .expect_err("the size overflows");
    assert!(error.to_string().contains("overflow"), "{error}");
}

/// The homes the tiny configuration's two n-gram shards (layer 1: 16 rows of 64 values each) have when they are in the
/// file at 1000 and 5000 and hold `bytes`; any other name has none.
fn shard_homes(bytes: u64) -> impl Fn(&str) -> Option<Home> {
    move |name| {
        let offset = match name {
            "text/layers/1/ple/ngram/shard_000" => 1000,
            "text/layers/1/ple/ngram/shard_001" => 5000,
            _ => return None,
        };
        Some(Home::File { offset, bytes })
    }
}

fn shard_bytes() -> u64 {
    NgramRows::shard_extent(0, 16, 32, 64).expect("a shard").0
}

#[test]
fn n_gram_shards_that_are_all_placed_in_the_file_and_hold_their_rows_are_served() {
    let config = tiny_config();
    check_ngram(&config, shard_homes(shard_bytes())).expect("every shard holds its rows");
    check_ngram(&config, shard_homes(shard_bytes() + 4096)).expect("a longer shard holds them too");
}

#[test]
fn an_n_gram_shard_that_is_missing_or_short_is_refused_naming_it_before_anything_is_allocated() {
    let config = tiny_config();
    let missing = check_ngram(&config, |name| {
        shard_homes(shard_bytes())(name).filter(|_| !name.ends_with("001"))
    })
    .expect_err("a shard is missing")
    .to_string();
    assert!(missing.contains("shard_001"), "{missing}");
    let on_device = check_ngram(&config, |name| {
        shard_homes(shard_bytes())(name).map(|_| Home::Device { offset: 0 })
    })
    .expect_err("a shard that is not in the file")
    .to_string();
    assert!(on_device.contains("shard_000"), "{on_device}");
    let short = check_ngram(&config, shard_homes(shard_bytes() - 1))
        .expect_err("a shard shorter than its rows")
        .to_string();
    assert!(
        short.contains("shard_000") && short.contains(&shard_bytes().to_string()),
        "{short}"
    );
}

#[test]
fn the_scale_of_each_shard_is_read_from_its_trailer_in_the_order_of_the_tables() {
    let config = tiny_config();
    let trailer = NgramRows::shard_extent(0, 16, 32, 64).expect("a shard").1;
    let ranges = scale_ranges(&config, shard_homes(shard_bytes())).expect("placed");
    let at: Vec<_> = ranges.into_iter().map(|(range, _)| range).collect();
    assert_eq!(at, [1000 + trailer..1004 + trailer, 5000 + trailer..5004 + trailer]);
    assert!(scale_ranges(&config, |_| None).is_err());
}

#[test]
fn a_model_whose_engine_did_not_end_is_never_freed_and_its_cache_is_left_alone() {
    let mut asked = false;
    let kept = Release::decide(false, || {
        asked = true;
        true
    });
    assert!(matches!(kept, Release::Keep(_)), "{kept:?}");
    assert!(!asked, "the cache's loads were cut under a running graph");
}

#[test]
fn a_model_is_freed_only_when_the_engine_and_the_cache_have_ended() {
    assert_eq!(Release::decide(true, || true), Release::Free);
    assert!(matches!(Release::decide(true, || false), Release::Keep(_)));
}

/// What a fake model did at the end of its shutdown.
#[derive(Default)]
struct Fate {
    freed: bool,
    kept: bool,
}

fn concluded(decided: Release) -> (Result<(), EngineError>, Fate) {
    let mut fate = Fate::default();
    let result = conclude(
        decided,
        64,
        &mut fate,
        |fate| fate.freed = true,
        |fate| fate.kept = true,
    );
    (result, fate)
}

#[test]
fn a_model_the_decision_frees_is_freed() {
    let (result, fate) = concluded(Release::Free);
    assert!(fate.freed && !fate.kept);
    assert!(result.is_ok());
}

#[test]
fn a_model_the_decision_keeps_is_kept_and_the_error_names_why_and_the_bytes() {
    let (result, fate) = concluded(Release::Keep("a reason"));
    assert!(!fate.freed && fate.kept);
    assert!(matches!(result, Err(EngineError::Runtime(left)) if left.contains("a reason") && left.contains("64")));
}

#[test]
fn a_kept_model_counts_its_bytes_again_and_a_freed_one_stays_at_zero() {
    let bytes = AtomicU64::new(0);
    counted(&Ok(()), &bytes, 64);
    assert_eq!(bytes.load(Ordering::Acquire), 0);
    counted(&Err(EngineError::Runtime("kept".to_owned())), &bytes, 64);
    assert_eq!(bytes.load(Ordering::Acquire), 64);
}

#[path = "../../../tests/unit/flash/expert_retention.rs"]
mod expert_retention;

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
    use euhedral_inference_settings::MemorySettings;

    use crate::flash::assembly::{Blueprint, Ingredients, ngram_ids, sequence_spec};
    use crate::flash::load::FixedLinear;
    use crate::flash::ple::NgramEncoding;
    use crate::flash::step::Buckets;
    use crate::frames::step;

    let path = PathBuf::from(var_os("EUHEDRAL_TEST_QWEN4_ARTIFACT").expect("Qwen4 artifact path"));
    assert_eq!(super::super::start::family_at(&path).unwrap(), ModelFamily::Qwen4MoeV3);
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
    assert!(
        FlashModelConfig::from_flash(config)
            .unwrap_err()
            .to_string()
            .contains("requires Qwen4 text execution")
    );
    let dimensions = FlashModelConfig::from_flash_geometry(config).unwrap();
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
