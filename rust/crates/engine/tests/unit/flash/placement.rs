use super::*;

use crate::flash::serve::placement_summary;
use crate::flash::static_bank::{RECORD_BYTES, RECORDS};
use crate::residency::experts::{ExpertId, TierDirective, TierSettle};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

fn limits() -> UploadLimits {
    UploadLimits {
        parallelism: 8,
        pool: 64 * MIB,
        lanes: 8,
    }
}

#[test]
fn the_upload_ring_and_mapped_weights_fit_the_same_pinned_ceiling() {
    let mut plan = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 2, RECORD);
    plan.host.mapped = 970 * MIB;
    let limits = limits();
    let workspace = (9_142_272, 31_080_456);
    let minimum = Ring::sized(limits.parallelism, limits.pool, 0, limits.lanes).pinned_bytes();
    for (staging, directory) in [(16 * RECORD_BYTES, 0), (0, PINNED_DIRECTORY_BYTES)] {
        plan.host.expert_staging_pinned = staging;
        let pinned = plan.host.pinned() + directory + workspace.0 + minimum;
        let total = plan.host.pinned() + directory + workspace.1 + minimum;
        let place = |pinnable_bytes, resident_bytes| {
            limits.ring(
                HostBudget {
                    pinnable_bytes,
                    resident_bytes,
                    source: BudgetSource::Explicit,
                },
                &plan,
                directory,
                workspace,
            )
        };
        assert_eq!(place(pinned, total).unwrap().pinned_bytes(), minimum);
        assert!(place(pinned - 1, total).is_err());
        assert!(place(pinned, total - 1).is_err());
        assert!(place(512 * MIB, 18 * GIB).is_err());
        assert!(
            UploadLimits {
                pool: minimum - 1,
                ..limits
            }
            .ring(HostBudget::stated(18 * GIB), &plan, directory, workspace)
            .is_err()
        );
    }
}

#[test]
fn a_demand_tier_keeps_its_ordinary_memory_charge_until_the_last_lease_ends() {
    let layout = Arc::new(experts());
    let mut plan = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 2, RECORD);
    plan.expert_cache.total_experts = layout.keys() as u64;
    demand_cache(&mut plan, &layout, MIB);
    let bytes = plan.host.expert_ram;
    assert!(bytes > 4 * RECORD);
    assert_eq!(plan.host.expert_ram_slots, 4);
    demand_cache(&mut plan, &layout, bytes - 1);
    assert_eq!(plan.host.expert_ram_slots, 3);
    let threshold = plan.host.expert_ram;
    demand_cache(&mut plan, &layout, threshold - 1);
    assert_eq!(plan.host.expert_ram_slots, 0);
    demand_cache(&mut plan, &layout, bytes);
    let account = MemoryAccount::open(GIB);
    let mut reservation = account.admit_flash(&plan).unwrap();
    assert_eq!(reservation.admitted().host, bytes);
    assert!(reservation.claim(Consumer::HostWeights, 1).is_err());
    assert!(reservation.claim_expert_ram(bytes + 1).is_err());
    let claim = reservation.claim_expert_ram(bytes).unwrap();
    drop(reservation);
    let (memory, mut shards) = RamTier::demand(layout, 4, claim).unwrap().into_parts();
    let target = ExpertId { bank: 0, expert: 0 };
    let shard = &mut shards[0];
    let TierDirective::Fill { slot } = shard.plan_decode(target).unwrap() else {
        panic!("first access must read")
    };
    let mut writer = memory.write(slot).unwrap();
    writer.bytes_mut().unwrap().fill(7);
    assert_eq!(shard.plan_decode(target).unwrap(), TierDirective::Bypass);
    drop(writer);
    shard.apply(TierSettle::Abandoned(slot)).unwrap();
    assert!(!shard.is_ready(target));
    let TierDirective::Fill { slot } = shard.plan_decode(target).unwrap() else {
        panic!("abandoned read must refill")
    };
    memory.write(slot).unwrap().bytes_mut().unwrap().fill(23);
    shard.apply(TierSettle::Filled(slot)).unwrap();
    assert_eq!(shard.plan_decode(target).unwrap(), TierDirective::Hit { slot });
    let lease = memory.read(slot).unwrap();
    assert_eq!(shard.stats().misses, [2]);
    assert_eq!(shard.stats().hits, [1]);
    assert_eq!(shard.stats().ready, [1]);
    assert_eq!(shard.stats().bypasses, [1]);
    drop(shards);
    drop(memory);
    assert_eq!(account.held().host, bytes);
    assert!(lease.bytes().iter().all(|&byte| byte == 23));
    drop(lease);
    assert_eq!(account.held().host, 0);
    assert!(account.close().is_clean());
}

#[test]
#[ignore = "reads only the index of the exported Qwen4 fixture"]
#[allow(
    clippy::disallowed_methods,
    reason = "the placement proof reads only the model header and index"
)]
fn exported_qwen4_placement_reserves_transport_before_the_demand_cache() {
    use euhedral_inference_settings::{ByteSize, MemorySettings};
    use std::env::var_os;
    use std::io::{Read, Seek, SeekFrom};
    let path = var_os("EUHEDRAL_TEST_QWEN4_ARTIFACT").expect("Qwen4 artifact");
    let mut file = File::open(path).unwrap();
    let length = file.metadata().unwrap().len();
    let artifact = FlashArtifact::open(length, |range| {
        let mut bytes = vec![0; (range.end - range.start) as usize];
        file.seek(SeekFrom::Start(range.start)).unwrap();
        file.read_exact(&mut bytes).unwrap();
        Ok(bytes)
    })
    .unwrap();
    let config = artifact.config();
    let dimensions = FlashModelConfig::from_flash(config).unwrap();
    let memory = MemorySettings {
        gpu_reserve: ByteSize::mib(700),
        ..MemorySettings::default()
    };
    let tables = artifact.tables();
    let experts = ExpertLayout::new(tables.banks(), length).unwrap();
    assert_eq!(experts.keys(), RECORDS);
    assert_eq!(experts.banks(), 40);
    for bank in tables.banks() {
        assert_eq!(bank.expert_count(), 256);
        assert!(bank.records().iter().all(|record| record.bytes == RECORD_BYTES));
        assert!(
            bank.records()
                .windows(2)
                .all(|pair| pair[0].offset + RECORD_BYTES == pair[1].offset)
        );
    }
    for context in [32_768, 131_072] {
        let inputs = |device_free, host| FlashPlanInputs {
            device_free,
            host,
            max_context_tokens: context,
            kv_format: KvFormat::Fp8,
            mode: FlashMode::TEXT,
        };
        let native = |device_free, host| {
            plan_flash_with_head(
                &dimensions,
                tables.tensors(),
                tables.banks(),
                &memory,
                inputs(device_free, host),
                Some(4096),
                false,
            )
            .unwrap()
        };
        let ample = HostBudget::stated(48 * GIB);
        let complete = native(32 * GIB, ample);
        assert_eq!(complete.expert_cache.slot_count, RECORDS);
        assert_eq!(complete.host.mapped, 970 * MIB);
        let minimum = complete.device.planned();
        let partial = minimum - (RECORDS as u64 - 7704) * RECORD_BYTES;
        for pool in [64 * MIB, 128 * MIB, 256 * MIB] {
            let upload = UploadLimits { pool, ..limits() };
            for cap in [0, 12, 16, 18, 48] {
                let budget = if cap == 0 { ample } else { HostBudget::stated(cap * GIB) };
                let host = HostBudget {
                    resident_bytes: cap * GIB,
                    ..budget
                };
                let full = native(minimum, host);
                assert_eq!(full.expert_cache.slot_count, RECORDS);
                assert_eq!(full.host.expert_ram, 0);
                assert_eq!(full.ngram, NgramMode::MappedFile);
                let UploadPlacement { plan: full, .. } = native_upload(config, budget, upload, full).unwrap();
                for supplied in [false, true] {
                    assert!(!use_companion(supplied, Some(&full)));
                }
                let plan = native(partial, host);
                assert_eq!(plan.expert_cache.slot_count, 7704);
                let UploadPlacement {
                    mut plan,
                    ring,
                    base_pinned,
                    base_host,
                } = native_upload(config, budget, upload, plan).unwrap();
                assert!(use_companion(true, Some(&plan)));
                assert!(!use_companion(false, Some(&plan)));
                let fixed = plan.host.pinned() + ring.pinned_bytes() + base_host;
                demand_cache(&mut plan, &experts, host.resident_bytes.saturating_sub(fixed));
                let slots = plan.host.expert_ram_slots;
                let spec = sequence_spec(config, context as u32).unwrap();
                let width = u64::from(config.attention.num_kv_heads) * u64::from(config.attention.head_dim);
                let checkpoint = Geometry::new(
                    &spec,
                    4096,
                    width,
                    KvFormat::Fp8,
                    ngram_ids(config).unwrap().context_length(),
                )
                .unwrap()
                .charges()
                .unwrap();
                let threshold = |slots| RamTier::demand_capacity(&experts, slots, u64::MAX).1 + fixed;
                let bytes = slots as u64 * experts.slot_bytes() as u64;
                let metadata = plan.host.expert_ram - bytes;
                let pinned = plan.host.pinned() + ring.pinned_bytes() + base_pinned;
                let pageable = base_host - base_pinned + plan.host.expert_ram;
                let account = MemoryAccount::open(partial);
                let reservation = account
                    .admit_flash_with(&plan, 0, ring.pinned_bytes() + base_host)
                    .unwrap();
                assert_eq!(reservation.admitted().host, pinned + pageable);
                assert_eq!(reservation.admitted().device, partial);
                assert_eq!(account.held(), reservation.admitted());
                drop(reservation);
                assert!(account.close().is_clean());
                eprintln!(
                    "ledger context={context} pool={pool} device={partial} host_limit={} pinned_limit={} fixed={fixed} pinned={pinned} pageable={pageable} mapped={} staging={} ring={} prefill_pinned={base_pinned} prefill_total={base_host} gpu_slots={} ram_slots={slots} records={bytes} metadata={metadata} cache_min={} full_ram_min={} full_gpu_min={minimum} checkpoint_host={} checkpoint_device={} slack={}",
                    host.resident_bytes,
                    budget.pinnable_bytes,
                    plan.host.mapped,
                    plan.host.expert_staging_pinned,
                    ring.pinned_bytes(),
                    plan.expert_cache.slot_count,
                    threshold(7705),
                    threshold(RECORDS as u64),
                    checkpoint.host,
                    checkpoint.device,
                    plan.device.slack
                );
                assert!(checkpoint.device > plan.device.slack);
                assert!(
                    checkpoint_placement(
                        4096,
                        checkpoint.device,
                        LocationBytes {
                            device: plan.device.slack,
                            host: budget.resident_bytes
                        },
                        LocationBytes { device: 0, host: fixed },
                        checkpoint
                    )
                    .is_err()
                );
                match cap {
                    0 | 12 => assert_eq!(slots, 0),
                    16 => assert!((7705..RECORDS).contains(&slots)),
                    18 if pool > 64 * MIB => assert!((7705..RECORDS).contains(&slots)),
                    18 | 48 => assert_eq!(slots, RECORDS),
                    _ => unreachable!(),
                }
                assert_eq!(plan.ngram, NgramMode::MappedFile);
                if slots > 0 {
                    let charge = plan.host.expert_ram;
                    for (available, expected) in [(charge - 1, slots - 1), (charge, slots), (charge + 1, slots)] {
                        demand_cache(&mut plan, &experts, available);
                        assert_eq!(plan.host.expert_ram_slots, expected);
                    }
                }
            }
        }
        let minimum_ring = Ring::sized(8, limits().pool, 0, 8).pinned_bytes();
        let (inventory, workspace) = host_workspace(config, 4096, context).unwrap();
        let threshold = complete.host.pinned() + minimum_ring + inventory;
        let active = prefill_host_workspace(config, 4096).unwrap().0;
        let kv_tables = dimensions.sparse_attention_layers * if context == 32768 { 4096 } else { 12288 };
        let readbacks = 496_648;
        assert!(inventory >= active + 8 * (MIB / 2) + kv_tables + readbacks);
        let place = |pinnable_bytes| {
            let budget = HostBudget {
                pinnable_bytes,
                ..ample
            };
            place_upload(inputs(minimum, budget), tables.tensors(), true, |inputs| {
                let plan = plan_flash_with_head(
                    &dimensions,
                    tables.tensors(),
                    tables.banks(),
                    &memory,
                    inputs,
                    Some(4096),
                    false,
                )?;
                native_upload(config, budget, limits(), plan)
            })
        };
        for cap in [512 * MIB, 970 * MIB, threshold - 1, threshold] {
            let UploadPlacement { mut plan, ring, .. } = place(cap).unwrap();
            assert_eq!(plan.host.mapped, if cap == threshold { 970 * MIB } else { 0 });
            assert_eq!(plan.expert_cache.slot_count == RECORDS, cap == threshold);
            let pinned = plan.host.pinned() + inventory + ring.pinned_bytes();
            assert!(pinned <= cap);
            let fixed = pinned + workspace - inventory;
            demand_cache(&mut plan, &experts, ample.resident_bytes - fixed);
            let pageable = workspace - inventory + plan.host.expert_ram;
            let ram_slots = plan.host.expert_ram_slots;
            let records = ram_slots as u64 * RECORD_BYTES;
            let metadata = plan.host.expert_ram - records;
            assert_eq!(ram_slots, if cap == threshold { 0 } else { RECORDS });
            eprintln!(
                "fallback context={context} ram_slots={ram_slots} records={records} metadata={metadata} pinned_limit={cap} device={minimum} gpu_slots={} mapped={} threshold={threshold} pinned={pinned} pageable={pageable} ring={} staging={} active={active} inventory={inventory} tables={kv_tables} readbacks={readbacks}",
                plan.expert_cache.slot_count,
                plan.host.mapped,
                ring.pinned_bytes(),
                plan.host.expert_staging_pinned
            );
        }
        let transport = complete.host.expert_staging_pinned + inventory + minimum_ring;
        assert!(place(transport - 1).is_err());
        assert_eq!(place(transport).unwrap().ring.pinned_bytes(), minimum_ring);
        let device = if context == 32_768 { 7 * GIB } else { 8 * GIB };
        let low = HostBudget::stated(12 * GIB);
        let low_plan = |device, budget, int8| {
            place_upload(inputs(device, budget), tables.tensors(), true, |inputs| {
                let plan = plan_flash_with_head(
                    &dimensions,
                    tables.tensors(),
                    tables.banks(),
                    &memory,
                    inputs,
                    Some(4096),
                    int8,
                )?;
                let placement = native_upload(config, budget, limits(), plan)?;
                FixedLayout::with_head(&placement.plan, tables.tensors(), int8).map_err(flash_failed)?;
                Ok(placement)
            })
        };
        let UploadPlacement { mut plan, ring, .. } = low_plan(device, low, false).unwrap();
        let layout = FixedLayout::with_head(&plan, tables.tensors(), false).unwrap();
        assert!(matches!(layout.home("text/output_head"), Some(Home::Host { .. })));
        assert_eq!(layout.host_bytes(), 2 * 970 * MIB);
        for name in ["text/layers/1/ple/key_proj", "text/layers/1/ple/value_proj"] {
            assert!(matches!(layout.home(name), Some(Home::Device { .. })));
        }
        assert_eq!(plan.staging, None);
        assert_eq!(plan.host.staged, 0);
        check_ngram(config, |name| layout.home(name)).unwrap();
        check_cache(&plan, &experts, 1, 8).unwrap();
        let resident_min = minimum - (RECORDS as u64 - 16) * RECORD_BYTES;
        let mapped_min = resident_min - 970 * MIB;
        let fixed = plan.host.pinned() + ring.pinned_bytes() + workspace;
        let pinned = plan.host.pinned() + ring.pinned_bytes() + inventory;
        demand_cache(&mut plan, &experts, low.resident_bytes - fixed);
        let ram_slots = plan.host.expert_ram_slots;
        let records = ram_slots as u64 * RECORD_BYTES;
        let metadata = plan.host.expert_ram - records;
        let pageable = workspace - inventory + plan.host.expert_ram;
        assert!(pinned + pageable <= low.resident_bytes && pinned <= low.pinnable_bytes);
        assert_eq!(
            plan.expert_cache.slot_count as u64,
            16 + (device - mapped_min) / RECORD_BYTES
        );
        assert!(ram_slots > plan.expert_cache.slot_count);
        eprintln!(
            "mapped context={context} device={device} resident_min={resident_min} mapped_min={mapped_min} gpu_slots={} ram_slots={ram_slots} records={records} metadata={metadata} pinned={pinned} pageable={pageable} ring={} staging={} mapped={} slack={} active={active} inventory={inventory}",
            plan.expert_cache.slot_count,
            ring.pinned_bytes(),
            plan.host.expert_staging_pinned,
            plan.host.mapped,
            plan.device.slack
        );
        assert_eq!(
            low_plan(mapped_min, low, false).unwrap().plan.expert_cache.slot_count,
            16
        );
        assert!(low_plan(mapped_min - 1, low, false).is_err());
        assert_eq!(low_plan(resident_min, low, false).unwrap().plan.host.mapped, 970 * MIB);
        let mapped_threshold = threshold + 970 * MIB;
        assert!(low_plan(device, HostBudget::stated(mapped_threshold - 1), false).is_err());
        assert!(
            low_plan(
                device,
                HostBudget {
                    pinnable_bytes: mapped_threshold - 1,
                    ..low
                },
                false
            )
            .is_err()
        );
        assert!(
            low_plan(
                device,
                HostBudget {
                    pinnable_bytes: mapped_threshold,
                    ..low
                },
                false
            )
            .is_ok()
        );
        assert!(low_plan(mapped_min, low, true).is_err());
        let int8 = low_plan(resident_min, low, true).unwrap().plan;
        assert_eq!(int8.host.mapped, 970 * MIB);
        let (compact_cap, rows) = if context == 32768 {
            (24 * GIB, 6912)
        } else {
            (25 * GIB, 6656)
        };
        let mut compact = plan_flash_with_compact(
            &dimensions,
            tables.tensors(),
            tables.banks(),
            &memory,
            inputs(compact_cap, ample),
            4096,
            false,
            17_288_704_000 + DEVICE_AUX_BYTES,
        )
        .unwrap();
        assert_eq!(compact.expert_cache.total_experts, RECORDS as u64);
        assert_eq!(compact.host.expert_ram, 0);
        assert_eq!(compact.host.expert_staging_pinned, 0);
        assert_eq!(compact.ngram, NgramMode::MappedFile);
        let base = host_workspace(config, 4096, context).unwrap();
        let ring = limits().ring(ample, &compact, PINNED_DIRECTORY_BYTES, base).unwrap();
        assert!(ring.pinned_bytes() <= limits().pool);
        let host = compact.grow_resident_prefill(&dimensions, rows, 0, |rows| {
            host_workspace(config, rows, context).map(|(_, total)| total)
        });
        assert_eq!(compact.prefill_chunk_tokens, rows);
        let (pin, total) = host_workspace(config, rows, context).unwrap();
        assert_eq!(total, host);
        let spec = sequence_spec(config, context as u32).unwrap();
        let width = u64::from(config.attention.num_kv_heads) * u64::from(config.attention.head_dim);
        let checkpoint = Geometry::new(
            &spec,
            rows as u32,
            width,
            KvFormat::Fp8,
            ngram_ids(config).unwrap().context_length(),
        )
        .unwrap()
        .charges()
        .unwrap();
        let active = prefill_host_workspace(config, rows).unwrap().0;
        eprintln!(
            "compact context={context} active={active} device={compact_cap} rows={rows} mapped={} ring={} directory={} prefill_total={total} prefill_pinned={pin} slack={} checkpoint_host={} checkpoint_device={}",
            compact.host.mapped,
            ring.pinned_bytes(),
            PINNED_DIRECTORY_BYTES,
            compact.device.slack,
            checkpoint.host,
            checkpoint.device
        );
    }
}

#[test]
#[ignore = "reads only the index of the exported Qwen4 fixture"]
#[allow(
    clippy::disallowed_methods,
    reason = "the placement proof reads only the model header and index"
)]
fn exported_qwen4_prefill_fits_the_widest_checkpoint_cut() {
    use euhedral_inference_settings::{ByteSize, MemorySettings};
    use std::env::var_os;
    use std::io::{Read, Seek, SeekFrom};

    let path = var_os("EUHEDRAL_TEST_QWEN4_ARTIFACT").expect("Qwen4 artifact");
    let mut file = File::open(path).unwrap();
    let length = file.metadata().unwrap().len();
    let artifact = FlashArtifact::open(length, |range| {
        let mut bytes = vec![0; (range.end - range.start) as usize];
        file.seek(SeekFrom::Start(range.start)).unwrap();
        file.read_exact(&mut bytes).unwrap();
        Ok(bytes)
    })
    .unwrap();
    let config = artifact.config();
    let dimensions = FlashModelConfig::from_flash(config).unwrap();
    let memory = MemorySettings {
        gpu_reserve: ByteSize::mib(700),
        ..MemorySettings::default()
    };
    let host = HostBudget::stated(12 * GIB);
    for (device, context, plain, shared, mapped) in [
        (24 * GIB, 32_768, 6912, 6400, false),
        (25 * GIB, 131_072, 6656, 6144, false),
        (24 * GIB, 131_072, 6400, 5888, true),
    ] {
        let mut plan = plan_flash_with_compact(
            &dimensions,
            artifact.tables().tensors(),
            artifact.tables().banks(),
            &memory,
            FlashPlanInputs {
                device_free: device,
                host,
                max_context_tokens: context,
                kv_format: KvFormat::Fp8,
                mode: FlashMode::TEXT,
            },
            4096,
            false,
            17_288_704_000 + DEVICE_AUX_BYTES,
        )
        .unwrap();
        plan.device.expert_cache -= DEVICE_AUX_BYTES;
        plan.device.slack += DEVICE_AUX_BYTES;
        let layout = FixedLayout::of(&plan, artifact.tables().tensors()).unwrap();
        assert_eq!(
            matches!(layout.home("text/output_head"), Some(Home::Host { .. })),
            mapped
        );
        let base = host_workspace(config, 4096, context).unwrap();
        let ring = limits().ring(host, &plan, PINNED_DIRECTORY_BYTES, base).unwrap();
        let transport = PINNED_DIRECTORY_BYTES + ring.pinned_bytes();
        let resident = host.resident_bytes - plan.host.resident();
        let workspace = |rows| {
            let (pinned, total) = host_workspace(config, rows, context)?;
            (pinned + transport + plan.host.pinned() <= host.pinnable_bytes && total + transport <= resident)
                .then_some(total + transport)
        };
        for (cap, expected) in [(None, plain), (Some(4 * GIB), shared)] {
            let mut candidate = plan.clone();
            grow_compact_prefill(
                &mut candidate,
                config,
                &dimensions,
                u64::from(MAX_PREFILL_ROWS),
                cap.map(|cap| CheckpointRoom { cap, host: resident }),
                workspace,
            );
            assert_eq!(
                candidate.prefill_chunk_tokens, expected,
                "device={device} context={context} cap={cap:?}"
            );
            let (geometry, charge) = checkpoint_at(config, context, KvFormat::Fp8, expected).unwrap();
            let extra = LocationBytes {
                device: DEVICE_AUX_BYTES,
                host: workspace(expected).unwrap(),
            };
            let fits = checkpoint_placement(
                geometry.rows,
                4 * GIB,
                LocationBytes {
                    device: candidate.device.slack,
                    host: resident,
                },
                extra,
                charge,
            );
            assert_eq!(fits.is_ok(), cap.is_some());
            eprintln!(
                "compact device={device} context={context} cap={cap:?} rows={expected} slack={} checkpoint_device={}",
                candidate.device.slack - DEVICE_AUX_BYTES,
                charge.device
            );
        }
    }

    let context = 32_768;
    let native = |device_free| {
        plan_flash_with_head(
            &dimensions,
            artifact.tables().tensors(),
            artifact.tables().banks(),
            &memory,
            FlashPlanInputs {
                device_free,
                host,
                max_context_tokens: context,
                kv_format: KvFormat::Fp8,
                mode: FlashMode::TEXT,
            },
            Some(4096),
            false,
        )
        .unwrap()
    };
    let roomy = native(32 * GIB);
    let StaticChoice::Device(route) = StaticBankPlan::choose(
        Qwen4ExpertRouting::DeviceIfResident,
        true,
        config,
        artifact.tables().banks(),
        &roomy,
        &host,
        memory.weight_streaming.concurrent_reads as usize,
    ) else {
        panic!("expected the ordinary full bank to support device routing");
    };
    let route = route.charge();
    let mut wider = roomy.clone();
    wider.grow_prefill(&dimensions, 6400, 0, |_| Some(0));
    assert_eq!(wider.prefill_chunk_tokens, 6400);
    let workspace_delta = wider.device.workspace - roomy.device.workspace;
    for (route_device, route_host) in [(0, 0), (route.device, route.pinned + route.host)] {
        let device_free = roomy.device.planned() + route_device + workspace_delta;
        let UploadPlacement { plan, ring, .. } = native_upload(config, host, limits(), native(device_free)).unwrap();
        assert_eq!(plan.expert_cache.slot_count, RECORDS);
        let host_room = host.resident_bytes - plan.host.resident();
        let workspace = |rows| host_workspace(config, rows, context).map(|(_, total)| total);
        let extra = |rows| LocationBytes {
            device: route_device,
            host: route_host + ring.pinned_bytes() + workspace(rows).unwrap(),
        };
        let room = CheckpointRoom {
            cap: 4 * GIB,
            host: host_room,
        };
        let mut plain = plan.clone();
        plain.grow_prefill(&dimensions, MAX_INDEXED_PREFILL_CHUNK_TOKENS, route_device, workspace);
        assert_eq!(plain.prefill_chunk_tokens, 6400);
        let (_, charge) = checkpoint_at(config, context, KvFormat::Fp8, 6400).unwrap();
        assert!(
            checkpoint_placement(
                6400,
                room.cap,
                LocationBytes {
                    device: plain.device.slack,
                    host: host_room
                },
                extra(6400),
                charge
            )
            .is_err()
        );

        let mut shared = plan;
        assert_ne!(
            grow_native_prefill(
                &mut shared,
                config,
                &dimensions,
                MAX_INDEXED_PREFILL_CHUNK_TOKENS,
                route_device,
                Some(CheckpointRoom {
                    cap: room.cap,
                    host: room.host
                }),
                |rows| Some((workspace(rows)?, extra(rows).host)),
            ),
            0
        );
        let rows = shared.prefill_chunk_tokens;
        assert_eq!(rows, 5632);
        let (geometry, charge) = checkpoint_at(config, context, KvFormat::Fp8, rows).unwrap();
        checkpoint_placement(
            geometry.rows,
            room.cap,
            LocationBytes {
                device: shared.device.slack,
                host: host_room,
            },
            extra(rows),
            charge,
        )
        .unwrap();
        eprintln!(
            "native device={device_free} route_device={route_device} context={context} unshared=6400 shared={rows} slack={} checkpoint_device={}",
            shared.device.slack - route_device,
            charge.device
        );
    }
}

#[test]
fn native_prefill_keeps_the_suffix_and_host_room_for_the_checkpoint() {
    let mut config = tiny_config();
    config.text.max_position_embeddings = 4609;
    config.attention.head_dim = 256;
    config.gdn.key_head_dim = 128;
    config.gdn.value_head_dim = 128;
    let dimensions = FlashModelConfig::from_flash(&config).unwrap();
    let mut base = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 8, RECORD);
    base.max_context_tokens = 4608;
    base.prefill_chunk_tokens = 4096;
    base.kv_format = KvFormat::Fp8;
    base.device.slack = GIB;
    let (_, wide_checkpoint) = checkpoint_at(&config, 4609, KvFormat::Fp8, 4608).unwrap();
    let wide_host = 2 * MIB + wide_checkpoint.host;
    for (context, host, expected) in [(4608, GIB, 4352), (4609, wide_host - 1, 4352), (4609, wide_host, 4608)] {
        let mut plan = base.clone();
        config.text.max_position_embeddings = context;
        plan.max_context_tokens = context as usize;
        let workspace = |rows| Some((MIB, if rows == 4608 { 2 * MIB } else { MIB }));
        assert_eq!(
            grow_native_prefill(&mut plan, &config, &dimensions, 4608, 0, None, workspace),
            MIB
        );
        assert_eq!(plan.prefill_chunk_tokens, 4608);
        let mut plan = base.clone();
        plan.max_context_tokens = context as usize;
        assert_eq!(
            grow_native_prefill(
                &mut plan,
                &config,
                &dimensions,
                4608,
                0,
                Some(CheckpointRoom { cap: GIB, host }),
                workspace
            ),
            MIB
        );
        assert_eq!(plan.prefill_chunk_tokens, expected);
    }
}

#[test]
fn optional_native_replay_yields_host_room_to_the_checkpoint() {
    let mut config = tiny_config();
    config.text.layer_types = vec![FlashLayerType::GatedDeltaNet; 40];
    config.text.max_position_embeddings = 8192;
    config.attention.head_dim = 256;
    config.gdn.key_head_dim = 128;
    config.gdn.value_head_dim = 128;
    let (geometry, checkpoint) = checkpoint_at(&config, 8192, KvFormat::Fp8, 4096).unwrap();
    let extra = LocationBytes { device: 0, host: MIB };
    let replay = replay_after_checkpoint(&config, GIB, GIB, extra.host, false, 1).host_bytes();
    assert!(replay > 0);
    let host = extra.host + replay;
    let charged = checkpoint_placement(
        geometry.rows,
        GIB,
        LocationBytes { device: GIB, host },
        extra,
        checkpoint,
    )
    .unwrap();
    assert_eq!(
        replay_after_checkpoint(&config, GIB, host, extra.host, false, 1).host_bytes(),
        replay
    );
    assert_eq!(
        replay_after_checkpoint(&config, GIB, host, charged.host, false, 1).host_bytes(),
        0
    );
    assert_eq!(
        replay_after_checkpoint(&config, GIB, host + checkpoint.host, charged.host, false, 1).host_bytes(),
        replay
    );
}

#[test]
fn automatic_compact_prefill_leaves_room_for_the_requested_checkpoint() {
    let mut config = tiny_config();
    config.text.max_position_embeddings = 8192;
    config.attention.head_dim = 256;
    config.gdn.key_head_dim = 128;
    config.gdn.value_head_dim = 128;
    let dimensions = FlashModelConfig::from_flash(&config).unwrap();
    let mut plan = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 0, RECORD);
    plan.max_context_tokens = 8192;
    plan.prefill_chunk_tokens = 4096;
    plan.kv_format = KvFormat::Fp8;
    plan.device.slack = GIB;

    use euhedral_inference_settings::{ByteSize, ModelSettings};

    let (_, charge) = checkpoint_at(&config, 8192, KvFormat::Fp8, 4352).unwrap();
    let (_, base_charge) = checkpoint_at(&config, 8192, KvFormat::Fp8, 4096).unwrap();
    let mut settings = Settings::with_model(ModelSettings::default());
    let budget = HostBudget::stated(GIB);
    for (enabled, stated, cap, host, expected) in [
        (false, None, charge.device, GIB, 4608),
        (true, None, charge.device, GIB, 4352),
        (true, Some(4608), charge.device, GIB, 4608),
        (true, Some(4352), charge.device, GIB, 4352),
        (true, None, base_charge.device - 1, GIB, 4096),
        (true, None, GIB, charge.host + MIB, 4352),
    ] {
        let mut candidate = plan.clone();
        settings.flash_prefix_single_tenant = enabled;
        settings.prefix_cache.size = ByteSize(cap);
        let checkpoint = CheckpointRoom::for_auto(
            &settings,
            &candidate,
            HostBudget {
                resident_bytes: host,
                ..budget
            },
            stated,
        );
        grow_compact_prefill(
            &mut candidate,
            &config,
            &dimensions,
            stated.unwrap_or(4608),
            checkpoint,
            |_| Some(MIB),
        );
        assert_eq!(candidate.prefill_chunk_tokens, expected);
        if enabled {
            let (geometry, charge) = checkpoint_at(&config, 8192, KvFormat::Fp8, expected).unwrap();
            let placed = checkpoint_placement(
                geometry.rows,
                cap,
                LocationBytes {
                    device: candidate.device.slack,
                    host,
                },
                LocationBytes {
                    device: DEVICE_AUX_BYTES,
                    host: MIB,
                },
                charge,
            );
            assert_eq!(placed.is_ok(), cap >= charge.device);
        }
    }
}

#[test]
fn a_checkpoint_fits_only_when_the_plan_covers_it_and_the_companion() {
    let charge = LocationBytes {
        device: 8192,
        host: 512,
    };
    let extra = LocationBytes {
        device: 4096,
        host: 128,
    };
    let total = LocationBytes {
        device: 12288,
        host: 640,
    };
    for rows in [2048, 4096, 7936] {
        let place = |cap, available| checkpoint_placement(rows, cap, available, extra, charge);
        assert_eq!(place(charge.device, total).unwrap(), total);
        for (cap, available, reason) in [
            (8191, total, "prefix-cache.size is 8191"),
            (8192, LocationBytes { device: 12287, ..total }, "8191 device"),
            (8192, LocationBytes { host: 639, ..total }, "511 host"),
        ] {
            let refusal = place(cap, available).unwrap_err().to_string();
            assert!(
                refusal.contains(&format!("{rows} rows")) && refusal.contains(reason),
                "{refusal}"
            );
        }
    }
}

#[test]
fn device_and_pageable_expert_claims_are_independent_in_either_order() {
    let mut plan = plan_with(ExpertStoreMode::RamCached, NgramMode::MappedFile, 2, RECORD);
    plan.host.expert_ram = 4 * RECORD;
    plan.host.expert_ram_slots = 4;
    plan.host.expert_staging_pinned = 2 * RECORD;
    let consumers = plan.consumers();
    assert_eq!(
        consumers.iter().filter(|c| c.pageable()).map(|c| c.bytes).sum::<u64>(),
        4 * RECORD
    );
    for device_first in [true, false] {
        let account = MemoryAccount::open(GIB);
        let mut reservation = account.admit_flash(&plan).unwrap();
        let device = 2 * RECORD;
        let host = 4 * RECORD;
        assert_eq!(reservation.admitted().device, device);
        assert_eq!(reservation.admitted().host, host + plan.host.pinned());
        assert_eq!(reservation.left(Consumer::ExpertCache), device);
        assert!(reservation.claim(Consumer::ExpertCache, device + 1).is_err());
        assert!(reservation.claim_expert_ram(host + 1).is_err());
        let pinned = reservation.claim(Consumer::ExpertStaging, plan.host.pinned()).unwrap();
        let (gpu, ram) = if device_first {
            (
                reservation.claim(Consumer::ExpertCache, device).unwrap(),
                reservation.claim_expert_ram(host).unwrap(),
            )
        } else {
            let ram = reservation.claim_expert_ram(host).unwrap();
            assert_eq!(reservation.left(Consumer::ExpertCache), device);
            (reservation.claim(Consumer::ExpertCache, device).unwrap(), ram)
        };
        assert_ne!(ram.location(), pinned.location());
        assert_ne!(ram.location(), gpu.location());
        assert!(reservation.claim_expert_ram(1).is_err());
        assert_eq!(reservation.left(Consumer::ExpertCache), 0);
        drop((reservation, pinned, gpu));
        assert_eq!(account.held(), LocationBytes { device: 0, host });
        drop(ram);
        assert!(account.close().is_clean());
    }
}

#[test]
fn a_full_chunk_and_a_short_tail_leave_room_for_retained_loans_and_readbacks() {
    let mut config = tiny_config();
    config.text.hidden_size = 2048;
    config.text.vocab_size = 248_320;
    config.moe.num_experts = 256;
    config.moe.experts_per_token = 8;
    config.ngram.size = 3;
    config.ngram.heads_per_ngram = 8;
    let full = NgramRows::fp8_gather_bytes(4096 * 16, 128).unwrap().0;
    let tail = NgramRows::fp8_gather_bytes(2048 * 16, 128).unwrap().0;
    assert_eq!((full, tail), (8 << 20, 8 << 19));
    let active = prefill_host_workspace(&config, 4096).unwrap();
    let mut plan = plan_with(ExpertStoreMode::FileBacked, NgramMode::MappedFile, 2, RECORD);
    plan.host.mapped = 970 * MIB;
    plan.host.expert_staging_pinned = 16 * RECORD_BYTES;
    for (context, tables) in [(32_768, 4096), (65_536, 4096), (65_537, 12288), (131_072, 12288)] {
        let workspace = host_workspace(&config, 4096, context).unwrap();
        let inventory = 17_547_264 + 496_648 + tables;
        assert_eq!(workspace, (inventory, inventory + active.1 - active.0));
        assert!(inventory >= active.0 + tail as u64 + 496_648 + tables);
        let pinned = plan.host.pinned() + inventory + 4 * MIB;
        let total = pinned + active.1 - active.0;
        let place = |pinnable_bytes, resident_bytes| {
            limits().ring(
                HostBudget {
                    pinnable_bytes,
                    resident_bytes,
                    source: BudgetSource::Explicit,
                },
                &plan,
                0,
                workspace,
            )
        };
        assert!(place(pinned - 1, total).is_err());
        assert!(place(pinned, total - 1).is_err());
        assert_eq!(place(pinned, total).unwrap().pinned_bytes(), 4 * MIB);
    }
}

#[test]
fn the_startup_summary_names_the_bank_capacity_and_the_admitted_host_tiers() {
    let mut plan = plan_with(ExpertStoreMode::RamCached, NgramMode::MappedFile, 2, RECORD);
    plan.expert_cache.total_experts = 10_240;
    plan.host.expert_ram_slots = 4;
    plan.host.expert_ram = 8192;
    let [device, host] = placement_summary(&plan, false, 1_100_000, 128_000);
    assert!(device.contains("native experts on the device in 2 slots"));
    assert!(host.contains("1100000 pinned bytes, 128000 pageable bytes, including 8192 bytes in 4 demand cache slots"));
    plan.expert_cache.slot_count = 0;
    plan.host.expert_ram_slots = 0;
    plan.host.expert_ram = 0;
    let [device, host] = placement_summary(&plan, true, 10_000, 256);
    assert!(device.contains("compact experts on the device in 10240 slots"));
    assert!(host.contains("10000 pinned bytes, 256 pageable bytes, including 0 bytes in 0 demand cache slots"));
}
