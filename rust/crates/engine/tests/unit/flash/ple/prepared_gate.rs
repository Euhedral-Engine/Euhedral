use std::sync::Weak;

use super::*;
use crate::flash::release_handoff::after_release;
#[cfg(target_os = "linux")]
use std::io;

fn observer() -> (Arc<OnceLock<bool>>, GatherEnd) {
    let record = Arc::new(OnceLock::new());
    let target = Arc::clone(&record);
    (
        record,
        Box::new(move |result| assert!(target.set(result.is_ok()).is_ok())),
    )
}

fn offer(epoch: &Arc<()>) -> PreparedOffer {
    let mut rows = PleRows::new(vec![5, 6].into());
    rows.prepared = Some(Box::new(from_fn(|_| Arc::new(PartGate::new()))));
    PreparedOffer {
        epoch: Arc::clone(epoch),
        start: 7936,
        tokens: vec![7, 8].into(),
        cancel: CancelHandle::default(),
        committed: false,
        admitted: false,
        rows: Arc::new(rows),
    }
}

pub(in crate::flash) fn offer_with_cancel(cancel: CancelHandle) -> PreparedOffer {
    let mut item = offer(&Arc::new(()));
    item.cancel = cancel;
    item
}

pub(in crate::flash) fn publish_completed(publication: &Publication, context: [i32; 2]) {
    for part in 0..PARTS {
        publication.part_published(part, Some(context));
    }
}

pub(in crate::flash) fn successor_offer(
    span: SuccessorSpan<'_>,
    epoch: Arc<()>,
    cancel: CancelHandle,
) -> (PreparedOffer, Weak<PleRows>) {
    let mut item = offer(&epoch);
    item.start = span.start;
    item.tokens = span.tokens.into();
    item.cancel = cancel;
    let rows = Arc::get_mut(&mut item.rows).unwrap();
    rows.context = span.context.into();
    rows.publication.set(Arc::new(Publication::default())).unwrap();
    let lease = Arc::downgrade(&item.rows);
    (item, lease)
}

#[test]
fn completed_and_pending_parts_notify_one_graph_waiter_each() {
    let epoch = Arc::new(());
    let mut item = offer(&epoch);
    let producer = Arc::clone(&item.rows);
    let gates = producer.prepared.as_ref().unwrap();
    gates[0].settle(Ok(()));
    item.predecessor_committed();
    let consumer = item.admit(&epoch, 7936, &[5, 6], &[7, 8]).unwrap();
    assert!(Arc::ptr_eq(&producer, &consumer));
    let (fast, end) = observer();
    gates[0].subscribe(end).unwrap();
    assert_eq!(fast.get(), Some(&true));
    let (slow, end) = observer();
    gates[1].subscribe(end).unwrap();
    assert_eq!(slow.get(), None);
    gates[1].settle(Ok(()));
    assert_eq!(slow.get(), Some(&true));
    let (duplicate, end) = observer();
    assert!(gates[1].subscribe(end).is_err());
    gates[1].settle(Err("late error".into()));
    assert_eq!(duplicate.get(), None);
    assert!(item.admit(&epoch, 7936, &[5, 6], &[7, 8]).is_err());
}

#[test]
fn only_the_committed_successor_can_admit_an_existing_gather() {
    let epoch = Arc::new(());
    let old = Arc::new(());
    let mut item = offer(&epoch);
    assert!(item.admit(&epoch, 7936, &[5, 6], &[7, 8]).is_err());
    item.predecessor_committed();
    assert!(item.admit(&old, 7936, &[5, 6], &[7, 8]).is_err());
    assert!(item.admit(&epoch, 7937, &[5, 6], &[7, 8]).is_err());
    assert!(item.admit(&epoch, 7936, &[1, 6], &[7, 8]).is_err());
    assert!(item.admit(&epoch, 7936, &[5, 6], &[1, 8]).is_err());
    assert!(item.admit(&epoch, 7936, &[5, 6], &[7, 8]).is_ok());
}

#[test]
fn cancelling_or_failing_the_predecessor_keeps_accepted_ownership_until_drain() {
    let epoch = Arc::new(());
    let mut item = offer(&epoch);
    let pending = Arc::clone(&item.rows);
    item.predecessor_committed();
    item.cancel();
    assert!(item.admit(&epoch, 7936, &[5, 6], &[7, 8]).is_err());
    for gate in pending.prepared.as_ref().unwrap() {
        gate.settle(Err("cancelled".into()));
    }
    assert!(!item.drained());
    drop(pending);
    assert!(item.drained());
}

#[test]
fn the_host_charge_includes_extra_pin_classes_and_the_prepared_state() {
    let (pinned, total) = extra_host_charge().unwrap();
    assert_eq!(pinned, 16_777_216);
    assert!(total >= 58_425_344 + 7936 * size_of::<u32>() + size_of::<[PartGate; PARTS]>());
    println!("prepared pinned={pinned} total={total}");
}

#[test]
fn planner_refusal_spends_nothing_and_a_live_seat_holds_the_full_allowance() {
    use euhedral_inference_edrl::{
        FlashLayerType, Qwen4MoeStorage,
        tiny_flash::{TinyFlash, tiny_config},
    };
    use euhedral_inference_model::{
        flash_config::FlashModelConfig,
        residency::{
            budget::HostBudget,
            flash::{FlashMode, FlashPlanInputs, plan_flash},
        },
    };
    use euhedral_inference_settings::{KvFormat, MemorySettings};

    let mut config = tiny_config();
    config.qwen4_moe = Some(Qwen4MoeStorage {
        source_revision: "synthetic-fixture".into(),
        draft_bf16: true,
        activation_scale_bits: vec![[1.0f32.to_bits(); 2]; 2],
        ple_scale_bits: 1.0f32.to_bits(),
    });
    config.text.max_position_embeddings = 32768;
    config.attention.head_dim = 256;
    config.qsa.indexer_budget = 2048;
    config.qsa.compress_ratio = 4;
    config.qsa.head_dim = 128;
    config.qsa.num_heads = 4;
    config.gdn.key_head_dim = 128;
    config.gdn.value_head_dim = 128;
    config.hyper_connection.lowrank = 8;
    config.mtp.layer_types = vec![FlashLayerType::SparseAttention];
    let fixture = TinyFlash::new(config);
    let input = FlashPlanInputs {
        device_free: 32 << 30,
        host: HostBudget::stated(12 << 30),
        max_context_tokens: 32768,
        kv_format: KvFormat::Fp8,
        mode: FlashMode::TEXT,
    };
    let config = FlashModelConfig::from_flash(&fixture.config).unwrap();
    let plan = plan_flash(
        &config,
        &fixture.tensors,
        &fixture.banks,
        &MemorySettings::default(),
        input,
    )
    .unwrap();
    let reference = MemoryAccount::open(input.device_free);
    let baseline = reference.admit_flash(&plan).unwrap().admitted();
    assert!(reference.close().is_clean());

    let (pinned, total) = extra_host_charge().unwrap();
    for headroom in [None, Some((pinned - 1, total)), Some((pinned, total - 1))] {
        let ordinary = MemoryAccount::open(input.device_free);
        let (reservation, allowance) = Allowance::admit_optional(&ordinary, &plan, 0, 0, headroom).unwrap();
        assert!(allowance.is_none());
        assert_eq!(reservation.admitted().device, baseline.device);
        assert_eq!(reservation.admitted().host, baseline.host);
        drop(reservation);
        assert!(ordinary.close().is_clean());
    }
    let claim_refusal = MemoryAccount::open(input.device_free);
    let (ordinary, extra) =
        Allowance::admit_optional_using(&claim_refusal, &plan, 0, 0, Some((pinned, total)), |reservation, _| {
            assert_eq!(reservation.admitted().host, baseline.host + total as u64);
            assert_eq!(claim_refusal.held().host, baseline.host + total as u64);
            // Simulate an optional claim failure after planning, before returning to ordinary admission.
            assert!(
                reservation
                    .claim(Consumer::HostWeights, reservation.left(Consumer::HostWeights) + 1)
                    .is_err()
            );
            None
        })
        .unwrap();
    assert!(extra.is_none());
    assert_eq!(ordinary.admitted().device, baseline.device);
    assert_eq!(ordinary.admitted().host, baseline.host);
    assert_eq!(claim_refusal.held().host, baseline.host);
    drop(ordinary);
    assert!(claim_refusal.close().is_clean());

    let account = MemoryAccount::open(input.device_free);
    assert!(Allowance::admit_with_plan(&account, &plan, 0, 0, pinned - 1, total, Allowance::claim).is_none());
    assert!(Allowance::admit_with_plan(&account, &plan, 0, 0, pinned, total - 1, Allowance::claim).is_none());
    assert_eq!((account.held().host, account.held().device), (0, 0));
    let (reservation, allowance) = Allowance::admit_optional(&account, &plan, 0, 0, Some((pinned, total))).unwrap();
    let allowance = allowance.unwrap();
    assert_eq!(reservation.admitted().device, baseline.device);
    assert_eq!(reservation.admitted().host, baseline.host + total as u64);
    let epoch = Arc::new(());
    let mut first = offer(&epoch);
    Arc::get_mut(&mut first.rows).unwrap().prepared_seat = allowance.take();
    let pending_read = Arc::clone(&first.rows);
    assert!(!allowance.released_after_shutdown());
    first.predecessor_committed();
    let current = first.admit(&epoch, 7936, &[5, 6], &[7, 8]).unwrap();
    assert!(Arc::ptr_eq(&current, &pending_read));
    assert!(allowance.take().is_none());
    let accepted = AcceptedStart::after(Ok::<(), ()>(())).unwrap();
    first.accepted_as_current(&accepted);
    assert!(allowance.released_after_shutdown());
    drop(first);

    let mut second = offer(&epoch);
    Arc::get_mut(&mut second.rows).unwrap().prepared_seat = allowance.take();
    let canceled_read = Arc::clone(&second.rows);
    assert!(allowance.take().is_none());
    second.cancel();
    drop(second);
    assert!(allowance.take().is_none());
    assert!(!allowance.released_after_shutdown());
    drop(canceled_read);
    assert!(allowance.released_after_shutdown());
    drop((pending_read, current));
    let seat = allowance.take().unwrap();
    drop((allowance, reservation));
    assert_eq!(account.held().host, total as u64);
    drop(seat);
    assert!(account.close().is_clean());

    #[cfg(target_os = "linux")]
    for accepted in [false, true] {
        let account = MemoryAccount::open(input.device_free);
        let (reservation, allowance) =
            Allowance::admit_with_plan(&account, &plan, 0, 0, pinned, total, Allowance::claim).unwrap();
        let seat = allowance.take().unwrap();
        if accepted {
            seat.release_extra();
        }
        let unreturned = broken_burst_slot(Arc::clone(&seat));
        assert!(allowance.quarantined());
        assert!(!allowance.released_after_shutdown());
        assert!(allowance.take().is_none());
        drop((reservation, allowance, seat));
        assert_eq!(account.held().host, total as u64);
        drop(unreturned);
        assert!(account.close().is_clean());
    }
}

#[test]
fn pending_completion_releases_rows_before_the_independent_waiter_runs_inline() {
    let rows = Arc::new(PleRows::new(vec![0, 0].into()));
    let prior = Arc::downgrade(&rows);
    let gate = Arc::new(PartGate::new());
    let called = Arc::new(OnceLock::new());
    let observed = Arc::clone(&called);
    gate.subscribe(Box::new(move |result| {
        assert!(prior.upgrade().is_none());
        assert!(result.is_ok());
        assert!(observed.set(()).is_ok());
    }))
    .unwrap();
    after_release(rows, Ok(()), |result| gate.settle(result));
    assert!(called.get().is_some());
}

#[cfg(target_os = "linux")]
struct PaidLoan {
    bytes: Vec<u8>,
    seat: Arc<Seat>,
}

// SAFETY: the Vec owns stationary initialized bytes while borrowed by the checked burst slots.
#[cfg(target_os = "linux")]
unsafe impl euhedral_io::IoMemory for PaidLoan {
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.bytes.as_mut_ptr()
    }

    fn len(&self) -> usize {
        self.bytes.len()
    }
}

#[cfg(target_os = "linux")]
impl direct::GatherLoan for PaidLoan {
    fn quarantine(&self) {
        self.seat.quarantine();
    }
}

#[cfg(target_os = "linux")]
fn broken_burst_slot(seat: Arc<Seat>) -> direct::Slot<PaidLoan> {
    use euhedral_core::{generics::AbstractExecutor, impls::DefaultExecutor};
    use euhedral_io::IoDoneOwned;

    let read = Handoff::new();
    let pending = Arc::clone(&read);
    let result = Arc::new(OnceLock::new());
    let published = Arc::clone(&result);
    direct::burst::split(
        PaidLoan {
            bytes: vec![0; direct::WIDTH],
            seat,
        },
        vec![(0, 0)],
        vec![],
        vec![],
        CancelHandle::default(),
        move |_, _, slot, then| {
            pending.send((slot, then));
            Ok(())
        },
        Box::new(move |done| assert!(published.set(done.is_err()).is_ok())),
    )
    .unwrap();
    let (slot, then) = read.take().unwrap();
    DefaultExecutor::new().run(then(IoDoneOwned {
        buf: None,
        filled: 0,
        result: Err(io::Error::other("broken ring")),
    }));
    assert_eq!(result.get(), Some(&true));
    slot
}

#[test]
fn only_wide_prefill_parts_can_use_the_reserved_size_class() {
    for rows in [0, 1, 2, 3964, 4096, 4097, 7810, 7936, 7937] {
        let supported = supports_rows(rows);
        assert_eq!(supported, matches!(rows, 4097 | 7810 | 7936));
        if supported {
            let records_per_part = part_range(rows * 16, 0).len();
            assert_eq!(
                euhedral_inference_cuda::PinnedPool::class_bytes(records_per_part * direct::WIDTH),
                Some(2 << 20),
            );
        }
    }
}
