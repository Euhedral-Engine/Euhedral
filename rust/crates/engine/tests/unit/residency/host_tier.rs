use super::*;

#[test]
fn aging_preserves_a_tied_victim() {
    let rig = Rig::new();
    let (_, mut shards) = tier_over(&rig, 1, 1);
    let shard = &mut shards[0];
    let incumbent = id(0, 0);
    let candidate = id(0, 1);
    let slot = fill(shard, incumbent, true);
    for _ in 1..5 {
        assert_eq!(shard.plan_scan(incumbent).unwrap(), TierDirective::Hit { slot });
        shard.apply(TierSettle::Used(slot)).unwrap();
    }
    for _ in 0..5 {
        assert_eq!(shard.plan_scan(candidate).unwrap(), TierDirective::Bypass);
    }
    assert!(shard.is_ready(incumbent));
}

struct Immediate(Arc<FakePort>);

impl PartPort for Immediate {
    fn start(
        &self,
        offset: u64,
        direct: bool,
        memory: WritePart,
        then: Continuation<IoDoneOwned<WritePart>>,
    ) -> io::Result<()> {
        self.0.start(offset, direct, memory, then)?;
        self.0.release(0, Fault::None);
        Ok(())
    }

    fn has_direct(&self) -> bool {
        true
    }
}

#[test]
fn a_long_chain_of_immediate_reads_settles_once_at_completion_or_refusal() {
    let rig = Rig::new();
    let target = id(1, 0);
    let count = 10_240;
    for accepted in [count, count / 2] {
        let port = FakePort::new(&rig, true);
        port.refuse_from.store(accepted, Ordering::Release);
        let source = FileRecordSource::new(rig.layout(), Arc::new(Immediate(Arc::clone(&port))), 1).unwrap();
        let memory = arena(&rig, 1);
        let told = Arc::new(OnceLock::new());
        let sink = Arc::clone(&told);
        preload::preload(
            Arc::new(source),
            Arc::clone(&memory),
            vec![(target, 0); count],
            1,
            Box::new(move |result| sink.set(result).unwrap()),
        )
        .unwrap();
        assert!(!memory.is_leased(0));
        assert_eq!(slot_prefix(&memory, 0, PAGE as usize), rig.record(target));
        if accepted == count {
            assert_eq!(told.get(), Some(&Ok(PAGE * count as u64)));
            assert_eq!(port.starts().len(), count);
        } else {
            assert!(matches!(told.get(), Some(Err(ExpertError::Read { bank, expert: 0, .. })) if bank == "bank1"));
            assert_eq!(port.starts().len(), accepted + 1);
        }
    }
}

#[test]
fn a_full_capacity_cache_reads_failed_records_again_and_hits_only_after_a_successful_fill() {
    let rig = Rig::new();
    let layout = rig.layout();
    let port = FakePort::new(&rig, true);
    let (memory, mut shards) = RamTier::empty(Arc::clone(&layout), arena(&rig, layout.keys())).into_parts();
    let staging = arena(&rig, 4);
    let mut owner = Owner {
        shard: shards.remove(0),
        store: ExpertStore::new(source(&rig, &port, 2), Some(memory), Arc::clone(&staging)),
        port,
        staging,
    };
    let target = id(0, 0);
    let cancel = no_cancel();
    let directive = owner.shard.plan_decode(target).unwrap();
    assert!(matches!(directive, TierDirective::Fill { .. }));
    let probe = Arc::new(Probe::default());
    owner
        .store
        .begin(StoreLoad {
            id: target,
            directive,
            staging_slot: 0,
            cancel: Arc::clone(&cancel),
            done: probe.load_done(),
        })
        .unwrap();
    owner.port.release(0, Fault::None);
    owner.port.release(0, Fault::Os(5));
    assert!(matches!(owner.settle(&probe).settle, Some(TierSettle::Abandoned(_))));
    assert!(!owner.shard.is_ready(target));
    for key in 0..layout.keys() {
        let id = layout.id_of(key);
        let (directive, probe) = owner.load(id, 1, &cancel);
        assert!(matches!(directive, TierDirective::Fill { .. }));
        assert_eq!(owner.settle(&probe).outcome, ReadOutcome::Complete);
        assert_eq!(slot_prefix(&owner.staging, 1, rig.record(id).len()), rig.record(id));
    }
    let reads = owner.port.starts();
    for key in (0..layout.keys()).rev() {
        let id = layout.id_of(key);
        let (directive, probe) = owner.load(id, 2, &cancel);
        assert!(matches!(directive, TierDirective::Hit { .. }));
        assert_eq!(owner.settle(&probe).outcome, ReadOutcome::Complete);
        assert_eq!(slot_prefix(&owner.staging, 2, rig.record(id).len()), rig.record(id));
    }
    assert_eq!(owner.port.starts(), reads);
    assert_eq!(owner.shard.stats().ready, [4, 3, 1]);
    assert_eq!(owner.shard.stats().misses, [5, 3, 1]);
    assert_eq!(owner.shard.stats().hits, [4, 3, 1]);
    assert_eq!(owner.shard.stats().evictions, [0, 0, 0]);
    assert_eq!(owner.shard.pinned_slots(), 0);
    owner.shard.check_invariants();
}

#[test]
fn an_interrupted_preload_retires_the_other_reader_before_reporting_the_first_error() {
    let rig = Rig::new();
    let port = FakePort::new(&rig, true);
    let memory = arena(&rig, 3);
    let told = Arc::new(OnceLock::new());
    let sink = Arc::clone(&told);
    preload::preload(
        Arc::new(source(&rig, &port, 1)),
        Arc::clone(&memory),
        vec![(id(1, 0), 0), (id(1, 1), 1), (id(1, 2), 2)],
        2,
        Box::new(move |result| sink.set(result).unwrap()),
    )
    .unwrap();
    assert_eq!(port.held(), 2);
    let Held { memory: part, then, .. } = locked(&port.held).remove(0).unwrap();
    let len = part.len();
    drop(then(IoDoneOwned {
        buf: Some(part),
        result: Ok(len),
        filled: len,
    }));
    assert!(!memory.is_leased(0));
    assert!(memory.is_leased(1));
    assert!(told.get().is_none());
    port.release(0, Fault::None);
    assert!(!memory.is_leased(1));
    assert_eq!(port.starts().len(), 2);
    assert!(matches!(
        told.get(),
        Some(Err(ExpertError::Read {
            kind: io::ErrorKind::Interrupted,
            expert: 0,
            ..
        }))
    ));
}
