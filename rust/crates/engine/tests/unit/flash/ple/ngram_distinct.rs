use super::*;

#[derive(Debug, Default)]
struct Issuance {
    next: AtomicUsize,
    requests: [OnceLock<(usize, u64)>; 3],
}

#[derive(Debug)]
struct RecordedShard {
    ordinal: usize,
    inner: Arc<dyn ShardBytes>,
    issuance: Arc<Issuance>,
}

impl ShardBytes for RecordedShard {
    fn size(&self) -> u64 {
        self.inner.size()
    }

    fn start(&self, offset: u64, len: usize, then: RowRead) -> Result<(), String> {
        let index = self.issuance.next.fetch_add(1, Ordering::Relaxed);
        self.issuance.requests[index].set((self.ordinal, offset)).unwrap();
        self.inner.start(offset, len, then)
    }
}

#[test]
fn duplicate_rows_share_reads_and_keep_output_order_and_shard_scales() {
    let first = Deferred::holding(shard_bytes(2, 10));
    let second = Deferred::holding(shard_bytes(2, 20));
    let issuance = Arc::new(Issuance::default());
    let recorded = |ordinal, inner| -> Arc<dyn ShardBytes> {
        Arc::new(RecordedShard {
            ordinal,
            inner,
            issuance: Arc::clone(&issuance),
        })
    };
    let table = Arc::new(
        NgramRows::new(
            vec![
                recorded(0, Arc::clone(&first) as Arc<dyn ShardBytes>),
                recorded(1, Arc::clone(&second) as Arc<dyn ShardBytes>),
            ],
            2,
            4,
            32,
            vec![0.5, 2.0],
        )
        .unwrap(),
    );
    let told = Arc::new(Told::default());
    let ids = [3, 0, 2, 0, 3, 2].repeat(12);
    table
        .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
        .unwrap();
    assert_eq!((first.pending(), second.pending()), (1, 2));
    let ordered_reads = issuance.requests.each_ref().map(|slot| *slot.get().unwrap());
    assert_eq!(ordered_reads, [(1, u64::from(table.row_bytes)), (0, 0), (1, 0)]);
    second.end(1, None);
    first.end(0, None);
    assert_eq!(told.count(), 0);
    second.end(0, None);
    assert_eq!(told.count(), 1);
    let expected: Vec<u8> = [
        (20, 1, 2.0),
        (10, 0, 0.5),
        (20, 0, 2.0),
        (10, 0, 0.5),
        (20, 1, 2.0),
        (20, 0, 2.0),
    ]
    .into_iter()
    .flat_map(|(base, row, scale)| record(base, row, scale))
    .collect();
    assert_eq!(told.0.lock().unwrap().remove(0).unwrap(), expected.repeat(12));
}

#[test]
fn a_failed_shared_read_names_its_first_output_and_waits_for_other_unique_reads() {
    let shard = Deferred::holding(shard_bytes(3, 10));
    let table = Arc::new(NgramRows::new(vec![Arc::clone(&shard) as Arc<dyn ShardBytes>], 3, 3, 32, vec![1.0]).unwrap());
    let told = Arc::new(Told::default());
    let ids = [0, 0, 1, 1, 2, 2].repeat(12);
    table
        .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
        .unwrap();
    assert_eq!(shard.pending(), 3);
    shard.end(1, Some("read failed"));
    // Dropping the completion frame also retires its own unique read.
    let (_, _, completion) = shard.pending.lock().unwrap().remove(1);
    drop(completion(Ok(vec![0; 20])));
    assert_eq!(told.count(), 0);
    shard.end(0, None);
    assert_eq!(told.count(), 1);
    let error = told.0.lock().unwrap().remove(0).unwrap_err().to_string();
    assert!(error.contains("row 2") && error.contains("read failed"), "{error}");
}

#[test]
fn a_refused_shared_read_settles_after_other_reads_and_invalid_ranges_issue_nothing() {
    let held = Deferred::holding(shard_bytes(2, 10));
    let refusing = Arc::new(Deferred {
        bytes: shard_bytes(2, 20),
        refuse: true,
        ..Deferred::default()
    });
    let table = Arc::new(
        NgramRows::new(
            vec![Arc::clone(&held) as Arc<dyn ShardBytes>, refusing],
            2,
            4,
            32,
            vec![0.5, 2.0],
        )
        .unwrap(),
    );
    let told = Arc::new(Told::default());
    assert!(
        table
            .gather_with_reads(&[0, 0, 4], 0..3, told.done(), GatherReads::Distinct)
            .is_err()
    );
    assert!(
        table
            .gather_with_reads(&[0, 0], 0..3, told.done(), GatherReads::Distinct)
            .is_err()
    );
    assert_eq!((told.count(), held.pending()), (0, 0));
    let ids = [0, 0, 2, 2].repeat(16);
    table
        .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
        .unwrap();
    assert_eq!((told.count(), held.pending()), (0, 1));
    held.end(0, None);
    assert_eq!(told.count(), 1);
    let error = told.0.lock().unwrap().remove(0).unwrap_err().to_string();
    assert!(error.contains("row 2") && error.contains("read was refused"), "{error}");
}

#[test]
fn a_dropped_shared_read_settles_without_publishing_partial_records() {
    let shard = Deferred::holding(vec![0x81; 256]);
    let table = Arc::new(NgramRows::fp8(vec![Arc::clone(&shard) as Arc<dyn ShardBytes>], 2, 2, 128, 1.0).unwrap());
    let told = Arc::new(Told::default());
    let ids = [1, 0, 1, 0].repeat(16);
    table
        .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
        .unwrap();
    assert_eq!(shard.pending(), 2);
    let (_, _, callback) = shard.pending.lock().unwrap().remove(0);
    drop(callback);
    assert_eq!(told.count(), 0);
    shard.end(0, None);
    assert_eq!(told.count(), 1);
    let error = told.0.lock().unwrap().remove(0).unwrap_err().to_string();
    assert!(error.contains("ended without its bytes"), "{error}");
}

#[test]
fn tiny_gathers_and_large_gathers_with_distinct_rows_keep_the_direct_output_path() {
    let shard = Deferred::holding(vec![0x81; 128 * 64]);
    let table = Arc::new(NgramRows::fp8(vec![Arc::clone(&shard) as Arc<dyn ShardBytes>], 64, 64, 128, 1.0).unwrap());
    for ids in [vec![1, 0, 1, 0], (0..64).rev().collect()] {
        let told = Arc::new(Told::default());
        table
            .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
            .unwrap();
        assert_eq!(shard.pending(), ids.len());
        while shard.pending() > 0 {
            let last = shard.pending() - 1;
            shard.end(last, None);
        }
        assert_eq!(told.count(), 1);
        assert_eq!(told.0.lock().unwrap().remove(0).unwrap(), vec![0x81; 128 * ids.len()]);
    }
}

#[test]
fn repeated_fp8_rows_publish_the_original_bytes_once_per_output() {
    let mut bytes = vec![0x81; 128];
    bytes.extend([0x7e; 128]);
    let shard = Deferred::holding(bytes);
    let table = Arc::new(NgramRows::fp8(vec![Arc::clone(&shard) as Arc<dyn ShardBytes>], 2, 2, 128, 0.5).unwrap());
    let told = Arc::new(Told::default());
    let ids = [1, 0, 1, 0].repeat(16);
    table
        .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
        .unwrap();
    assert_eq!(shard.pending(), 2);
    shard.end(1, None);
    assert_eq!(told.count(), 0);
    shard.end(0, None);
    assert_eq!(told.count(), 1);
    let expected = [vec![0x7e; 128], vec![0x81; 128]].concat().repeat(32);
    assert_eq!(told.0.lock().unwrap().remove(0).unwrap(), expected);
}

#[test]
fn fp8_gather_claim_covers_distinct_planning_and_retains_the_calibrated_row_budget() {
    let records = 7936 * 16;
    let index = size_of::<usize>();
    let ids = size_of::<u64>();
    let locations = size_of::<(usize, u64)>();
    let retained_read = index + size_of::<OnceLock<Vec<u8>>>() + size_of::<RowArrival>();

    let (pinned, calibrated) = NgramRows::fp8_gather_bytes(records, 128).unwrap();
    assert_eq!(pinned, 16 * 1024 * 1024);
    assert_eq!(calibrated, records * (256 + ids + locations + retained_read));

    let (_, thin) = NgramRows::fp8_gather_bytes(records, 1).unwrap();
    // Issuance dominates this width and includes the two index captures in every continuation.
    assert_eq!(thin, records * (ids + locations + 4 * index + retained_read + 1));
    assert!(NgramRows::fp8_gather_bytes(records, usize::MAX).is_none());
}

#[test]
fn synchronous_shared_reads_publish_once_after_all_unique_reads_return() {
    let mut bytes = vec![0x81; 128];
    bytes.extend([0x7e; 128]);
    let table = Arc::new(NgramRows::fp8(vec![Arc::new(MemoryShard(bytes))], 2, 2, 128, 0.5).unwrap());
    let told = Arc::new(Told::default());
    let ids = [1, 0, 1, 0].repeat(16);
    table
        .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
        .unwrap();

    assert_eq!(told.count(), 1);
    let expected = [vec![0x7e; 128], vec![0x81; 128]].concat().repeat(32);
    assert_eq!(told.0.lock().unwrap().remove(0).unwrap(), expected);
}

#[test]
fn a_discarded_completion_frame_fails_its_shared_row_after_other_reads_settle() {
    let shard = Deferred::holding(vec![0x81; 256]);
    let table = Arc::new(NgramRows::fp8(vec![Arc::clone(&shard) as Arc<dyn ShardBytes>], 2, 2, 128, 1.0).unwrap());
    let told = Arc::new(Told::default());
    let ids = [1, 0, 1, 0].repeat(16);
    table
        .gather_with_reads(&ids, 0..ids.len(), told.done(), GatherReads::Distinct)
        .unwrap();
    assert_eq!(shard.pending(), 2);
    let (_, _, completion) = shard.pending.lock().unwrap().remove(1);
    drop(completion(Ok(vec![0x81; 128])));
    assert_eq!(told.count(), 0);
    shard.end(0, None);
    assert_eq!(told.count(), 1);
    let error = told.0.lock().unwrap().remove(0).unwrap_err().to_string();
    assert!(
        error.contains("row 1") && error.contains("the read completion did not run"),
        "{error}"
    );
}
