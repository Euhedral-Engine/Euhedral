use super::*;

#[test]
fn fp8_gather_preserves_raw_rows_across_shards_and_refuses_ids_outside_the_table() {
    let shards: Vec<Arc<dyn ShardBytes>> = vec![
        Arc::new(MemoryShard(vec![0x81; 256])),
        Arc::new(MemoryShard(vec![0x7e; 128])),
    ];
    let scale = 0.005_126_953;
    let table = Arc::new(NgramRows::fp8(shards, 2, 3, 128, scale).unwrap());
    assert_eq!(table.encoding(), NgramEncoding::Fp8 { scale });
    assert_eq!(table.record_bytes(), 128);
    let records = table.gather_in_memory(&[1, 2, 0], 0..3).unwrap();
    assert_eq!(records, [vec![0x81; 128], vec![0x7e; 128], vec![0x81; 128]].concat());
    assert!(
        table
            .gather_in_memory(&[3], 0..1)
            .unwrap_err()
            .to_string()
            .contains("row 3 of 3")
    );
}

#[test]
fn fp8_tables_refuse_short_shards_and_extents_that_overflow() {
    let short: Arc<dyn ShardBytes> = Arc::new(MemoryShard(vec![0; 127]));
    let error = NgramRows::fp8(vec![short], 1, 1, 128, 1.0).unwrap_err().to_string();
    assert!(error.contains("shard 0 holds 127 bytes"), "{error}");
    assert!(NgramRows::fp8_shard_bytes(0, u64::MAX, u64::MAX, 128).is_err());
    assert!(NgramRows::fp8_shard_bytes(u64::MAX, 2, 4, 128).is_err());
}

#[test]
fn owned_fp8_reads_keep_each_duplicate_at_its_ordered_destination() {
    let shards: Vec<Arc<dyn ShardBytes>> =
        vec![Arc::new(MemoryShard(vec![0; 256])), Arc::new(MemoryShard(vec![0; 256]))];
    let table = NgramRows::fp8(shards, 2, 4, 128, 1.0).unwrap();
    let plan = table.split_plan_identity(&[4, 3, 0, 3, 2], 1..5).unwrap();

    assert_eq!(plan.places, [(1, 128), (0, 0), (1, 128), (1, 0)]);
    assert!(plan.first.is_empty());
    assert!(plan.outputs.is_empty());
    assert!(matches!(
        table.split_plan_identity(&[4, 3, 0, 3, 2], 0..5),
        Err(message) if message.contains("row 4 of 4")
    ));
}
