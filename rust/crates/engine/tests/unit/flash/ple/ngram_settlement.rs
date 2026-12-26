use super::*;

#[test]
fn a_discarded_row_completion_settles_a_gather_with_a_refused_row() {
    let held = Deferred::holding(shard_bytes(2, 100));
    let refusing = Arc::new(Deferred {
        bytes: shard_bytes(2, 200),
        refuse: true,
        ..Deferred::default()
    });
    let table = Arc::new(
        NgramRows::new(
            vec![Arc::clone(&held) as Arc<dyn ShardBytes>, refusing],
            2,
            4,
            32,
            vec![1.0, 1.0],
        )
        .unwrap(),
    );
    let told = Arc::new(Told::default());
    table.gather(&[0, 2, 1], 0..3, told.done()).unwrap();
    held.end(1, None);
    assert_eq!(told.count(), 0);

    let (offset, len, then) = held.pending.lock().unwrap().remove(0);
    drop(then(Ok(held.bytes[offset as usize..offset as usize + len].to_vec())));
    assert_eq!(told.count(), 1);
    let error = told.0.lock().unwrap().remove(0).unwrap_err().to_string();
    assert!(
        error.contains("row 1") && error.contains("the read was refused"),
        "{error}"
    );
}
