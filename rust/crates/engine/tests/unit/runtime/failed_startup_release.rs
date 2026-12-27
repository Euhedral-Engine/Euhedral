use super::*;

#[test]
fn the_runtime_owner_frees_retired_startup_memory_after_the_layers_drain() {
    let (host, tasks, ..) = host_and_tasks(|frame, _| drop(frame));
    let teardown = Teardown::with_cancel_bound(host, tasks, HANG);
    let gate = Arc::new(Gate {
        name: "cache",
        order: Arc::new(Mutex::new(Vec::new())),
        drained: Handoff::new(),
        forced: Handoff::new(),
        ended: Mutex::new(None),
    });
    teardown.hold_layers(vec![Arc::clone(&gate) as Arc<dyn Drains>]);
    let released = Handoff::new();
    let told = Arc::clone(&released);
    teardown.device_bytes.store(1024, Ordering::Release);
    teardown.defer_failed_startup_release(move || told.send(()));
    let owner = RuntimeOwner::over(Arc::clone(&teardown));
    let worker = thread::spawn(move || drop(owner));

    gate.drained.wait(HANG).expect("the runtime owner never began draining");
    assert!(!released.is_set());
    assert_eq!(teardown.device_bytes.load(Ordering::Acquire), 1024);

    gate.end();
    worker.join().expect("the runtime owner's shutdown panicked");
    assert!(released.is_set());
    assert_eq!(teardown.device_bytes.load(Ordering::Acquire), 0);
}
