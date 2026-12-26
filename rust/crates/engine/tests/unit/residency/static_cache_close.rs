use super::*;

#[test]
fn startup_cleanup_waits_for_the_last_copy_and_for_the_lease_release() {
    let rig = Rig::new(Settings::default());
    let (told, _) = rig.fetch(0);
    rig.port.release_all();
    rig.poll();
    rig.lane.run_offered();
    rig.poll();
    drop(told.lease());

    let calls = Arc::new(AtomicUsize::new(0));
    let notified = Arc::clone(&calls);
    rig.cache.close_then(move || {
        notified.fetch_add(1, Ordering::SeqCst);
    });
    rig.poll();
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    rig.lane.retire_all();
    rig.poll();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(rig.cache.stats().forced_leases, 0);
}
