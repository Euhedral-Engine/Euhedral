use super::*;
use crate::residency::expert_cache::owner::CloseCallback;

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
    rig.cache.close_then(move |confirmed| {
        assert!(confirmed);
        notified.fetch_add(1, Ordering::SeqCst);
    });
    rig.poll();
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    rig.lane.retire_all();
    rig.poll();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(rig.cache.stats().forced_leases, 0);
}

#[test]
fn a_late_startup_close_callback_reports_unconfirmed_cleanup_once() {
    let rig = Rig::new(Settings::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let notified = Arc::clone(&calls);
    let callback = CloseCallback::new();
    callback.send(Box::new(move |confirmed| {
        assert!(!confirmed);
        notified.fetch_add(1, Ordering::SeqCst);
    }));
    let closed = rig.cache.close();
    rig.poll();
    assert!(closed.is_set());

    // A close passed the open check, but the existing close finished before the offer.
    rig.cache.send_close(callback);
    rig.poll();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
