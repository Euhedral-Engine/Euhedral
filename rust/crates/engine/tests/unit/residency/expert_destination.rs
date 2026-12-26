use super::*;

#[test]
fn a_destination_of_an_uncertain_expert_copy_is_reused_only_after_proven_retirement() {
    let rig = Rig::new(Settings {
        device_slots: 1,
        staging_slots: 2,
        ..Settings::default()
    });
    locked(&rig.lane.state).uncertain = 1;
    let (first, _) = rig.fetch(0);
    rig.port.release_all();
    rig.poll();
    rig.lane.run_offered();
    rig.poll();
    assert!(matches!(first.failure(), CacheError::Transfer { .. }));
    assert!(!rig.cache.writes_retired());
    let address = locked(&rig.lane.state).submitted[0].device;

    let (next, _) = rig.fetch(1);
    assert!(!next.is_told());
    assert_eq!(
        rig.port.held(),
        0,
        "a different staging slot exists but the device slot is still held"
    );
    assert_eq!(rig.lane.submitted(), 1);

    rig.lane.retire_all();
    rig.poll();
    assert!(rig.cache.writes_retired());
    assert!(rig.port.held() > 0, "confirmed retirement released the device slot");
    rig.settle();
    drop(next.lease());
    assert_eq!(locked(&rig.lane.state).submitted[1].device, address);
    assert!(rig.cache.writes_retired());
}

#[test]
fn a_lost_destination_closes_the_cache_but_cannot_authorize_freeing_its_backing() {
    let rig = Rig::new(Settings {
        device_slots: 1,
        staging_slots: 2,
        ..Settings::default()
    });
    {
        let mut lane = locked(&rig.lane.state);
        lane.uncertain = 1;
        lane.mark_refuse = true;
    }
    let (first, _) = rig.fetch(0);
    rig.port.release_all();
    rig.poll();
    rig.lane.run_offered();
    rig.poll();
    assert!(matches!(first.failure(), CacheError::Transfer { .. }));

    let (next, _) = rig.fetch(1);
    assert_eq!(next.failure(), CacheError::DeviceSlotsLost { lost: 1 });
    assert_eq!(rig.port.held(), 0);
    assert_eq!(rig.lane.submitted(), 1);

    let closed = rig.cache.close();
    rig.poll();
    closed.wait(HANG).expect("a lost copy never settled the cache's close");
    assert!(!rig.cache.writes_retired());
}

#[test]
fn a_lost_tier_fill_releases_staging_for_the_next_miss() {
    for completed in [false, true] {
        let rig = Rig::new(Settings {
            device_slots: 1,
            staging_slots: 1,
            tier_slots: Some(2),
            ..Settings::default()
        });
        let (lost, _) = rig.fetch(0);
        let Held { memory, then, .. } = locked(&rig.port.held).pop_front().expect("the tier fill read started");
        forget(memory);
        if completed {
            run(then(IoDoneOwned {
                buf: None,
                result: Err(io::Error::other("the ring lost the tier destination")),
                filled: 0,
            }));
        } else {
            drop(then);
        }
        rig.poll();
        assert!(matches!(lost.failure(), CacheError::Transfer { .. }));

        let (next, _) = rig.fetch(1);
        assert!(
            rig.port.held() > 0,
            "a failed tier fill did not take the only staging slot"
        );
        rig.settle();
        assert_eq!(next.lease().id(), id(1));
    }
}
