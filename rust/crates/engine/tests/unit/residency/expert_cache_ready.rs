use super::*;
use std::array;

fn claim(rig: &Rig, experts: &[u32], canceled: bool) -> Vec<Told> {
    let replies: Vec<_> = experts.iter().map(|_| Told::default()).collect();
    let requests = array::from_fn(|index| {
        let expert = *experts.get(index)?;
        let reply = replies[index].clone();
        let listener: Listener = Box::new(move |outcome| *locked(&reply.0) = Some(outcome));
        Some((id(expert), listener))
    });
    rig.cache.claim_ready(requests, Arc::new(AtomicBool::new(canceled)));
    rig.poll();
    replies
}

#[test]
fn ready_claims_leave_absent_experts_for_the_ordinary_fetch() {
    let rig = Rig::new(Settings::default());
    let resident = rig.lease(0);
    let replies = claim(&rig, &[0, 1, 2], false);
    let held = replies[0].lease();
    assert_eq!(held.device_address(), resident.device_address());
    for reply in &replies[1..] {
        assert!(matches!(reply.take(), Some(Outcome::NotReady)));
    }
    assert_eq!(rig.port.held(), 0);
    let stats = rig.cache.stats();
    assert_eq!((stats.misses, stats.hits, stats.transfers), (1, 1, 1));
    let (cold, _) = rig.fetch(1);
    assert_eq!(rig.port.held(), 1);
    rig.settle();
    assert_eq!(cold.lease().id(), id(1));
}

#[test]
fn a_ready_claim_only_joins_a_copy_after_it_has_a_marker() {
    let rig = Rig::new(Settings::default());
    let (loading, _) = rig.fetch(0);
    let replies = claim(&rig, &[0, 1], false);
    assert!(
        replies
            .iter()
            .all(|reply| matches!(reply.take(), Some(Outcome::NotReady)))
    );
    assert_eq!(rig.port.held(), 1);
    rig.port.release_all();
    rig.poll();
    rig.lane.run_offered();
    rig.poll();
    let replies = claim(&rig, &[0, 1], false);
    let lease = replies[0].lease();
    assert!(lease.ready().is_some());
    assert_eq!(lease.device_address(), loading.lease().device_address());
    assert!(matches!(replies[1].take(), Some(Outcome::NotReady)));
    rig.settle();
}

#[test]
fn a_canceled_packet_acquires_no_leases_or_misses() {
    let rig = Rig::new(Settings::default());
    let resident = rig.lease(0);
    let replies = claim(&rig, &[0, 1], true);
    assert!(replies.iter().all(Told::cancelled));
    assert_eq!(rig.port.held(), 0);
    let stats = rig.cache.stats();
    assert_eq!((stats.misses, stats.hits, stats.transfers), (1, 0, 1));
    drop(resident);
}
