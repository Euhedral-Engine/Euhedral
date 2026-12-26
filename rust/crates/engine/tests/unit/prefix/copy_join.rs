use super::*;

#[test]
fn a_prefix_copy_waits_for_earlier_groups_when_its_last_submission_retires_first() {
    let rig = Rig::with(64, 1000);
    let source = Device::new(FORMAT, 1024);
    let captured = rig.capture(&source, &tokens(0, 600), rig.cache.root(), 512, None);
    let (order, concluded) = order();
    let copy = order.register();
    let behind = order.register();
    let (mut groups, admission) = rig.next_job().in_place(copy).split_for_admission();
    let publications = Arc::new(AtomicUsize::new(0));
    let told = Arc::clone(&publications);
    admission.started(Some(Arc::new(move |_| {
        told.fetch_add(1, Ordering::Relaxed);
    })));
    assert!(groups.len() > 2);
    behind.complete(Retirement::Copy);

    for group in groups.iter_mut().skip(1).rev() {
        group.finish(Ended::Done);
    }

    assert!(captured.lock().unwrap().is_none());
    assert_eq!(publications.load(Ordering::Acquire), 0);
    assert_eq!(concluded.load(Ordering::Acquire), 0);

    groups[0].finish(Ended::Failed("the first group failed".to_string()));
    assert_eq!(answer(&captured), rig.cache.root());
    assert_eq!(publications.load(Ordering::Acquire), 1);
    assert_eq!(concluded.load(Ordering::Acquire), 2);
    assert_eq!(rig.stats().failed, 1);
    assert_eq!(rig.stats().captures, 0);
}

#[test]
fn a_partially_refused_prefix_copy_waits_for_the_admitted_group_to_settle() {
    let rig = Rig::with(64, 1000);
    let source = Device::new(FORMAT, 1024);
    let captured = rig.capture(&source, &tokens(0, 600), rig.cache.root(), 512, None);
    let (order, concluded) = order();
    let copy = order.register();
    let behind = order.register();
    let (mut groups, admission) = rig.next_job().in_place(copy).split_for_admission();
    assert!(groups.len() > 2);
    behind.complete(Retirement::Copy);

    groups.truncate(1);
    drop(admission);
    assert!(captured.lock().unwrap().is_none());
    assert_eq!(concluded.load(Ordering::Acquire), 0);

    groups[0].finish(Ended::Done);
    assert_eq!(answer(&captured), rig.cache.root());
    assert_eq!(concluded.load(Ordering::Acquire), 1);
    assert_eq!(rig.stats().failed, 1);
    assert_eq!(rig.stats().captures, 0);
}

#[test]
fn splitting_a_prefix_group_again_keeps_its_original_cache_result() {
    let rig = Rig::with(64, 1000);
    let source = Device::new(FORMAT, 1024);
    let captured = rig.capture(&source, &tokens(0, 600), rig.cache.root(), 512, None);
    let mut groups = rig.next_job().split();
    assert!(groups.len() > 1);
    let first = groups.remove(0);
    let mut first_again = first.split();
    assert_eq!(first_again.len(), 1);

    for group in &mut groups {
        group.finish(Ended::Done);
    }
    assert!(captured.lock().unwrap().is_none());
    first_again[0].finish(Ended::Done);
    assert_ne!(answer(&captured), rig.cache.root());
    assert_eq!(rig.stats().captures, 1);
}
