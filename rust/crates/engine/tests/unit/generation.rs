use super::*;

#[test]
fn requests_draft_with_mtp_only_when_the_plan_drafts_with_it_and_the_token_ids_are_there() {
    assert!(mtp_requests_draft(ArtifactSpeculation::Mtp, true));
    assert!(
        !mtp_requests_draft(ArtifactSpeculation::Mtp, false),
        "the ids are missing"
    );
    assert!(!mtp_requests_draft(ArtifactSpeculation::Dflash2, true));
    assert!(!mtp_requests_draft(ArtifactSpeculation::None, true));
}

#[test]
fn the_prefix_cache_needs_a_chunk_on_the_granule_and_the_fold() {
    let granule = u64::from(POSITION_GRANULE);
    assert_eq!(cache_off(8 * granule, 1), None);
    assert_eq!(cache_off(granule, 1), None);
    assert_eq!(cache_off(0, 1), Some(CacheOff::Chunk(0)));
    assert_eq!(cache_off(granule + 128, 1), Some(CacheOff::Chunk(granule + 128)));
    assert_eq!(cache_off(8 * granule, 0), Some(CacheOff::NoFold));
}

#[test]
fn no_request_begins_on_an_owner_once_the_engine_stops() {
    let closing = AtomicBool::new(false);
    let mut owner = 7;
    assert_eq!(unless_closing(&closing, Some(&mut owner)).copied(), Some(7));
    closing.store(true, Ordering::SeqCst);
    assert!(unless_closing(&closing, Some(&mut owner)).is_none());
    assert!(unless_closing::<i32>(&closing, None).is_none());
}
