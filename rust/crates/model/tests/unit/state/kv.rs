use euhedral_inference_cuda::released::Released;

use super::*;

/// A cache of one layer that owns no device memory: its pages are the plan, and nothing is reserved yet.
fn cache(max_pages: u64) -> KvCache {
    KvCache {
        format: KvFormat::Bf16,
        plane_page_bytes: 0,
        max_pages,
        store: Arc::new(PageStore::default()),
        released: Arc::new(Released::new()),
        host: None,
        table_slots: 0,
        reserved: 0,
        reserved_before: 0,
        epoch: 0,
        submitted: 0,
        committed: 0,
    }
}

/// A cache that has `reserved` rows backed.
fn reserved(rows: u64) -> KvCache {
    let mut cache = cache(rows.div_ceil(PAGE_TOKENS).max(1));
    cache.reserved = rows;
    cache
}

#[test]
fn a_reservation_must_continue_the_submitted_frontier_with_at_least_one_row() {
    let mut cache = cache(4);
    assert!(matches!(
        cache.pages_to_reserve(1, 1),
        Err(KvError::NotContiguous { start: 1, submitted: 0 })
    ));
    assert!(matches!(
        cache.pages_to_reserve(0, 0),
        Err(KvError::NotContiguous { start: 0, submitted: 0 })
    ));
}

#[test]
fn a_reservation_counts_the_pages_it_needs_and_refuses_a_cache_longer_than_planned() {
    let mut cache = cache(2);
    assert_eq!(cache.pages_to_reserve(0, PAGE_TOKENS + 1).unwrap(), Some(2));
    assert!(matches!(
        cache.pages_to_reserve(0, 2 * PAGE_TOKENS + 1),
        Err(KvError::TooLong { required, planned }) if required == 2 * PAGE_TOKENS + 1 && planned == 2 * PAGE_TOKENS
    ));
}

#[test]
fn rows_already_reserved_need_no_pages_and_each_call_is_an_epoch() {
    let mut cache = reserved(PAGE_TOKENS);
    assert_eq!(cache.pages_to_reserve(0, PAGE_TOKENS).unwrap(), None);
    assert_eq!((cache.view().epoch(), cache.view().reserved()), (1, PAGE_TOKENS));
    assert!(cache.reserves(0, PAGE_TOKENS) && !cache.reserves(0, PAGE_TOKENS + 1));
}

#[test]
fn a_reservation_whose_end_overflows_is_refused_and_a_check_of_one_is_false() {
    let mut cache = cache(4);
    cache.submitted = u64::MAX;
    assert!(matches!(
        cache.pages_to_reserve(u64::MAX, 1),
        Err(KvError::RowsOverflow {
            start: u64::MAX,
            rows: 1
        })
    ));
    assert!(!cache.reserves(u64::MAX, 1));
    let mut cache = reserved(PAGE_TOKENS);
    cache.reserved_before = 0;
    assert!(cache.view().grew_for(u64::MAX, 1));
}

#[test]
fn a_view_says_whether_the_latest_reservation_grew_for_an_append() {
    let mut cache = reserved(2 * PAGE_TOKENS);
    cache.reserved_before = PAGE_TOKENS;
    let view = cache.view();
    assert!(view.grew_for(PAGE_TOKENS, 1));
    assert!(!view.grew_for(0, PAGE_TOKENS));
}

#[test]
fn an_append_stays_within_the_reserved_rows_and_has_a_row() {
    let mut cache = reserved(8);
    assert!(matches!(cache.appended(0), Err(KvError::Frontier { .. })));
    assert!(matches!(
        cache.appended(9),
        Err(KvError::Frontier { rows: 9, limit: 8, .. })
    ));
    assert!(matches!(cache.appended(u64::MAX), Err(KvError::Frontier { .. })));
    cache.appended(8).unwrap();
    assert_eq!((cache.submitted(), cache.committed()), (8, 0));
}

#[test]
fn a_commit_publishes_only_rows_that_were_appended() {
    let mut cache = reserved(8);
    cache.appended(8).unwrap();
    assert!(matches!(
        cache.commit(9),
        Err(KvError::Frontier { rows: 9, limit: 8, .. })
    ));
    assert!(matches!(cache.commit(u64::MAX), Err(KvError::Frontier { .. })));
    cache.commit(3).unwrap();
    assert_eq!((cache.submitted(), cache.committed()), (8, 3));
    cache.commit_submitted();
    assert_eq!(cache.committed(), 8);
}

#[test]
fn a_prefix_commit_drops_the_rest_of_the_submitted_rows() {
    let mut cache = reserved(8);
    cache.appended(8).unwrap();
    cache.commit_prefix(5).unwrap();
    assert_eq!((cache.submitted(), cache.committed()), (5, 5));
    cache.appended(3).unwrap();
    assert!(cache.commit_prefix(4).is_err());
    assert_eq!((cache.submitted(), cache.committed()), (8, 5));
}

#[test]
fn a_discard_drops_what_was_submitted_and_a_truncate_waits_for_the_append_to_end() {
    let mut cache = reserved(8);
    cache.appended(6).unwrap();
    assert!(matches!(cache.truncate(0), Err(KvError::AppendInFlight)));
    cache.discard();
    assert_eq!((cache.submitted(), cache.committed()), (0, 0));
    cache.appended(6).unwrap();
    cache.commit(6).unwrap();
    assert!(matches!(
        cache.truncate(7),
        Err(KvError::Frontier { rows: 7, limit: 6, .. })
    ));
    cache.truncate(2).unwrap();
    assert_eq!((cache.submitted(), cache.committed()), (2, 2));
}
