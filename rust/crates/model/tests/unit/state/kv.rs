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

#[test]
fn a_failed_second_layer_growth_preserves_both_published_key_and_value_tables_for_retry() {
    use std::collections::BTreeMap;

    const PLANE: u64 = 0x100;
    fn address(raw: u64) -> DevicePtr {
        // SAFETY: The fake lane decodes these addresses without dereferencing them.
        unsafe { DevicePtr::from_raw(raw) }
    }
    fn key(layer: usize, page: u64) -> u64 {
        0x10000 + (layer as u64) * 0x1000 + page * 2 * PLANE
    }

    let mut cache = cache(4);
    let mut tables = Arc::new([DevicePtr::NULL; 2]);
    let mut device = BTreeMap::new();
    let mut pending = Vec::new();
    let reserve = |cache: &mut KvCache,
                   tables: &mut Arc<[DevicePtr; 2]>,
                   pending: &mut Vec<_>,
                   slots,
                   fail_layer: Option<usize>| {
        publish_reservation(
            tables,
            &mut cache.table_slots,
            &mut cache.reserved,
            slots,
            slots,
            |candidate| {
                for (layer, published) in candidate.iter_mut().enumerate() {
                    if fail_layer == Some(layer) {
                        return Err(KvError::AppendInFlight);
                    }
                    let target = address(0x20000 + slots * 0x100 + layer as u64 * 0x1000);
                    let mut bytes = vec![0; slots as usize * 16];
                    write_tables(&mut bytes, slots, slots, PLANE, |page| address(key(layer, page)));
                    pending.push((target, bytes));
                    *published = target;
                }
                Ok(())
            },
        )
    };
    let mut retire = |pending: &mut Vec<(DevicePtr, Vec<u8>)>| {
        for (target, bytes) in pending.drain(..) {
            for (index, entry) in bytes.as_chunks::<8>().0.iter().enumerate() {
                device.insert(target.get() + index as u64 * 8, u64::from_ne_bytes(*entry));
            }
        }
        device.clone()
    };
    let check = |cache: &KvCache, tables: &[DevicePtr; 2], contents: &BTreeMap<u64, u64>, slots: u64| {
        assert_eq!((cache.table_slots, cache.reserved()), (slots, slots * PAGE_TOKENS));
        for (layer, &base) in tables.iter().enumerate() {
            assert_eq!(base.get(), 0x20000 + slots * 0x100 + layer as u64 * 0x1000);
            let values = value_table_address(base, cache.table_slots);
            assert_eq!(values.get(), base.get() + slots * 8);
            for page in 0..slots {
                assert_eq!(contents[&(base.get() + page * 8)], key(layer, page));
                assert_eq!(contents[&(values.get() + page * 8)], key(layer, page) + PLANE);
            }
        }
    };

    reserve(&mut cache, &mut tables, &mut pending, 1, None).unwrap();
    let initial = retire(&mut pending);
    check(&cache, &tables, &initial, 1);
    cache.appended(PAGE_TOKENS).unwrap();
    cache.commit_submitted();

    assert_eq!(cache.pages_to_reserve(PAGE_TOKENS, 1).unwrap(), Some(2));
    assert!(reserve(&mut cache, &mut tables, &mut pending, 2, Some(1)).is_err());
    assert_eq!(pending.len(), 1);
    check(&cache, &tables, &initial, 1);

    // The first layer's failed attempt was uploaded before reset, but its new table never became visible.
    let after_failure = retire(&mut pending);
    cache.discard();
    cache.truncate(0).unwrap();
    assert_eq!(cache.pages_to_reserve(0, 1).unwrap(), None);
    check(&cache, &tables, &after_failure, 1);
    cache.appended(1).unwrap();
    cache.commit_submitted();

    assert_eq!(cache.pages_to_reserve(1, PAGE_TOKENS).unwrap(), Some(2));
    reserve(&mut cache, &mut tables, &mut pending, 2, None).unwrap();
    let after_retry = retire(&mut pending);
    check(&cache, &tables, &after_retry, 2);
}

#[test]
fn a_replaced_table_is_released_after_its_upload_and_last_reader_retire() {
    for upload_retires_first in [false, true] {
        let mut cache = cache(2);
        let table = Arc::new(SharedBuffer {
            buffer: None,
            released: Arc::clone(&cache.released),
        });
        let original = Arc::downgrade(&table);
        let mut upload = KvRetained {
            staging: Vec::new(),
            tables: vec![Arc::clone(&table)],
        };
        Arc::make_mut(&mut cache.store).layers.push(LayerPages {
            pages: Vec::new(),
            table: Some(table),
        });
        let reader = cache.view();
        publish_reservation(
            &mut cache.store,
            &mut cache.table_slots,
            &mut cache.reserved,
            2,
            2,
            |candidate| {
                candidate.layers[0].table = None;
                Ok(())
            },
        )
        .unwrap();

        upload.staging.clear();
        assert!(
            !upload.is_empty(),
            "staging alone does not release the upload destination"
        );
        if upload_retires_first {
            drop(upload);
            assert!(original.upgrade().is_some(), "the reader owns the replaced table");
            drop(reader);
        } else {
            drop(reader);
            assert!(original.upgrade().is_some(), "the upload owns the replaced table");
            drop(upload);
        }
        assert!(original.upgrade().is_none());
    }
}
