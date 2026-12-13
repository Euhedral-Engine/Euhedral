use super::*;

#[test]
fn a_key_names_the_host_pages_of_the_cache_the_quantum_reads_only() {
    assert_eq!(keyed_host_pages(Some(KvSource::Base), 7, 3), [7, 0]);
    assert_eq!(
        keyed_host_pages(Some(KvSource::Mtp), 7, 3),
        [0, 3],
        "a draft is not re-keyed by the base cache"
    );
    assert_eq!(
        keyed_host_pages(Some(KvSource::Mtp), 8, 3),
        keyed_host_pages(Some(KvSource::Mtp), 7, 3)
    );
    assert_eq!(
        keyed_host_pages(Some(KvSource::Base), 7, 4),
        keyed_host_pages(Some(KvSource::Base), 7, 3)
    );
    assert_eq!(keyed_host_pages(None, 7, 3), [0, 0]);
}
