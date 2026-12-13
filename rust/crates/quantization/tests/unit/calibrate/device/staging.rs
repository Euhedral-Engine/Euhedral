use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

fn staging(capacity: usize) -> HeadStaging<Vec<u8>> {
    HeadStaging::holding(Some(vec![0; capacity]), capacity)
}

#[test]
fn the_buffer_is_the_size_of_the_largest_group_with_each_part_on_a_page() {
    let groups = vec![vec![10_000], vec![5000, 4096, 10], vec![]];
    // 5000 -> page 8192; 4096 starts at 8192, ends 12288; 10 starts at 12288.
    assert_eq!(capacity_of(&groups).unwrap(), 12_298);
    assert_eq!(capacity_of(&[]).unwrap(), 0);
    assert!(capacity_of(&[vec![usize::MAX, 1]]).is_err());
}

#[test]
fn a_lease_cuts_exact_disjoint_parts_in_order() {
    let staging = staging(12_298);
    let lease = staging.lease(&[5000, 4096, 10]).unwrap();
    assert_eq!(lease.part(0), Some((0, 5000)));
    assert_eq!(lease.part(1), Some((8192, 4096)));
    assert_eq!(lease.part(2), Some((12_288, 10)));
    assert_eq!(lease.part(3), None);
}

#[test]
fn a_group_larger_than_the_buffer_is_refused_and_takes_nothing() {
    let staging = staging(8192);
    assert!(staging.lease(&[8193]).is_err());
    assert!(staging.lease(&[4097, 4097]).is_err());
    assert!(staging.lease(&[8192]).is_ok(), "a refusal takes nothing");
}

#[test]
fn the_buffer_is_lent_to_one_group_at_a_time_and_comes_back_on_drop() {
    let staging = staging(4096);
    let lease = staging.lease(&[100]).unwrap();
    assert!(staging.lease(&[100]).is_err(), "a lent buffer is not lent again");
    drop(lease);
    assert!(staging.lease(&[100]).is_ok());
}

#[test]
fn a_buffer_a_read_still_holds_is_not_given_back() {
    let staging = staging(4096);
    let mut lease = staging.lease(&[100]).unwrap();
    let (.., held) = lease.claim(0).unwrap();
    drop(lease);
    assert!(
        staging.lease(&[100]).is_err(),
        "memory a read may still write is not lent"
    );
    drop(held);
}

#[test]
fn a_part_is_given_to_one_read_only() {
    let staging = staging(8192);
    let mut lease = staging.lease(&[10, 10]).unwrap();
    assert!(lease.claim(0).is_some());
    assert!(lease.claim(0).is_none(), "a second read of the same bytes is refused");
    assert!(lease.claim(1).is_some(), "another part is still free");
    assert!(lease.claim(2).is_none(), "there is no third part");
}

#[test]
fn the_host_reads_a_part_only_when_no_read_is_out() {
    let staging = staging(8192);
    let mut lease = staging.lease(&[10, 10]).unwrap();
    assert_eq!(lease.settled(1), Some((4096, 10)));
    let (.., read) = lease.claim(0).unwrap();
    assert_eq!(lease.settled(1), None, "a read of part 0 may still be writing");
    drop(read);
    assert_eq!(lease.settled(1), Some((4096, 10)));
    assert_eq!(lease.settled(2), None);
}

/// Records, in order, the first byte of each tensor name and the part it was given to, and ends each read at once
/// or fails the one named `fail`.
struct Fake {
    asked: [AtomicUsize; 4],
    count: AtomicUsize,
    fail: Option<&'static str>,
}

impl PartReader<Vec<u8>> for Fake {
    fn read(
        &self,
        name: &str,
        index: usize,
        mut lease: Lease<Vec<u8>>,
        then: Box<dyn FnOnce(Result<Lease<Vec<u8>>, CalibrateError>) + Send>,
    ) {
        let at = self.count.fetch_add(1, Ordering::Relaxed);
        self.asked[at].store(usize::from(name.as_bytes()[0]) * 10 + index, Ordering::Relaxed);
        assert!(lease.claim(index).is_some(), "each part is claimed once");
        then(if self.fail == Some(name) {
            Err(CalibrateError::Failed(name.to_owned()))
        } else {
            Ok(lease)
        });
    }
}

/// Reads `names` through a fake that fails `fail`; what it was asked to read as name byte times ten plus part, in
/// order, and whether the read ended well.
fn read_with(names: &[&str], fail: Option<&'static str>) -> (Vec<usize>, bool) {
    let staging = staging(3 * 4096);
    let lease = staging.lease(&[1, 1, 1][..names.len()]).unwrap();
    let fake = Arc::new(Fake {
        asked: Default::default(),
        count: AtomicUsize::new(0),
        fail,
    });
    let reader: Arc<dyn PartReader<Vec<u8>>> = Arc::clone(&fake) as _;
    let done = Arc::new(AtomicUsize::new(0));
    let ended = Arc::clone(&done);
    read_parts(
        reader,
        names.iter().map(|name| (*name).to_owned()).collect(),
        0,
        lease,
        Box::new(move |read| ended.store(if read.is_ok() { 1 } else { 2 }, Ordering::Relaxed)),
    );
    let count = fake.count.load(Ordering::Relaxed);
    let asked = fake.asked[..count]
        .iter()
        .map(|at| at.load(Ordering::Relaxed))
        .collect();
    (asked, done.load(Ordering::Relaxed) == 1)
}

#[test]
fn tensors_are_read_one_part_each_in_the_order_named() {
    let (asked, done) = read_with(&["a", "b", "c"], None);
    assert!(done);
    assert_eq!(asked, [970, 981, 992]);
}

#[test]
fn a_failed_read_stops_the_rest() {
    let (asked, done) = read_with(&["a", "b", "c"], Some("b"));
    assert!(!done);
    assert_eq!(asked, [970, 981], "c was never read");
}
