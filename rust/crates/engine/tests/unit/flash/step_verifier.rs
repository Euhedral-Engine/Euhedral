use super::*;

#[test]
fn only_explicit_verification_selects_the_verifier_graph() {
    let buckets = Buckets::new(512, 256, 8).unwrap();
    assert_eq!(graph_index(&buckets, 1, false).unwrap(), GraphIndex::Ordinary(0));
    assert_eq!(graph_index(&buckets, 2, false).unwrap(), GraphIndex::Ordinary(1));
    assert_eq!(graph_index(&buckets, 2, true).unwrap(), GraphIndex::Verification);
    assert_eq!(graph_index(&buckets, 16, false).unwrap(), GraphIndex::Ordinary(1));
    assert_eq!(graph_index(&buckets, 17, false).unwrap(), GraphIndex::Ordinary(2));
    assert!(graph_index(&buckets, 1, true).is_err());
    assert!(graph_index(&buckets, 3, true).is_err());
}
