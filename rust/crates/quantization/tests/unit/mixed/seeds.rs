use super::*;

fn one(name: &str, option: QuantOption) -> Allocation {
    Allocation::new(BTreeMap::from([(name.to_string(), option)]))
}

#[test]
fn a_list_or_one_allocation_is_read() {
    let list =
        read_seeds("{\"allocations\": [{\"objects\": {\"text/layers/0/mlp/down\": \"nvfp4\"}}, {\"objects\": {}}]}")
            .unwrap();
    assert_eq!(
        list,
        vec![one("text/layers/0/mlp/down", QuantOption::Nvfp4), Allocation::default()]
    );
    let single = read_seeds("{\"objects\": {\"text/layers/1/mlp/down\": \"trellis-3.0\"}}").unwrap();
    assert_eq!(single, vec![one("text/layers/1/mlp/down", QuantOption::Trellis3_0)]);
}

#[test]
fn a_bad_allocation_is_refused_naming_its_object() {
    let failure = read_seeds("{\"allocations\": [{\"objects\": {\"x\": \"fp8\"}}]}")
        .unwrap_err()
        .to_string();
    assert!(failure.contains("object x") && failure.contains("fp8"), "{failure}");
    assert!(read_seeds("{\"allocations\": [{}]}").is_err());
    assert!(read_seeds("{\"allocations\": 3}").is_err());
}
