use super::*;

fn allocation() -> Allocation {
    Allocation::new(BTreeMap::from([
        ("text/layers/1/mlp/down".to_string(), QuantOption::Trellis3_5),
        ("text/layers/0/mlp/down".to_string(), QuantOption::Nvfp4),
        ("text/layers/0/mlp/gate_up".to_string(), QuantOption::Trellis2_5),
    ]))
}

#[test]
fn round_trips_with_sorted_keys() {
    let text = allocation().render();
    assert_eq!(Allocation::parse(&text).unwrap(), allocation());
    let at = |needle: &str| text.find(needle).unwrap();
    assert!(at("layers/0/mlp/down") < at("layers/0/mlp/gate_up"));
    assert!(at("layers/0/mlp/gate_up") < at("layers/1/mlp/down"));
    assert!(text.contains("\"trellis-3.5\""));
}

#[test]
fn the_file_layout_is_fixed() {
    assert_eq!(
        allocation().render(),
        "{\n  \"objects\" : {\n    \"text/layers/0/mlp/down\" : \"nvfp4\",\n    \"text/layers/0/mlp/gate_up\" : \"trellis-2.5\",\n    \"text/layers/1/mlp/down\" : \"trellis-3.5\"\n  }\n}\n"
    );
    assert_eq!(Allocation::default().render(), "{\n  \"objects\" : { }\n}\n");
}

#[test]
fn reads_the_documented_shape() {
    let read = Allocation::parse("{\"objects\": {\"text/layers/0/mlp/down\": \"trellis-3.0\"}}").unwrap();
    assert_eq!(
        read.choices(),
        &BTreeMap::from([("text/layers/0/mlp/down".to_string(), QuantOption::Trellis3_0)])
    );
}

#[test]
fn an_unknown_option_key_is_refused_naming_it_and_its_object() {
    let failure = Allocation::parse("{\"objects\": {\"text/layers/0/mlp/down\": \"trellis-9.9\"}}")
        .unwrap_err()
        .to_string();
    assert!(failure.contains("trellis-9.9"), "{failure}");
    assert!(failure.contains("text/layers/0/mlp/down"), "{failure}");
}

#[test]
fn a_file_without_the_objects_map_or_with_a_non_text_option_is_refused() {
    assert!(Allocation::parse("{}").is_err());
    assert!(Allocation::parse("{\"objects\": []}").is_err());
    let failure = Allocation::parse("{\"objects\": {\"a\": 3}}").unwrap_err().to_string();
    assert!(failure.contains("object a"), "{failure}");
    assert!(Allocation::parse("not json").is_err());
}

#[test]
fn option_keys_round_trip() {
    for option in QuantOption::ALL {
        assert_eq!(QuantOption::of(option.key()).unwrap(), option);
    }
    assert_eq!(QuantOption::Trellis2_5.key(), "trellis-2.5");
    assert!(QuantOption::of("fp8").unwrap_err().to_string().contains("nvfp4"));
}
