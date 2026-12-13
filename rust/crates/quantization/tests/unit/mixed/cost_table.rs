use euhedral_inference_edrl::{TensorDataType, WeightLayout};

use super::*;
use crate::mixed::space::tests::TinySources;

const SHAPE: Shape = Shape { input: 64, output: 64 };

fn key_of(option: QuantOption, rows: u32) -> Key {
    Key {
        shape: SHAPE,
        option,
        rows,
    }
}

fn table() -> CostTable {
    CostTable::new(
        BTreeMap::from([
            (key_of(QuantOption::Nvfp4, 512), 51.2),
            (key_of(QuantOption::Trellis3_0, 512), 102.4),
            (key_of(QuantOption::Nvfp4, 4), 3.0),
            (key_of(QuantOption::Trellis3_0, 4), 5.0),
        ]),
        0.0,
        BTreeMap::new(),
    )
}

fn two_on_nvfp4() -> Allocation {
    Allocation::new(BTreeMap::from([
        ("text/layers/0/mlp/down".to_string(), QuantOption::Nvfp4),
        ("text/layers/1/mlp/down".to_string(), QuantOption::Nvfp4),
    ]))
}

#[test]
fn a_known_table_and_allocation_give_exact_sums() {
    let sources = TinySources::new();
    let allocation = two_on_nvfp4();
    let prefill = table().prefill_micros_per_token(&sources, &allocation).unwrap();
    assert!((prefill - (2.0 * 51.2 / 512.0 + 2.0 * 102.4 / 512.0)).abs() < 1e-12);
    let verify = table().verify_micros(&sources, &allocation, 4).unwrap();
    assert!((verify - (2.0 * 3.0 + 2.0 * 5.0)).abs() < 1e-12);
}

#[test]
fn the_fixed_terms_are_added_once_and_leave_the_original_unchanged() {
    let sources = TinySources::new();
    let allocation = Allocation::default();
    let fixed = table().with_fixed(7.5, BTreeMap::from([(4, 11.0)]));
    let prefill = fixed.prefill_micros_per_token(&sources, &allocation).unwrap();
    assert!((prefill - (4.0 * 102.4 / 512.0 + 7.5)).abs() < 1e-12);
    assert!((fixed.verify_micros(&sources, &allocation, 4).unwrap() - (4.0 * 5.0 + 11.0)).abs() < 1e-12);
    assert!((table().verify_micros(&sources, &allocation, 4).unwrap() - 20.0).abs() < 1e-12);
}

#[test]
fn a_missing_entry_is_refused_naming_it() {
    let sources = TinySources::new();
    let failure = table()
        .verify_micros(&sources, &Allocation::default(), 3)
        .unwrap_err()
        .to_string();
    assert!(
        failure.contains("trellis-3.0") && failure.contains("64") && failure.contains('3'),
        "{failure}"
    );
}

#[test]
fn the_table_round_trips_through_its_file() {
    let fixed = table().with_fixed(7.5, BTreeMap::from([(4, 11.0), (1, 2.5)]));
    let read = CostTable::parse(&fixed.render()).unwrap();
    assert_eq!(read, fixed);
    assert_eq!(read.micros(key_of(QuantOption::Nvfp4, 512)).unwrap(), 51.2);
    assert_eq!(read.render(), fixed.render());
}

#[test]
fn a_table_with_values_json_has_no_number_for_reads_back() {
    let odd = CostTable::new(
        BTreeMap::from([
            (key_of(QuantOption::Nvfp4, 512), f64::INFINITY),
            (key_of(QuantOption::Trellis3_0, 512), f64::NEG_INFINITY),
            (key_of(QuantOption::Nvfp4, 4), f64::NAN),
        ]),
        f64::NAN,
        BTreeMap::from([(4, f64::INFINITY)]),
    );
    let text = odd.render();
    let read = CostTable::parse(&text).unwrap();
    assert_eq!(read.render(), text);
    assert_eq!(read.micros(key_of(QuantOption::Nvfp4, 512)).unwrap(), f64::INFINITY);
    assert_eq!(
        read.micros(key_of(QuantOption::Trellis3_0, 512)).unwrap(),
        f64::NEG_INFINITY
    );
    assert!(read.micros(key_of(QuantOption::Nvfp4, 4)).unwrap().is_nan());
}

#[test]
fn a_fixed_cost_that_is_not_a_number_is_refused() {
    let entries = r#""entries" : [ ]"#;
    for fixed in [
        r#""prefillMicrosPerToken" : "nan""#,
        r#""prefillMicrosPerToken" : true"#,
        r#""stepMicros" : { "4" : "nan" }"#,
    ] {
        let text = format!("{{ \"fixed\" : {{ {fixed} }}, {entries} }}");
        assert!(CostTable::parse(&text).is_err(), "{text}");
    }
    let fine =
        format!("{{ \"fixed\" : {{ \"prefillMicrosPerToken\" : 1.5, \"stepMicros\" : {{ \"4\" : 2 }} }}, {entries} }}");
    assert!(CostTable::parse(&fine).is_ok());
}

#[test]
fn the_file_lists_entries_by_features_option_and_rows() {
    let small = Shape { input: 8, output: 128 };
    let table = CostTable::new(
        BTreeMap::from([
            (key_of(QuantOption::Trellis3_0, 4), 5.0),
            (key_of(QuantOption::Nvfp4, 512), 0.0001),
            (
                Key {
                    shape: small,
                    option: QuantOption::Trellis4_0,
                    rows: 1,
                },
                1.0,
            ),
            (key_of(QuantOption::Nvfp4, 4), 3.0),
        ]),
        0.0,
        BTreeMap::new(),
    );
    assert_eq!(
        table.render(),
        "{\n  \"fixed\" : {\n    \"prefillMicrosPerToken\" : 0.0,\n    \"stepMicros\" : { }\n  },\n  \"entries\" : [ {\n    \"in\" : 8,\n    \"out\" : 128,\n    \"option\" : \"trellis-4.0\",\n    \"rows\" : 1,\n    \"micros\" : 1.0\n  }, {\n    \"in\" : 64,\n    \"out\" : 64,\n    \"option\" : \"nvfp4\",\n    \"rows\" : 4,\n    \"micros\" : 3.0\n  }, {\n    \"in\" : 64,\n    \"out\" : 64,\n    \"option\" : \"nvfp4\",\n    \"rows\" : 512,\n    \"micros\" : 1.0E-4\n  }, {\n    \"in\" : 64,\n    \"out\" : 64,\n    \"option\" : \"trellis-3.0\",\n    \"rows\" : 4,\n    \"micros\" : 5.0\n  } ]\n}\n"
    );
}

#[test]
fn a_file_without_entries_or_with_a_bad_entry_is_refused() {
    assert!(CostTable::parse("{}").is_err());
    assert!(
        CostTable::parse("{\"entries\": [{\"in\": 1, \"out\": 1, \"option\": \"fp8\", \"rows\": 1, \"micros\": 1}]}")
            .is_err()
    );
    assert!(
        CostTable::parse("{\"entries\": [{\"in\": 1, \"out\": 1, \"option\": \"nvfp4\", \"micros\": 1}]}").is_err()
    );
}

fn entry(shape: &[u64], format: WeightFormat, layout: WeightLayout) -> TensorEntry {
    TensorEntry::new(
        "t".to_string(),
        shape.to_vec(),
        TensorDataType::Bf16,
        format,
        layout,
        0,
        0,
    )
}

#[test]
fn features_come_from_the_stored_shape_of_each_format() {
    let trellis = entry(&[320, 1120, 56], WeightFormat::Trellis, WeightLayout::TrellisTile16V1);
    assert_eq!(
        shape_of(&trellis).unwrap(),
        Shape {
            input: 5120,
            output: 17920
        }
    );
    let rows = entry(&[17920, 5120], WeightFormat::Nvfp4, WeightLayout::RowSplitK128V1);
    assert_eq!(
        shape_of(&rows).unwrap(),
        Shape {
            input: 5120,
            output: 17920
        }
    );
    let flat = entry(&[5120], WeightFormat::Bf16, WeightLayout::ContiguousLeV1);
    assert!(shape_of(&flat).is_err());
}
