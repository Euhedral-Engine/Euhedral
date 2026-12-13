use super::*;
use crate::json::JsonInteger;
use std::fmt::Debug;

fn json(text: &str) -> JsonValue {
    JsonValue::parse(text).expect("valid json")
}

/// Each case: a JSON value, and `Some(expected)` when it reads, `None` when it is unparsable. An expected
/// `Ok(None)` is `Some(None)`.
fn table<T: PartialEq + Debug>(
    read: fn(&JsonValue) -> Result<Option<T>, ApiError>,
    cases: Vec<(&str, Option<Option<T>>)>,
) {
    for (input, expected) in cases {
        let outcome = read(&json(input)).ok();
        assert_eq!(outcome, expected, "input {input}");
    }
}

#[test]
fn integers() {
    table(
        integer,
        vec![
            ("5", Some(Some(5))),
            ("-5", Some(Some(-5))),
            ("5.0", Some(Some(5))),
            ("5.7", Some(Some(5))),
            ("-5.7", Some(Some(-5))),
            ("\"5\"", Some(Some(5))),
            ("\" 5 \"", Some(Some(5))),
            ("\"+5\"", Some(Some(5))),
            ("\"-5\"", Some(Some(-5))),
            ("\"\"", Some(None)),
            ("\"  \"", Some(None)),
            ("\"null\"", Some(None)),
            ("null", Some(None)),
            ("2147483647", Some(Some(i32::MAX))),
            ("2147483648", None),
            ("\"2147483648\"", None),
            ("1e10", None),
            ("1e400", None),
            ("99999999999999999999", None),
            ("\"5.0\"", None),
            ("\"five\"", None),
            ("\"Null\"", None),
            ("true", None),
            ("[5]", None),
            ("{}", None),
        ],
    );
}

#[test]
fn longs() {
    table(
        long,
        vec![
            ("123456789012", Some(Some(123_456_789_012))),
            ("9223372036854775807", Some(Some(i64::MAX))),
            ("9223372036854775808", None),
            ("1.5e3", Some(Some(1500))),
            ("1e19", None),
            ("\" 42 \"", Some(Some(42))),
            ("\"\"", Some(None)),
            ("false", None),
        ],
    );
}

#[test]
fn doubles() {
    table(
        double,
        vec![
            ("0.7", Some(Some(0.7))),
            ("2", Some(Some(2.0))),
            ("\" 0.7 \"", Some(Some(0.7))),
            ("\"1e-3\"", Some(Some(0.001))),
            ("\"2.5f\"", Some(Some(2.5))),
            ("\"7\"", Some(Some(7.0))),
            ("1e400", Some(Some(f64::INFINITY))),
            ("\"Infinity\"", Some(Some(f64::INFINITY))),
            ("\"-INF\"", Some(Some(f64::NEG_INFINITY))),
            ("\"\"", Some(None)),
            ("\"null\"", Some(None)),
            ("null", Some(None)),
            ("\"inf\"", None),
            ("\"nan\"", None),
            ("\"0x10\"", None),
            ("\"abc\"", None),
            ("true", None),
            ("[1.0]", None),
        ],
    );
    let huge = JsonValue::Integer(JsonInteger::parse("123456789012345678901234567890").expect("digits"));
    assert_eq!(double(&huge).ok().flatten(), Some(1.2345678901234568e29));
    assert!(double(&json("\"NaN\"")).ok().flatten().is_some_and(f64::is_nan));
}

#[test]
fn booleans() {
    table(
        boolean,
        vec![
            ("true", Some(Some(true))),
            ("false", Some(Some(false))),
            ("1", Some(Some(true))),
            ("0", Some(Some(false))),
            ("7", Some(Some(true))),
            ("-0", Some(Some(false))),
            ("\"true\"", Some(Some(true))),
            ("\"True\"", Some(Some(true))),
            ("\"TRUE\"", Some(Some(true))),
            ("\" false \"", Some(Some(false))),
            ("\"False\"", Some(Some(false))),
            ("\"FALSE\"", Some(Some(false))),
            ("\"\"", Some(None)),
            ("\"null\"", Some(None)),
            ("null", Some(None)),
            ("\"tRUE\"", None),
            ("\"yes\"", None),
            ("\"1\"", None),
            ("1.0", None),
            ("0.0", None),
            ("[true]", None),
        ],
    );
}

#[test]
fn strings() {
    table(
        string,
        vec![
            ("\"m\"", Some(Some("m".to_owned()))),
            ("\"\"", Some(Some(String::new()))),
            ("\"null\"", Some(Some("null".to_owned()))),
            ("123", Some(Some("123".to_owned()))),
            ("true", Some(Some("true".to_owned()))),
            ("2.5", Some(Some("2.5".to_owned()))),
            ("null", Some(None)),
            ("[]", None),
            ("{}", None),
        ],
    );
}

#[test]
fn arrays() {
    assert_eq!(
        array(&json("[1,\"a\"]")).ok().flatten().map(|items| items.len()),
        Some(2)
    );
    assert_eq!(array(&json("null")).ok(), Some(None));
    assert!(array(&json("1")).is_err());
    assert!(array(&json("\"a\"")).is_err());
    assert!(array(&json("{}")).is_err());
}
