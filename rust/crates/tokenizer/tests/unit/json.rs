use super::*;

#[test]
fn documents_read_and_write_back_compactly() {
    let text = r#"{"b": [1, 2.5, "x\ny", null, true], "a": {"k": -0}, "b": 7}"#;
    let value = JsonValue::parse(text).unwrap();
    assert_eq!(value.to_compact_string(), r#"{"b":7,"a":{"k":0}}"#);
}

#[test]
fn a_repeated_key_is_refused_by_the_distinct_reading_only() {
    let repeated = r#"{"a": 1, "b": {"c": 1, "c": 2}}"#;
    assert!(JsonValue::parse(repeated).is_some());
    assert!(JsonValue::parse_distinct(repeated).is_none());
    assert!(JsonValue::parse_distinct(r#"{"a": {"c": 1}, "b": {"c": 2}}"#).is_some());
    assert!(JsonValue::parse_distinct(r#"{"a":1} x"#).is_none());
}

#[test]
fn distinct_lone_surrogate_keys_are_not_repeats() {
    let read = |text: &str| JsonValue::parse_distinct(text);
    assert!(read(r#"{"\ud800":1,"\ud801":2}"#).is_some());
    assert!(read(r#"{"\udc00":1,"\ud800":2}"#).is_some());
    assert!(read(r#"{"\ud800":1,"\ufffd":2}"#).is_some());
    assert!(read(r#"{"a\ud800":1,"a\ud801b":2}"#).is_some());
    assert!(read(r#"{"\ud800":1,"\ud800":2}"#).is_none());
    assert!(read(r#"{"\ud83d\ude00":1,"\ud83d\ude01":2}"#).is_some());
    assert!(read(r#"{"\ud83d\ude00":1,"\ud83d\ude00":2}"#).is_none());
}

#[test]
fn a_repeat_is_found_among_many_keys() {
    let keys = |count: usize, last: &str| {
        let members: Vec<String> = (0..count).map(|index| format!(r#""k{index}":{index}"#)).collect();
        format!("{{{},{last}}}", members.join(","))
    };
    for count in [LINEAR_KEY_LIMIT - 1, LINEAR_KEY_LIMIT, LINEAR_KEY_LIMIT + 1, 5000] {
        assert!(
            JsonValue::parse_distinct(&keys(count, r#""other":0"#)).is_some(),
            "{count}"
        );
        assert!(
            JsonValue::parse_distinct(&keys(count, r#""k0":0"#)).is_none(),
            "{count}"
        );
        let last = format!(r#""k{}":0"#, count - 1);
        assert!(JsonValue::parse_distinct(&keys(count, &last)).is_none(), "{count}");
    }
}

#[test]
fn invalid_documents_are_refused() {
    for text in [
        "",
        "3 4",
        "{\"k\": 1} x",
        "01",
        "1.",
        ".5",
        "+1",
        "[1,]",
        "{\"a\"}",
        "'a'",
        "NaN",
        "\"a\nb\"",
        "tru",
    ] {
        assert!(JsonValue::parse(text).is_none(), "{text:?}");
    }
}

#[test]
fn deep_nesting_is_refused_instead_of_overflowing_the_stack() {
    let text = format!("{}{}", "[".repeat(50_000), "]".repeat(50_000));
    assert!(JsonValue::parse(&text).is_none());
}

#[test]
fn floats_print_as_the_shortest_round_trip() {
    let cases = [
        (0.25, "0.25"),
        (3.0, "3.0"),
        (1.0e7, "1.0E7"),
        (9999999.5, "9999999.5"),
        (0.001, "0.001"),
        (0.0001, "1.0E-4"),
        (1.5e20, "1.5E20"),
        (-2.5e-7, "-2.5E-7"),
        (123456.789, "123456.789"),
        (0.0, "0.0"),
        (-0.0, "-0.0"),
    ];
    for (number, expected) in cases {
        assert_eq!(compact_float(number), expected);
    }
}

#[test]
fn floats_print_with_at_least_two_digits_and_the_nearest_when_one_would_do() {
    let ulps = |count: u64| f64::from_bits(count);
    let cases = [
        (ulps(1), "4.9E-324"),
        (ulps(2), "9.9E-324"),
        (ulps(3), "1.5E-323"),
        (ulps(4), "2.0E-323"),
        (ulps(5), "2.5E-323"),
        (ulps(20), "9.9E-323"),
        (ulps(1) * 2.0e0 * 5.0, "4.9E-323"),
        (f64::MIN_POSITIVE, "2.2250738585072014E-308"),
        (f64::MAX, "1.7976931348623157E308"),
        (-f64::MAX, "-1.7976931348623157E308"),
        // Exactly halfway between two decimals of the shortest length: the even one; and the power of two
        // whose lower neighbour is too far to read back.
        (f64::from_bits(4802600526882750880), "1.2240085416352812E13"),
        (f64::from_bits(4831847899628117434), "1.0615873392895272E15"),
        (2f64.powi(-24), "5.960464477539063E-8"),
        (1.0e23, "1.0E23"),
        (2.0e23, "2.0E23"),
        (1.0e22, "1.0E22"),
        (8.41e21, "8.41E21"),
        (1.0e-3, "0.001"),
        (9.999e-4, "9.999E-4"),
        (1.0e7, "1.0E7"),
        (9_999_999.0, "9999999.0"),
        (9_999_999.999, "9999999.999"),
        (100.0, "100.0"),
        (1.0, "1.0"),
        (-1.0e-3, "-0.001"),
        (0.0, "0.0"),
        (-0.0, "-0.0"),
    ];
    for (number, expected) in cases {
        assert_eq!(compact_float(number), expected, "{:e}", number);
        assert_eq!(JsonValue::Float(number).to_compact_string(), expected);
    }
    assert_eq!(JsonValue::parse("5e-324").unwrap().to_compact_string(), "4.9E-324");
    assert_eq!(JsonValue::parse("1e-323").unwrap().to_compact_string(), "9.9E-324");
    assert_eq!(
        JsonValue::parse("[100.0e0, 1E2]").unwrap().to_compact_string(),
        "[100.0,100.0]"
    );
}

#[test]
fn a_key_with_an_unpaired_surrogate_is_kept_as_its_units() {
    let kept = |text: &str| JsonValue::parse_keeping_unpaired(text).unwrap().to_compact_string();
    assert_eq!(kept(r#"{"\ud800":1}"#), r#"{"\uD800":1}"#);
    assert_eq!(
        kept(r#"{"\udc00":1,"a\ud800b":[{"\udbff":true}]}"#),
        r#"{"\uDC00":1,"a\uD800b":[{"\uDBFF":true}]}"#
    );
    // A pair stays one character, and an object without a lone key stays an ordinary object.
    assert_eq!(kept(r#"{"\ud83d\ude00":1}"#), r#"{"😀":1}"#);
    let plain = JsonValue::parse_keeping_unpaired(r#"{"\ud83d\ude00":1}"#).unwrap();
    assert!(matches!(plain, JsonValue::Object(_)));
    assert_eq!(
        plain.get("😀"),
        Some(&JsonValue::Integer(JsonInteger::parse("1").unwrap()))
    );
    // Mixed objects keep their other keys as they are.
    let mixed = JsonValue::parse_keeping_unpaired(r#"{"a":1,"\ud800":2,"😀":3}"#).unwrap();
    assert!(matches!(mixed, JsonValue::Utf16Object(_)));
    assert_eq!(mixed.type_name(), "object");
    assert_eq!(mixed.get("😀").map(JsonValue::param_text), Some("3".to_owned()));
    assert_eq!(mixed.get("a").map(JsonValue::param_text), Some("1".to_owned()));
    assert!(mixed.get("\u{fffd}").is_none());
    // Different lone units are different keys, and a literal U+FFFD is another; a repeat replaces in place.
    assert_eq!(
        kept(r#"{"\ud800":1,"\ud801":2,"\ufffd":3,"\ud800":4}"#),
        "{\"\\uD800\":4,\"\\uD801\":2,\"\u{fffd}\":3}"
    );
    // The writer's output reads back to the same value.
    let text = kept(r#"{"\ud800":{"\udc00":"\ud800"}}"#);
    assert_eq!(kept(&text), text);
    // The ordinary reading has no way to hold them.
    assert_eq!(
        JsonValue::parse(r#"{"\ud800":1}"#).unwrap().to_compact_string(),
        "{\"\u{fffd}\":1}"
    );
}

#[test]
fn a_wide_object_replaces_repeated_plain_keys_and_escapes_its_lone_key() {
    let kept = |text: &str| JsonValue::parse_keeping_unpaired(text).unwrap().to_compact_string();
    assert_eq!(kept(r#"{"a":1,"\ud800":2,"a":3}"#), r#"{"a":3,"\uD800":2}"#);
    // The quote and the control character in the key are escaped as in any key.
    assert_eq!(kept(r#"{"\"\ud800\n":1}"#), r#"{"\"\uD800\n":1}"#);
}

#[test]
fn unpaired_surrogates_are_kept_only_when_asked_for() {
    let text = r#"["\ud800x", "\ud83d\ude00", "\udc00", "\ud83d\ud83d", "plain"]"#;
    let kept = JsonValue::parse_keeping_unpaired(text).unwrap();
    assert_eq!(
        kept.to_compact_string(),
        r#"["\uD800x","😀","\uDC00","\uD83D\uD83D","plain"]"#
    );
    let JsonValue::Array(items) = &kept else {
        panic!("array")
    };
    assert_eq!(items[0], JsonValue::Utf16String(vec![0xd800, u16::from(b'x')]));
    assert_eq!(items[1], JsonValue::String("😀".to_owned()));
    assert_eq!(items[4], JsonValue::String("plain".to_owned()));
    // The ordinary reading has no way to hold them.
    let lossy = JsonValue::parse(text).unwrap();
    assert_eq!(
        lossy.to_compact_string(),
        "[\"\u{fffd}x\",\"😀\",\"\u{fffd}\",\"\u{fffd}\u{fffd}\",\"plain\"]"
    );
    // A genuine U+FFFD next to an unpaired unit stays a character.
    let mixed = JsonValue::parse_keeping_unpaired(r#""\ufffd\ud800\ufffd""#).unwrap();
    assert_eq!(mixed.to_compact_string(), "\"\u{fffd}\\uD800\u{fffd}\"");
    assert_eq!(mixed.type_name(), "string");
}

#[test]
fn the_text_of_compact_json_keeps_its_unpaired_escapes_as_escapes() {
    let value = |text: &str| JsonValue::from_compact_text(text).to_compact_string();
    assert_eq!(value(r#"{"a":"\uD800"}"#), r#""{\"a\":\"\uD800\"}""#);
    assert_eq!(value(r#"{"a":"\u001F\n"}"#), r#""{\"a\":\"\\u001F\\n\"}""#);
    // An escaped backslash before `uD800` is text, not an escape.
    assert_eq!(value(r#"{"a":"\\uD800"}"#), r#""{\"a\":\"\\\\uD800\"}""#);
    assert_eq!(value(r#"{"é":"\\\uDC00é"}"#), r#""{\"é\":\"\\\\\uDC00é\"}""#);
    assert_eq!(value("no escapes é😀"), "\"no escapes é😀\"");
    assert_eq!(value(r#"\u00e9 \uD83D"#), r#""\\u00e9 \uD83D""#);
}

#[test]
fn a_string_longer_than_the_limit_is_refused() {
    assert_eq!(MAX_STRING_UNITS, 100_000_000);
    let limited = |text: &str| JsonValue::read_limited(text, false, false, 10);
    assert!(limited(&format!("\"{}\"", "a".repeat(10))).is_some());
    assert!(limited(&format!("\"{}\"", "a".repeat(11))).is_none());
    // Units, not bytes: five two-unit characters are the limit exactly, and two-byte ones count once.
    assert!(limited(&format!("\"{}\"", "\u{1f600}".repeat(5))).is_some());
    assert!(limited(&format!("\"{}\"", "\u{1f600}".repeat(6))).is_none());
    assert!(limited(&format!("\"{}\"", "\u{e9}".repeat(10))).is_some());
    assert!(limited(&format!("\"{}\"", "\u{e9}".repeat(11))).is_none());
    // Escapes count by the unit they decode to.
    assert!(limited(&format!("\"{}\"", "\\u0041".repeat(10))).is_some());
    assert!(limited(&format!("\"{}\"", "\\u0041".repeat(11))).is_none());
}

#[test]
fn strings_escape_controls_in_capitals() {
    let value = JsonValue::String("a\u{1f}\"\\é\u{7f}".to_string());
    assert_eq!(value.to_compact_string(), "\"a\\u001F\\\"\\\\é\u{7f}\"");
}

#[test]
fn escapes_decode_including_surrogate_pairs() {
    let value = JsonValue::parse(r#""\u00e9\ud83d\ude00\ud800x""#).unwrap();
    assert_eq!(value, JsonValue::String("é😀\u{fffd}x".to_string()));
}

#[test]
fn huge_integers_keep_their_digits() {
    let value = JsonValue::parse("123456789012345678901234567890").unwrap();
    assert_eq!(value.to_compact_string(), "123456789012345678901234567890");
    assert!(matches!(JsonValue::parse("1e400"), Some(JsonValue::Float(number)) if number.is_infinite()));
}

#[test]
fn param_text_spells_values_as_the_wire_format_does() {
    let text = |json: &str| JsonValue::parse(json).expect("json").param_text();
    assert_eq!(text("1e400"), "Infinity");
    assert_eq!(text("-1e400"), "-Infinity");
    assert_eq!(text("-0"), "0");
    assert_eq!(text("-0.0"), "-0.0");
    assert_eq!(text("[-0, 1.5, null, true]"), "[0, 1.5, null, true]");
    assert_eq!(text(r#"{"a":"x","b":[1,{"c":2.0}]}"#), "{a=x, b=[1, {c=2.0}]}");
    assert_eq!(JsonValue::Float(f64::NAN).param_text(), "NaN");
    assert_eq!(JsonValue::Float(f64::NEG_INFINITY).param_text(), "-Infinity");
}

#[test]
fn python_floats_follow_repr() {
    let cases = [
        (1.0e-5, "1e-05"),
        (1.0e16, "1e+16"),
        (1.0e15, "1000000000000000.0"),
        (2.0, "2.0"),
        (0.0001, "0.0001"),
        (0.00001234, "1.234e-05"),
        (-1.5e300, "-1.5e+300"),
        (f64::NAN, "NaN"),
        (f64::NEG_INFINITY, "-Infinity"),
        (-0.0, "-0.0"),
    ];
    for (number, expected) in cases {
        assert_eq!(python_float(number), expected);
    }
}

#[test]
fn python_documents_use_python_separators_and_keep_non_ascii_text() {
    let value =
        JsonValue::parse(r#"{"a": [1, 2.50, "é\u0001\n"], "b": {"c": null, "d": true}, "e": {}, "f": []}"#).unwrap();
    assert_eq!(
        value.to_python_json(),
        "{\"a\": [1, 2.5, \"é\\u0001\\n\"], \"b\": {\"c\": null, \"d\": true}, \"e\": {}, \"f\": []}"
    );
}

#[test]
fn trailing_text_after_the_value_is_refused() {
    assert_eq!(JsonValue::parse("{} x"), None);
    assert_eq!(JsonValue::parse("1 2"), None);
    assert!(JsonValue::parse(" {\"a\":1} ").is_some());
}

fn nested(open: &str, close: &str, levels: usize) -> String {
    format!("{}{}", open.repeat(levels), close.repeat(levels))
}

#[test]
fn nesting_of_five_hundred_levels_is_read_and_one_more_is_refused() {
    assert!(JsonValue::parse(&nested("[", "]", 500)).is_some());
    assert!(JsonValue::parse(&nested("[", "]", 501)).is_none());
    let objects = |levels: usize| format!("{}1{}", "{\"a\":".repeat(levels), "}".repeat(levels));
    assert!(JsonValue::parse(&objects(500)).is_some());
    assert!(JsonValue::parse(&objects(501)).is_none());
    let mixed = format!("{}0{}", "[{\"a\":".repeat(250), "}]".repeat(250));
    assert!(JsonValue::parse(&mixed).is_some());
    let mixed = format!("[{}0{}]", "[{\"a\":".repeat(250), "}]".repeat(250));
    assert!(JsonValue::parse(&mixed).is_none());
}

#[test]
fn numbers_of_a_thousand_digits_are_read_and_one_more_is_refused() {
    let digits = |count: usize| "1".repeat(count);
    assert!(JsonValue::parse(&digits(1000)).is_some());
    assert!(JsonValue::parse(&digits(1001)).is_none());
    assert!(JsonValue::parse(&format!("-{}", digits(1000))).is_some());
    assert!(JsonValue::parse(&format!("-{}", digits(1001))).is_none());
    assert!(JsonValue::parse(&format!("{}.{}", digits(500), digits(500))).is_some());
    assert!(JsonValue::parse(&format!("{}.{}", digits(500), digits(501))).is_none());
    assert!(JsonValue::parse(&format!("-{}.{}", digits(500), digits(500))).is_some());
    assert!(JsonValue::parse(&format!("1.{}e-{}", digits(499), digits(500))).is_some());
    assert!(JsonValue::parse(&format!("1.{}e-{}", digits(499), digits(501))).is_none());
    assert!(JsonValue::parse(&format!("0.{}", digits(999))).is_some());
    assert!(JsonValue::parse(&format!("0.{}", digits(1000))).is_none());
}

#[test]
fn object_keys_of_fifty_thousand_characters_are_read_and_one_more_is_refused() {
    let object = |key: String| format!("{{\"{key}\":1}}");
    assert!(JsonValue::parse(&object("k".repeat(50_000))).is_some());
    assert!(JsonValue::parse(&object("k".repeat(50_001))).is_none());
    assert!(JsonValue::parse(&object("\u{e9}".repeat(50_000))).is_some());
    assert!(JsonValue::parse(&object("\u{e9}".repeat(50_001))).is_none());
    // Three bytes each, one unit each; an astral character is two units.
    assert!(JsonValue::parse(&object("\u{20ac}".repeat(50_000))).is_some());
    assert!(JsonValue::parse(&object("\u{1f600}".repeat(25_000))).is_some());
    assert!(JsonValue::parse(&object("\u{1f600}".repeat(25_001))).is_none());
    let long_value = format!("[\"{}\"]", "v".repeat(200_000));
    assert!(JsonValue::parse(&long_value).is_some());
}
