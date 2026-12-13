use super::*;

#[test]
fn doubles_are_written_as_the_files_have_always_had_them() {
    let cases = [
        (0.0, "0.0"),
        (1.0, "1.0"),
        (51.2, "51.2"),
        (0.001, "0.001"),
        (f64::from_bits(1), "4.9E-324"),
        (f64::from_bits(2), "9.9E-324"),
        (f64::from_bits(4), "2.0E-323"),
        (0.0001, "1.0E-4"),
        (0.00012345, "1.2345E-4"),
        (1234567.0, "1234567.0"),
        (12345678.0, "1.2345678E7"),
        (1e7, "1.0E7"),
        (100.0, "100.0"),
        (-2.5, "-2.5"),
        (0.1 + 0.2, "0.30000000000000004"),
        (9.999999e6, "9999999.0"),
    ];
    for (value, text) in cases {
        assert_eq!(double_text(value), text, "{value:e}");
    }
}

#[test]
fn empty_containers_and_nesting_follow_the_layout() {
    let node = Node::Object(vec![
        ("a".to_string(), Node::Object(Vec::new())),
        ("b".to_string(), Node::Array(Vec::new())),
        (
            "c".to_string(),
            Node::Array(vec![
                Node::Object(vec![("x".to_string(), Node::Int(1))]),
                Node::Object(vec![("x".to_string(), Node::Text("q\"".to_string()))]),
            ]),
        ),
    ]);
    assert_eq!(
        render(&node),
        "{\n  \"a\" : { },\n  \"b\" : [ ],\n  \"c\" : [ {\n    \"x\" : 1\n  }, {\n    \"x\" : \"q\\\"\"\n  } ]\n}\n"
    );
}
