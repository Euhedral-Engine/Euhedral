use super::*;
use crate::error::{ApiError, Surface};
use crate::openai::ToolCall as ReplyToolCall;
use crate::wire::ToJson;

fn tool(parameters: Option<&str>) -> ToolDefinition {
    tool_definition("f", parameters)
}

fn tool_definition(name: &str, parameters: Option<&str>) -> ToolDefinition {
    ToolDefinition {
        name: name.to_string(),
        description: None,
        parameters: parameters.map(|text| JsonValue::parse(text).unwrap()),
    }
}

#[test]
fn an_excerpt_counts_utf16_units_and_cuts_after_eighty() {
    let quote = |text: &str| excerpt(text);
    assert_eq!(quote(&"a".repeat(80)), (format!("'{}'", "a".repeat(80)), None));
    assert_eq!(quote(&"a".repeat(81)), (format!("'{}...'", "a".repeat(80)), None));
    // 40 emoji are 80 units and fit; 50 emoji are 100 units and are cut after the 40th.
    assert_eq!(quote(&"😀".repeat(40)), (format!("'{}'", "😀".repeat(40)), None));
    assert_eq!(quote(&"😀".repeat(50)), (format!("'{}...'", "😀".repeat(40)), None));
    // A pair cut in half by the limit leaves its high surrogate alone, which is returned apart.
    assert_eq!(
        quote(&format!("a{}", "😀".repeat(50))),
        (format!("'a{}...'", "😀".repeat(39)), Some(0xd83d))
    );
    assert_eq!(quote("é"), ("'é'".to_owned(), None));
}

/// A parameter that is not of its declared type, with an emoji straddling the 80th unit of its value.
fn cut_pair_failure() -> MalformedToolCall {
    let schema = r#"{"type":"object","properties":{"n":{"type":"integer"}}}"#;
    let value = format!("{}{}", "a".repeat(79), "😀".repeat(5));
    arguments(schema, &["n", &value]).unwrap_err()
}

#[test]
fn the_excerpt_of_a_cut_pair_is_written_as_the_unpaired_surrogate() {
    let error = {
        let failure = cut_pair_failure();
        ApiError::invalid_tool_call_cut(&failure.message, failure.cut)
    };
    let body = String::from_utf8(error.body(Surface::OpenAi)).unwrap();
    assert!(
        body.contains(r#"'{}\uD83D...'"#.replace("{}", &"a".repeat(79)).as_str()),
        "{body}"
    );
    let body = String::from_utf8(error.body(Surface::Anthropic)).unwrap();
    assert!(body.contains("\\uD83D...'"), "{body}");
    // An excerpt that ends on a whole character has no escape.
    let schema = r#"{"type":"object","properties":{"n":{"type":"integer"}}}"#;
    let whole = arguments(schema, &["n", &"😀".repeat(50)]).unwrap_err();
    let body =
        String::from_utf8(ApiError::invalid_tool_call_cut(&whole.message, whole.cut).body(Surface::OpenAi)).unwrap();
    assert!(!body.contains("\\u"), "{body}");
}

#[test]
fn an_unpaired_surrogate_in_an_argument_is_written_as_its_escape() {
    let schema = r#"{"type":"object","properties":{"v":{}}}"#;
    let arguments = arguments(schema, &["v", r#"["\ud800x", "\ud83d\ude00", "\udc00", "\\ud800"]"#]).unwrap();
    assert_eq!(arguments, r#"{"v":["\uD800x","😀","\uDC00","\\ud800"]}"#, "{arguments}");
    // Written again as the string value it is in a reply, the escape stays an escape of the unit and the
    // text of an escape stays text.
    let call = ReplyToolCall::function("c", "f", arguments);
    assert_eq!(
        call.to_json_string(),
        r#"{"id":"c","type":"function","function":{"name":"f","arguments":"{\"v\":[\"\uD800x\",\"😀\",\"\uDC00\",\"\\\\ud800\"]}"}}"#
    );
}

#[test]
fn an_unpaired_surrogate_in_an_argument_key_is_written_as_its_escape() {
    let schema = r#"{"type":"object","properties":{"v":{}}}"#;
    let lone = arguments(schema, &["v", r#"{"\ud800":1}"#]).unwrap();
    assert_eq!(lone, r#"{"v":{"\uD800":1}}"#);
    let mixed = arguments(schema, &["v", r#"{"\ud83d\ude00":1,"\udc00":2}"#]).unwrap();
    assert_eq!(mixed, r#"{"v":{"😀":1,"\uDC00":2}}"#);
}

fn parser(parameters: Option<&str>, parallel: bool, requires_call: bool) -> ToolCallParser {
    ToolCallParser::new(vec![tool(parameters)], parallel, requires_call)
}

fn contents(events: &[ToolEvent]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| {
            if let ToolEvent::Content(text) = event {
                Some(text.as_str())
            } else {
                None
            }
        })
        .collect()
}

fn arguments_of(events: &[ToolEvent]) -> Vec<&str> {
    events
        .iter()
        .filter_map(|event| {
            if let ToolEvent::Call(call) = event {
                Some(call.arguments.as_str())
            } else {
                None
            }
        })
        .collect()
}

/// One call to `f` with the given parameters, parsed under `schema`; returns its arguments.
fn arguments(schema: &str, key_values: &[&str]) -> Result<String, MalformedToolCall> {
    let mut block = String::from("<tool_call>\n<function=f>\n");
    for pair in key_values.chunks(2) {
        block.push_str(&format!("<parameter={}>\n{}\n</parameter>\n", pair[0], pair[1]));
    }
    block.push_str("</function>\n</tool_call>");
    let mut parser = parser(Some(schema), true, false);
    let mut events = Vec::new();
    parser.accept(&block, &mut events)?;
    parser.finish(true, &mut events)?;
    assert!(contents(&events).is_empty());
    assert_eq!(events.len(), 1);
    Ok(arguments_of(&events)[0].to_string())
}

/// Each parameter value is read back the way the template wrote it: strings verbatim, other JSON as JSON.
#[test]
fn parameter_values_follow_the_declared_schema_types() {
    let schema = r#"{"type":"object","properties":{
              "s":{"type":"string"},
              "i":{"type":"integer"},
              "n":{"type":"number"},
              "b":{"type":"boolean"},
              "a":{"type":"array"},
              "o":{"type":"object"},
              "sn":{"type":["string","null"]},
              "e":{"enum":["1","2"]},
              "any":{"anyOf":[{"type":"integer"},{"type":"string"}]},
              "free":{}
            }}"#;
    assert_eq!(
        arguments(
            schema,
            &[
                "s",
                "42",
                "i",
                "42",
                "n",
                "3",
                "b",
                "false",
                "a",
                "[1, \"x\"]",
                "o",
                "{\"k\": null}",
                "sn",
                "null",
                "e",
                "1",
                "any",
                "forty",
                "free",
                "plain words"
            ]
        )
        .unwrap(),
        "{\"s\":\"42\",\"i\":42,\"n\":3,\"b\":false,\"a\":[1,\"x\"],\"o\":{\"k\":null},\"sn\":null,\"e\":\"1\",\"any\":\"forty\",\"free\":\"plain words\"}"
    );
    // A quoted value keeps its quotes: the template never JSON-encodes strings.
    assert_eq!(
        arguments(schema, &["sn", "\"quoted\"", "free", "\"q\""]).unwrap(),
        "{\"sn\":\"\\\"quoted\\\"\",\"free\":\"\\\"q\\\"\"}"
    );
    // Untyped values take the JSON reading when it parses.
    assert_eq!(arguments(schema, &["free", "[1, 2]"]).unwrap(), "{\"free\":[1,2]}");
    // Python literals for booleans read as booleans; anything else of the wrong type names the value.
    assert_eq!(arguments(schema, &["b", "True"]).unwrap(), "{\"b\":true}");
    assert_eq!(arguments(schema, &["b", " FALSE "]).unwrap(), "{\"b\":false}");
    let refused = arguments(schema, &["b", "yes"]).unwrap_err();
    assert_eq!(
        refused.message,
        "parameter b of f is not valid JSON of type [boolean]: 'yes'"
    );
}

#[test]
fn literal_closing_call_tag_inside_a_string_argument_does_not_end_the_call() {
    assert_eq!(
        arguments(
            r#"{"type":"object","properties":{"s":{"type":"string"}}}"#,
            &["s", "before </tool_call> after"]
        )
        .unwrap(),
        "{\"s\":\"before </tool_call> after\"}"
    );
}

#[test]
fn values_that_are_not_the_declared_type_are_malformed() {
    let schema = r#"{"type":"object","properties":{"i":{"type":"integer"},"b":{"type":"boolean"},
            "o":{"type":"object"},"n":{"type":"number"},"free":{}}}"#;
    let invalid: [[&str; 2]; 9] = [
        ["i", "3 4"],
        ["n", "1e400"],
        ["free", "[1e400]"],
        ["i", "3.5"],
        ["i", "\"3\""],
        ["i", ""],
        ["b", "yes"],
        ["o", "[1]"],
        ["o", "{\"k\": 1} trailing"],
    ];
    for pair in invalid {
        assert!(arguments(schema, &pair).is_err(), "{pair:?}");
    }
}

#[test]
fn a_required_choice_without_a_call_is_malformed_once_the_model_stops() {
    let mut parser = parser(None, true, true);
    let mut events = Vec::new();
    parser.accept("No call.", &mut events).unwrap();
    let error = parser.finish(true, &mut events).unwrap_err();
    assert_eq!(error.message, "the model did not make the required function call");
    let mut truncated = self::parser(None, true, true);
    let mut events = Vec::new();
    truncated.accept("No call.", &mut events).unwrap();
    truncated.finish(false, &mut events).unwrap();
    assert_eq!(contents(&events), ["No call."]);
}

#[test]
fn answer_text_streams_as_it_arrives_and_only_a_tag_prefix_is_held_back() {
    let mut parser = parser(None, true, false);
    let mut events = Vec::new();
    parser.accept("It is", &mut events).unwrap();
    parser.accept(" cold <tool", &mut events).unwrap();
    assert_eq!(contents(&events), ["It is", " cold"]);
    parser
        .accept("_call>\n<function=f>\n</function>\n</tool_call>", &mut events)
        .unwrap();
    parser.finish(true, &mut events).unwrap();
    assert_eq!(contents(&events), ["It is", " cold"]);
    assert_eq!(arguments_of(&events), ["{}"]);
}

#[test]
fn without_parallel_calls_text_after_the_first_call_is_discarded() {
    let mut parser = parser(None, false, false);
    let mut events = Vec::new();
    let call = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
    parser.accept(&format!("{call}\n{call} more"), &mut events).unwrap();
    parser.finish(true, &mut events).unwrap();
    assert_eq!(arguments_of(&events), ["{}"]);
    assert!(contents(&events).is_empty());
}

#[test]
fn malformed_blocks_say_why() {
    let cases = [
        (
            "<tool_call>\nnot a function\n</tool_call>",
            "a tool call has no <function=...> tag",
        ),
        (
            "<tool_call>\n<function=g>\n</function>\n</tool_call>",
            "the model called a function that was not offered: g",
        ),
        (
            "<tool_call>\n<function=f>\n</function> x </function>\n</tool_call>",
            "a tool call has text after </function>",
        ),
        (
            "<tool_call>\n<function=f>\ntext\n</function>\n</tool_call>",
            "a tool call for f has text outside its parameters",
        ),
        (
            "<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=a>\n2\n</parameter>\n</function>\n</tool_call>",
            "parameter a of f was repeated",
        ),
        (
            "<tool_call>\n<function=f>\n<parameter=z>\n1\n</parameter>\n</function>\n</tool_call>",
            "f has no parameter z",
        ),
        (
            "<tool_call>\n<function=f>\n</function>\n</tool_call>\ntrailing",
            "the model produced text after a tool call",
        ),
    ];
    let schema = r#"{"type":"object","properties":{"a":{}},"additionalProperties":false}"#;
    for (output, message) in cases {
        let mut parser = parser(Some(schema), true, false);
        let mut events = Vec::new();
        let result = parser.accept(output, &mut events);
        assert_eq!(result.unwrap_err().message, message, "{output}");
    }
    let required = r#"{"type":"object","properties":{"a":{}},"required":["a"]}"#;
    let mut parser = parser(Some(required), true, false);
    let error = parser
        .accept("<tool_call>\n<function=f>\n</function>\n</tool_call>", &mut Vec::new())
        .unwrap_err();
    assert_eq!(error.message, "required parameter a of f is missing");
}

#[test]
fn an_unfinished_call_is_malformed_after_a_stop_token_and_dropped_after_an_exhausted_budget() {
    let output = "<tool_call>\n<function=f>\n<parameter=n>\n";
    let mut stopped = parser(None, true, false);
    let mut events = Vec::new();
    stopped.accept(output, &mut events).unwrap();
    assert_eq!(
        stopped.finish(true, &mut events).unwrap_err().message,
        "generation ended inside a tool call"
    );
    let mut cut = parser(None, true, false);
    let mut events = Vec::new();
    cut.accept(output, &mut events).unwrap();
    cut.finish(false, &mut events).unwrap();
    assert!(events.is_empty());
}

#[test]
fn whitespace_before_a_call_is_not_content() {
    let mut parser = parser(None, true, false);
    let mut events = Vec::new();
    parser.accept(" \n<tool", &mut events).unwrap();
    parser
        .accept("_call>\n<function=f>\n</function>\n</tool_call>", &mut events)
        .unwrap();
    parser.finish(true, &mut events).unwrap();
    assert!(contents(&events).is_empty());
    assert_eq!(arguments_of(&events), ["{}"]);
}

#[test]
fn delimiter_looking_text_in_a_value_is_kept_except_the_closing_call_tag() {
    let schema = r#"{"type":"object","properties":{"s":{"type":"string"},"x":{"type":"integer"}},"required":["s"],"additionalProperties":false}"#;
    let dangerous = "before <parameter=x>\n2 </paramete\n</tool_call> after";
    let arguments = arguments(schema, &["s", dangerous, "x", "5"]).unwrap();
    let parsed = JsonValue::parse(&arguments).unwrap();
    assert_eq!(parsed.get("s"), Some(&JsonValue::String(dangerous.to_string())));
    assert_eq!(parsed.get("x"), Some(&JsonValue::Integer(JsonInteger::from(5_i128))));
}
