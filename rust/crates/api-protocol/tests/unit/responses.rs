use super::*;

fn json(text: &str) -> JsonValue {
    JsonValue::parse(text).expect("valid json")
}

fn echo() -> Members {
    match json(r#"{"instructions":null,"tool_choice":"auto","tools":[],"temperature":1.0}"#) {
        JsonValue::Object(members) => members,
        _ => unreachable!(),
    }
}

#[test]
fn a_request_with_every_known_field_is_read() {
    let request = ResponsesRequest::parse(
        r#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}],
        "instructions":"be brief","tools":[{"type":"function","name":"f","parameters":{"b":1,"a":2}}],"tool_choice":"auto",
        "parallel_tool_calls":true,"max_output_tokens":9,"temperature":0.1,"top_p":0.7,"stream":false,
        "text":{"format":{"type":"text"}},"reasoning":{"effort":"low"},"include":["reasoning.encrypted_content"],
        "metadata":{"k":"v"},"store":false}"#,
    )
    .expect("reads");
    assert_eq!(request.instructions.as_deref(), Some("be brief"));
    assert_eq!(request.max_output_tokens, Some(9));
    assert_eq!(
        request.include.expect("include").to_compact_string(),
        r#"["reasoning.encrypted_content"]"#
    );
    assert_eq!(
        request.tools.expect("tools").to_compact_string(),
        r#"[{"type":"function","name":"f","parameters":{"b":1,"a":2}}]"#
    );
    let names: Vec<&str> = request.other.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["metadata", "store"]);
}

#[test]
fn the_input_may_be_a_string_and_scalars_are_coerced() {
    let request = ResponsesRequest::parse(r#"{"input":"hi","max_output_tokens":"12","instructions":5,"stream":1}"#)
        .expect("reads");
    assert_eq!(request.input, Some(json("\"hi\"")));
    assert_eq!(request.max_output_tokens, Some(12));
    assert_eq!(request.instructions.as_deref(), Some("5"));
    assert_eq!(request.stream, Some(true));
    for body in [r#"{"instructions":[]}"#, r#"{"max_output_tokens":1e10}"#, "[]", "{"] {
        assert_eq!(
            ResponsesRequest::parse(body),
            Err(ApiError::unparsable_body()),
            "{body}"
        );
    }
}

/// A tool call's arguments with an unpaired surrogate, as the compact writer wrote them.
const LONE: &str = r#"{"v":"\uD800"}"#;
/// What a reply holds for them: the escape stays an escape of the unit, the quotes are escaped.
const LONE_WRITTEN: &str = r#""{\"v\":\"\uD800\"}""#;

#[test]
fn the_arguments_of_a_call_keep_an_unpaired_surrogate_as_its_escape() {
    let item = FunctionCallItem::new("fc_1", "completed", "call_1", "f", LONE);
    assert!(
        item.to_json_string()
            .contains(&format!(r#""arguments":{LONE_WRITTEN}"#))
    );
    let delta = EventBody::ArgumentsDelta {
        item_id: "fc_1".into(),
        output_index: 0,
        delta: LONE.into(),
    };
    let delta = ResponseEvent::new("response.function_call_arguments.delta", 1, delta);
    assert!(delta.to_json_string().contains(&format!(r#""delta":{LONE_WRITTEN}"#)));
    let done = EventBody::ArgumentsDone {
        item_id: "fc_1".into(),
        output_index: 0,
        arguments: LONE.into(),
    };
    let done = ResponseEvent::new("response.function_call_arguments.done", 2, done);
    assert!(
        done.to_json_string()
            .contains(&format!(r#""arguments":{LONE_WRITTEN}"#))
    );
}

#[test]
fn the_error_event_of_a_cut_excerpt_writes_the_cut_unit() {
    let failure = ApiError::invalid_tool_call_cut("parameter n of f is not of type [integer]: 'ab...'", Some(0xd83d));
    let event = ResponseEvent::new("error", 3, EventBody::error(&failure));
    assert!(
        event.to_json_string().contains(r#"'ab\uD83D...'."#),
        "{}",
        event.to_json_string()
    );
    // Without a cut the same text is plain.
    let plain = ApiError::invalid_tool_call("parameter n of f is not of type [integer]: 'ab...'");
    let event = ResponseEvent::new("error", 3, EventBody::error(&plain));
    assert!(!event.to_json_string().contains("\\uD83D"));
}

#[test]
fn a_completed_response_has_its_items_echo_and_usage_in_order() {
    let mut reasoning = ReasoningItem::new("rs_1");
    reasoning.content.push(ReasoningText::new("think"));
    reasoning.encrypted_content = Some("enc".into());
    let mut message = MessageItem::new("msg_1");
    message.status = "completed".into();
    message.content.push(OutputText::new("hi"));
    let call = FunctionCallItem::new("fc_1", "completed", "call_1", "f", r#"{"a":1}"#);
    let mut response = Response::new(
        "resp_1",
        7,
        "incomplete",
        "m",
        vec![
            OutputItem::Reasoning(reasoning),
            OutputItem::Message(message),
            OutputItem::FunctionCall(call),
        ],
        echo(),
    );
    response.incomplete_details = Some(IncompleteDetails {
        reason: "max_output_tokens".into(),
    });
    response.usage = Some(Usage::of(10, 4, 3, Some(2)));
    assert_eq!(
        response.to_json_string(),
        r#"{"id":"resp_1","object":"response","created_at":7,"status":"incomplete","error":null,"incomplete_details":{"reason":"max_output_tokens"},"model":"m","output":[{"id":"rs_1","type":"reasoning","summary":[],"content":[{"type":"reasoning_text","text":"think"}],"encrypted_content":"enc"},{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"hi","annotations":[]}]},{"id":"fc_1","type":"function_call","status":"completed","call_id":"call_1","name":"f","arguments":"{\"a\":1}"}],"instructions":null,"tool_choice":"auto","tools":[],"temperature":1.0,"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":4},"output_tokens":3,"output_tokens_details":{"reasoning_tokens":2},"total_tokens":13}}"#
    );
}

#[test]
fn echoed_numbers_are_written_as_doubles_and_echo_keys_replace_in_place() {
    let echo = match json(
        r#"{"temperature":1e-4,"top_p":25000000.0,"seed":123456789012345678901234567890,"model":"other","metadata":{"k":"\u001f"}}"#,
    ) {
        JsonValue::Object(members) => members,
        _ => unreachable!(),
    };
    let response = Response::new("resp_1", 7, "in_progress", "m", Vec::new(), echo);
    assert_eq!(
        response.to_json_string(),
        r#"{"id":"resp_1","object":"response","created_at":7,"status":"in_progress","error":null,"incomplete_details":null,"model":"other","output":[],"temperature":1.0E-4,"top_p":2.5E7,"seed":123456789012345678901234567890,"metadata":{"k":"\u001F"},"usage":null}"#
    );
}

#[test]
fn an_opening_response_has_no_output_and_null_usage() {
    let response = Response::new("resp_1", 7, "in_progress", "m", Vec::new(), Vec::new());
    assert_eq!(
        response.to_json_string(),
        r#"{"id":"resp_1","object":"response","created_at":7,"status":"in_progress","error":null,"incomplete_details":null,"model":"m","output":[],"usage":null}"#
    );
}

#[test]
fn every_event_kind_has_its_payload() {
    let message = MessageItem::new("msg_1");
    let events = [
        (
            ResponseEvent::new(
                "response.created",
                0,
                EventBody::Response {
                    response: Response::new("resp_1", 7, "in_progress", "m", Vec::new(), Vec::new()),
                },
            ),
            r#"{"type":"response.created","sequence_number":0,"response":{"id":"resp_1","object":"response","created_at":7,"status":"in_progress","error":null,"incomplete_details":null,"model":"m","output":[],"usage":null}}"#,
        ),
        (
            ResponseEvent::new(
                "response.output_item.added",
                2,
                EventBody::OutputItem {
                    output_index: 0,
                    item: OutputItem::Message(message),
                },
            ),
            r#"{"type":"response.output_item.added","sequence_number":2,"output_index":0,"item":{"id":"msg_1","type":"message","status":"in_progress","role":"assistant","content":[]}}"#,
        ),
        (
            ResponseEvent::new(
                "response.content_part.added",
                3,
                EventBody::ContentPart {
                    item_id: "msg_1".into(),
                    output_index: 0,
                    content_index: 0,
                    part: ContentPart::OutputText(OutputText::new("")),
                },
            ),
            r#"{"type":"response.content_part.added","sequence_number":3,"item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}"#,
        ),
        (
            ResponseEvent::new(
                "response.content_part.done",
                4,
                EventBody::ContentPart {
                    item_id: "rs_1".into(),
                    output_index: 0,
                    content_index: 0,
                    part: ContentPart::ReasoningText(ReasoningText::new("r")),
                },
            ),
            r#"{"type":"response.content_part.done","sequence_number":4,"item_id":"rs_1","output_index":0,"content_index":0,"part":{"type":"reasoning_text","text":"r"}}"#,
        ),
        (
            ResponseEvent::new(
                "response.output_text.delta",
                5,
                EventBody::TextDelta {
                    item_id: "msg_1".into(),
                    output_index: 0,
                    content_index: 0,
                    delta: "h\u{1b}\u{b}\u{1f}".into(),
                },
            ),
            r#"{"type":"response.output_text.delta","sequence_number":5,"item_id":"msg_1","output_index":0,"content_index":0,"delta":"h\u001B\u000B\u001F"}"#,
        ),
        (
            ResponseEvent::new(
                "response.output_text.done",
                6,
                EventBody::TextDone {
                    item_id: "msg_1".into(),
                    output_index: 0,
                    content_index: 0,
                    text: "hi".into(),
                },
            ),
            r#"{"type":"response.output_text.done","sequence_number":6,"item_id":"msg_1","output_index":0,"content_index":0,"text":"hi"}"#,
        ),
        (
            ResponseEvent::new(
                "response.function_call_arguments.delta",
                7,
                EventBody::ArgumentsDelta {
                    item_id: "fc_1".into(),
                    output_index: 1,
                    delta: "{}".into(),
                },
            ),
            r#"{"type":"response.function_call_arguments.delta","sequence_number":7,"item_id":"fc_1","output_index":1,"delta":"{}"}"#,
        ),
        (
            ResponseEvent::new(
                "response.function_call_arguments.done",
                8,
                EventBody::ArgumentsDone {
                    item_id: "fc_1".into(),
                    output_index: 1,
                    arguments: "{}".into(),
                },
            ),
            r#"{"type":"response.function_call_arguments.done","sequence_number":8,"item_id":"fc_1","output_index":1,"arguments":"{}"}"#,
        ),
        (
            ResponseEvent::new("error", 9, EventBody::error(&ApiError::timeout())),
            r#"{"type":"error","sequence_number":9,"code":"timeout","message":"The request timed out before generation completed.","param":null}"#,
        ),
    ];
    for (event, payload) in events {
        assert_eq!(event.to_json_string(), payload);
    }
}
