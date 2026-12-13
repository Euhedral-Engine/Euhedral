use super::*;

fn to_text<T: ToJson>(value: &T) -> String {
    value.to_json_string()
}
use crate::error::{ApiError, Surface};

fn json(text: &str) -> JsonValue {
    JsonValue::parse(text).expect("valid json")
}

#[test]
fn the_partial_json_of_a_tool_call_keeps_an_unpaired_surrogate_as_its_escape() {
    let delta = BlockDelta::InputJsonDelta {
        partial_json: r#"{"v":"\uD800"}"#.into(),
    };
    assert_eq!(
        to_text(&delta),
        r#"{"type":"input_json_delta","partial_json":"{\"v\":\"\uD800\"}"}"#
    );
}

#[test]
fn a_request_with_every_known_field_deserialises() {
    let request = MessagesRequest::parse(
        r#"{"model":"m","max_tokens":64,"system":[{"type":"text","text":"s"}],
            "messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":{"b":1,"a":2}}]}],
            "stop_sequences":["x"],"stream":true,"temperature":0.2,"top_p":0.8,"top_k":3,
            "tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto"},
            "thinking":{"type":"enabled","budget_tokens":10},"output_config":{"effort":"low"},"output_format":null,
            "metadata":{"user_id":"u"},"service_tier":"auto"}"#,
    )
    .expect("reads");
    assert_eq!(request.model.as_deref(), Some("m"));
    assert_eq!(request.max_tokens, Some(64));
    assert_eq!(request.messages.as_ref().map(Vec::len), Some(2));
    assert_eq!(
        request.messages.expect("messages")[1].to_compact_string(),
        r#"{"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":{"b":1,"a":2}}]}"#
    );
    assert_eq!((request.stream, request.top_k), (Some(true), Some(3)));
    assert!(request.output_format.is_none());
    let names: Vec<&str> = request.other.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["metadata", "service_tier"]);
}

#[test]
fn a_count_tokens_request_needs_no_max_tokens() {
    let request =
        MessagesRequest::parse(r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#).expect("reads");
    assert_eq!(request.max_tokens, None);
    assert_eq!(
        MessagesRequest::parse(r#"{"max_tokens":"many"}"#),
        Err(ApiError::unparsable_body())
    );
    assert_eq!(
        MessagesRequest::parse(r#"{"messages":{}}"#),
        Err(ApiError::unparsable_body())
    );
    assert_eq!(
        MessagesRequest::parse(r#"{"max_tokens":" 9 ","top_k":2.9,"stream":"False"}"#).map(|r| (
            r.max_tokens,
            r.top_k,
            r.stream
        )),
        Ok((Some(9), Some(2), Some(false)))
    );
}

#[test]
fn a_message_serialises_its_blocks_in_order_with_explicit_null_stop_fields() {
    let mut message = Message::new(
        "msg_1".into(),
        "m".into(),
        vec![
            ContentBlock::Thinking {
                thinking: "t".into(),
                signature: "euhedral-x".into(),
            },
            ContentBlock::Text { text: "hi".into() },
            ContentBlock::ToolUse {
                id: "toolu_1".into(),
                name: "f".into(),
                input: json(r#"{"b":1,"a":2}"#),
            },
        ],
        Usage::of(10, 4, 3),
    );
    assert_eq!(
        to_text(&message),
        r#"{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[{"type":"thinking","thinking":"t","signature":"euhedral-x"},{"type":"text","text":"hi"},{"type":"tool_use","id":"toolu_1","name":"f","input":{"b":1,"a":2}}],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":6,"cache_creation_input_tokens":0,"cache_read_input_tokens":4,"output_tokens":3}}"#
    );
    message.stop_reason = Some("stop_sequence".into());
    message.stop_sequence = Some("x".into());
    assert!(to_text(&message).contains(r#""stop_reason":"stop_sequence","stop_sequence":"x""#));
}

#[test]
fn every_stream_event_has_its_payload_and_name() {
    let message = Message::new("msg_1".into(), "m".into(), Vec::new(), Usage::of(5, 1, 0));
    let events = [
        (
            StreamEvent::MessageStart { message },
            "message_start",
            r#"{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"m","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":4,"cache_creation_input_tokens":0,"cache_read_input_tokens":1,"output_tokens":0}}}"#,
        ),
        (
            StreamEvent::ContentBlockStart {
                index: 0,
                content_block: ContentBlock::Thinking {
                    thinking: String::new(),
                    signature: String::new(),
                },
            },
            "content_block_start",
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#,
        ),
        (
            StreamEvent::ContentBlockStart {
                index: 1,
                content_block: ContentBlock::Text { text: String::new() },
            },
            "content_block_start",
            r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#,
        ),
        (
            StreamEvent::ContentBlockStart {
                index: 2,
                content_block: ContentBlock::ToolUse {
                    id: "toolu_1".into(),
                    name: "f".into(),
                    input: json("{}"),
                },
            },
            "content_block_start",
            r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"f","input":{}}}"#,
        ),
        (
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::ThinkingDelta { thinking: "r".into() },
            },
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"r"}}"#,
        ),
        (
            StreamEvent::ContentBlockDelta {
                index: 1,
                delta: BlockDelta::TextDelta { text: "t".into() },
            },
            "content_block_delta",
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"t"}}"#,
        ),
        (
            StreamEvent::ContentBlockDelta {
                index: 2,
                delta: BlockDelta::InputJsonDelta {
                    partial_json: "{}".into(),
                },
            },
            "content_block_delta",
            r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{}"}}"#,
        ),
        (
            StreamEvent::ContentBlockDelta {
                index: 0,
                delta: BlockDelta::SignatureDelta { signature: "s".into() },
            },
            "content_block_delta",
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"s"}}"#,
        ),
        (
            StreamEvent::ContentBlockStop { index: 2 },
            "content_block_stop",
            r#"{"type":"content_block_stop","index":2}"#,
        ),
        (
            StreamEvent::MessageDelta {
                delta: MessageDeltaBody {
                    stop_reason: Some("end_turn".into()),
                    stop_sequence: None,
                },
                usage: Usage::of(5, 1, 7),
            },
            "message_delta",
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"input_tokens":4,"cache_creation_input_tokens":0,"cache_read_input_tokens":1,"output_tokens":7}}"#,
        ),
        (StreamEvent::MessageStop, "message_stop", r#"{"type":"message_stop"}"#),
        (StreamEvent::Ping, "ping", r#"{"type":"ping"}"#),
    ];
    for (event, name, payload) in events {
        assert_eq!(event.name(), name);
        assert_eq!(to_text(&event), payload);
    }
}

#[test]
fn an_in_band_error_is_the_error_object() {
    let failure = ApiError::timeout();
    let event = StreamEvent::Error {
        error: failure.anthropic_envelope().error,
    };
    assert_eq!(event.name(), "error");
    assert_eq!(
        to_text(&event),
        r#"{"type":"error","error":{"type":"overloaded_error","message":"The request timed out before generation completed."}}"#
    );
    assert_eq!(to_text(&event).as_bytes(), failure.body(Surface::Anthropic).as_slice());
}

#[test]
fn the_token_count_and_model_list_have_their_shapes() {
    assert_eq!(to_text(&TokenCount { input_tokens: 12 }), r#"{"input_tokens":12}"#);
    assert_eq!(
        to_text(&ModelList::of(Model::of("m", 1_715_935_800))),
        r#"{"data":[{"type":"model","id":"m","display_name":"m","created_at":"2024-05-17T08:50:00Z"}],"has_more":false,"first_id":"m","last_id":"m"}"#
    );
}

#[test]
fn tool_input_numbers_and_text_deltas_are_written_in_the_wire_forms() {
    let block = ContentBlock::ToolUse {
        id: "toolu_1".into(),
        name: "f".into(),
        input: json(r#"{"big":123456789012345678901234567890,"n":25000000.0,"s":"\u001b"}"#),
    };
    assert_eq!(
        to_text(&block),
        r#"{"type":"tool_use","id":"toolu_1","name":"f","input":{"big":123456789012345678901234567890,"n":2.5E7,"s":"\u001B"}}"#
    );
    let delta = StreamEvent::ContentBlockDelta {
        index: 0,
        delta: BlockDelta::TextDelta {
            text: "a\u{1b}b\u{b}c\u{1f}".into(),
        },
    };
    assert_eq!(
        to_text(&delta),
        r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"a\u001Bb\u000Bc\u001F"}}"#
    );
}

#[test]
fn instants_are_calendar_correct() {
    assert_eq!(instant(0), "1970-01-01T00:00:00Z");
    assert_eq!(instant(951_782_400), "2000-02-29T00:00:00Z");
    assert_eq!(instant(1_767_225_599), "2025-12-31T23:59:59Z");
    assert_eq!(instant(-1), "1969-12-31T23:59:59Z");
}
