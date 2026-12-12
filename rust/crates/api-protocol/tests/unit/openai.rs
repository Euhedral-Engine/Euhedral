use super::*;

fn json(text: &str) -> JsonValue {
    JsonValue::parse(text).expect("valid json")
}

#[test]
fn a_request_with_every_known_field_is_read() {
    let request = ChatCompletionRequest::parse(
        r#"{"model":"m","messages":[{"role":"system","content":"s"},{"role":"user","content":[{"type":"text","text":"hi"}],"name":"bob"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}],"reasoning_content":"r"},
        {"role":"tool","tool_call_id":"c","content":"x","extra":null}, null],
        "stream":true,"stream_options":{"include_usage":true,"extra":1},"max_tokens":5,"max_completion_tokens":6,"temperature":0.5,
        "top_p":0.9,"top_k":4,"seed":123456789012,"stop":["a","b"],"tools":[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":2}}}],
        "tool_choice":"auto","parallel_tool_calls":false,"reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":false},
        "response_format":{"type":"json_object"},"return_token_ids":true,"n":2,"user":"u","metadata":null}"#,
    )
    .expect("reads");
    assert_eq!(request.model.as_deref(), Some("m"));
    let messages = request.messages.expect("messages");
    assert_eq!(messages.len(), 5);
    assert!(messages[4].is_none());
    let user = messages[1].as_ref().expect("user");
    assert_eq!(user.name.as_deref(), Some("bob"));
    assert!(messages[2].as_ref().expect("assistant").content.is_none());
    assert!(messages[2].as_ref().expect("assistant").tool_calls.is_some());
    let tool = messages[3].as_ref().expect("tool");
    assert_eq!(tool.tool_call_id, Some(json("\"c\"")));
    assert_eq!(tool.other, vec![("extra".to_owned(), JsonValue::Null)]);
    let options = request.stream_options.expect("options");
    assert_eq!(options.include_usage, Some(true));
    assert_eq!(options.other, vec![("extra".to_owned(), json("1"))]);
    assert_eq!(request.stream, Some(true));
    assert_eq!(
        (request.max_tokens, request.max_completion_tokens, request.top_k),
        (Some(5), Some(6), Some(4))
    );
    assert_eq!(
        (request.temperature, request.top_p, request.seed),
        (Some(0.5), Some(0.9), Some(123456789012))
    );
    assert_eq!(request.stop.expect("stop").to_compact_string(), r#"["a","b"]"#);
    assert_eq!(
        request.tools.expect("tools").to_compact_string(),
        r#"[{"type":"function","function":{"name":"f","parameters":{"z":1,"a":2}}}]"#
    );
    assert_eq!(request.parallel_tool_calls, Some(false));
    assert_eq!(request.return_token_ids, Some(true));
    let names: Vec<&str> = request.other.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["n", "user", "metadata"]);
}

#[test]
fn an_empty_object_and_explicit_nulls_are_the_same() {
    let empty = ChatCompletionRequest::parse("{}").expect("empty");
    let nulls =
        ChatCompletionRequest::parse(r#"{"model":null,"messages":null,"stream":null,"stop":null,"tools":null}"#)
            .expect("nulls");
    assert_eq!(empty, nulls);
    assert!(empty.other.is_empty());
}

#[test]
fn scalars_are_coerced_and_the_last_duplicate_wins() {
    let request = ChatCompletionRequest::parse(
        r#"{"model":123,"max_tokens":"7","temperature":" 0.7 ","top_p":1e400,"stream":"TRUE","top_k":5.9,"seed":"","stream":0,"n":1,"n":2}"#,
    )
    .expect("reads");
    assert_eq!(request.model.as_deref(), Some("123"));
    assert_eq!(request.max_tokens, Some(7));
    assert_eq!(request.temperature, Some(0.7));
    assert_eq!(request.top_p, Some(f64::INFINITY));
    assert_eq!(request.top_k, Some(5));
    assert_eq!(request.seed, None);
    assert_eq!(request.stream, Some(false));
    assert_eq!(request.other, vec![("n".to_owned(), json("2"))]);
}

#[test]
fn a_body_of_the_wrong_shape_is_unparsable() {
    for body in [
        r#"{"stream":"yes"}"#,
        r#"{"messages":"hi"}"#,
        r#"{"messages":{"role":"user"}}"#,
        r#"{"messages":["hi"]}"#,
        r#"{"stream_options":[]}"#,
        r#"{"max_tokens":2147483648}"#,
        r#"{"model":[]}"#,
        "[]",
        "null",
        "",
        r#"{"model":"m"} x"#,
        r#"{"model":"m""#,
    ] {
        let error = ChatCompletionRequest::parse(body).expect_err(body);
        assert_eq!(error, ApiError::unparsable_body(), "{body}");
    }
}

fn completion() -> Completion {
    Completion {
        id: "chatcmpl-1".into(),
        created: 7,
        model: "m".into(),
        reasoning: String::new(),
        content: "hello".into(),
        tool_calls: Vec::new(),
        finish_reason: "stop".into(),
        usage: Usage::of(10, 4, 3, None),
        prompt_token_ids: None,
        token_ids: Some(vec![1, 2]),
    }
}

#[test]
fn a_plain_reply_has_null_logprobs_and_refusal() {
    assert_eq!(
        ChatCompletionResponse::of(completion()).to_json_string(),
        r#"{"id":"chatcmpl-1","object":"chat.completion","created":7,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"hello","refusal":null},"logprobs":null,"finish_reason":"stop","token_ids":[1,2]}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13,"prompt_tokens_details":{"cached_tokens":4}}}"#
    );
}

#[test]
fn a_tool_call_reply_has_null_content_and_reasoning_when_present() {
    let mut parts = completion();
    parts.content = String::new();
    parts.reasoning = "think".into();
    parts.tool_calls = vec![ToolCall::function("call_1", "f", r#"{"a":1}"#)];
    parts.finish_reason = "tool_calls".into();
    parts.usage = Usage::of(10, 0, 3, Some(2));
    parts.prompt_token_ids = Some(vec![5, 6]);
    assert_eq!(
        ChatCompletionResponse::of(parts).to_json_string(),
        r#"{"id":"chatcmpl-1","object":"chat.completion","created":7,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"think","refusal":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}}]},"logprobs":null,"finish_reason":"tool_calls","token_ids":[1,2]}],"usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13,"prompt_tokens_details":{"cached_tokens":0},"completion_tokens_details":{"reasoning_tokens":2}},"prompt_token_ids":[5,6]}"#
    );
}

#[test]
fn every_chunk_kind_has_its_payload() {
    let (id, model) = ("c1", "m");
    let head = r#"{"id":"c1","object":"chat.completion.chunk","created":7,"model":"m","choices":["#;
    let cases = [
        (
            ChatCompletionChunk::role(id, 7, model),
            r#"{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}]}"#,
        ),
        (
            ChatCompletionChunk::reasoning(id, 7, model, "r"),
            r#"{"index":0,"delta":{"reasoning_content":"r"},"logprobs":null,"finish_reason":null}]}"#,
        ),
        (
            ChatCompletionChunk::content(id, 7, model, "t"),
            r#"{"index":0,"delta":{"content":"t"},"logprobs":null,"finish_reason":null}]}"#,
        ),
        (
            ChatCompletionChunk::tool_call(id, 7, model, 1, ToolCall::function("call_1", "f", "{}")),
            r#"{"index":0,"delta":{"tool_calls":[{"index":1,"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]},"logprobs":null,"finish_reason":null}]}"#,
        ),
        (
            ChatCompletionChunk::finish(id, 7, model, "stop"),
            r#"{"index":0,"delta":{},"logprobs":null,"finish_reason":"stop"}]}"#,
        ),
        (
            ChatCompletionChunk::usage(id, 7, model, Usage::of(2, 1, 3, Some(1))),
            r#"],"usage":{"prompt_tokens":2,"completion_tokens":3,"total_tokens":5,"prompt_tokens_details":{"cached_tokens":1},"completion_tokens_details":{"reasoning_tokens":1}}}"#,
        ),
    ];
    for (chunk, tail) in cases {
        assert_eq!(chunk.to_json_string(), format!("{head}{tail}"));
    }
}

#[test]
fn control_characters_in_a_text_delta_are_written_with_capital_hex() {
    assert_eq!(
        ChatCompletionChunk::content("c1", 7, "m", "a\u{1b}b\u{b}c\u{1f}d\"\\\n").to_json_string(),
        r#"{"id":"c1","object":"chat.completion.chunk","created":7,"model":"m","choices":[{"index":0,"delta":{"content":"a\u001Bb\u000Bc\u001Fd\"\\\n"},"logprobs":null,"finish_reason":null}]}"#
    );
}
