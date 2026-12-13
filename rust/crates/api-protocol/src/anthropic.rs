//! Anthropic Messages: the request, the `message` reply, the stream event payloads, the token count and the model
//! list.
//!
//! A request body is read as JSON and then field by field: the fields the server understands are typed (scalars are
//! read as [`crate::coerce`] describes), the rest are kept in `other` in the order they arrived, and fields that take
//! several shapes stay [`JsonValue`]s. A `null` is the same as an absent field. Replies are [`ToJson`]: their members
//! are written in declaration order, `type` first where there is one.

pub use crate::error::{AnthropicErrorBody, AnthropicErrorEnvelope};

use crate::coerce;
use crate::error::ApiError;
use crate::json::JsonValue;
use crate::wire::{Members, Reader, ToJson, arguments_text, int, list, members, object, optional_text, push, text};

/// A Messages request (`POST /v1/messages`, and `/v1/messages/count_tokens` without `max_tokens`). Messages and the
/// fields that take several shapes stay untyped so the mapper can report precise errors.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MessagesRequest {
    pub model: Option<String>,
    pub messages: Option<Vec<JsonValue>>,
    pub system: Option<JsonValue>,
    pub max_tokens: Option<i32>,
    pub stop_sequences: Option<JsonValue>,
    pub stream: Option<bool>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i32>,
    pub tools: Option<JsonValue>,
    pub tool_choice: Option<JsonValue>,
    pub thinking: Option<JsonValue>,
    pub output_config: Option<JsonValue>,
    pub output_format: Option<JsonValue>,
    /// Every other top-level field, in arrival order; nulls included.
    pub other: Members,
}

impl MessagesRequest {
    /// Reads a request body; any body that is not a JSON object of the documented shape is an unparsable body.
    pub fn parse(body: &str) -> Result<MessagesRequest, ApiError> {
        let mut reader = Reader::parse(body)?;
        let mut request = MessagesRequest {
            model: reader
                .take("model")
                .map(|value| coerce::string(&value))
                .transpose()?
                .flatten(),
            messages: reader
                .take("messages")
                .map(|value| coerce::array(&value))
                .transpose()?
                .flatten(),
            system: reader.take("system"),
            max_tokens: reader
                .take("max_tokens")
                .map(|value| coerce::integer(&value))
                .transpose()?
                .flatten(),
            stop_sequences: reader.take("stop_sequences"),
            stream: reader
                .take("stream")
                .map(|value| coerce::boolean(&value))
                .transpose()?
                .flatten(),
            temperature: reader
                .take("temperature")
                .map(|value| coerce::double(&value))
                .transpose()?
                .flatten(),
            top_p: reader
                .take("top_p")
                .map(|value| coerce::double(&value))
                .transpose()?
                .flatten(),
            top_k: reader
                .take("top_k")
                .map(|value| coerce::integer(&value))
                .transpose()?
                .flatten(),
            tools: reader.take("tools"),
            tool_choice: reader.take("tool_choice"),
            thinking: reader.take("thinking"),
            output_config: reader.take("output_config"),
            output_format: reader.take("output_format"),
            other: Vec::new(),
        };
        request.other = reader.rest();
        Ok(request)
    }
}

/// Token accounting of a message: `input_tokens` counts the prompt tokens that were prefilled and
/// `cache_read_input_tokens` those restored from the prefix cache.
#[derive(Clone, Debug, PartialEq)]
pub struct Usage {
    pub input_tokens: i32,
    pub cache_creation_input_tokens: i32,
    pub cache_read_input_tokens: i32,
    pub output_tokens: i32,
}

impl Usage {
    /// The usage of a generation of `prompt_tokens` (cached ones included) and `output_tokens`; nothing is ever
    /// written to a cache on request.
    pub fn of(prompt_tokens: i32, cached_tokens: i32, output_tokens: i32) -> Usage {
        Usage {
            input_tokens: prompt_tokens - cached_tokens,
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: cached_tokens,
            output_tokens,
        }
    }
}

impl ToJson for Usage {
    fn to_json(&self) -> JsonValue {
        object([
            ("input_tokens", int(self.input_tokens)),
            ("cache_creation_input_tokens", int(self.cache_creation_input_tokens)),
            ("cache_read_input_tokens", int(self.cache_read_input_tokens)),
            ("output_tokens", int(self.output_tokens)),
        ])
    }
}

/// A content block of a message, tagged by `type`.
#[derive(Clone, Debug, PartialEq)]
pub enum ContentBlock {
    Thinking {
        thinking: String,
        signature: String,
    },
    Text {
        text: String,
    },
    /// A tool call; `input` is the call's arguments as JSON.
    ToolUse {
        id: String,
        name: String,
        input: JsonValue,
    },
}

impl ToJson for ContentBlock {
    fn to_json(&self) -> JsonValue {
        match self {
            ContentBlock::Thinking { thinking, signature } => object([
                ("type", text("thinking")),
                ("thinking", text(thinking)),
                ("signature", text(signature)),
            ]),
            ContentBlock::Text { text: value } => object([("type", text("text")), ("text", text(value))]),
            ContentBlock::ToolUse { id, name, input } => object([
                ("type", text("tool_use")),
                ("id", text(id)),
                ("name", text(name)),
                ("input", input.clone()),
            ]),
        }
    }
}

/// An assistant `message`; `stop_reason` and `stop_sequence` are explicit nulls while unknown.
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub id: String,
    pub model: String,
    pub content: Vec<ContentBlock>,
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
    pub usage: Usage,
}

impl Message {
    /// An assistant message with the given content and no stop information yet.
    pub fn new(id: String, model: String, content: Vec<ContentBlock>, usage: Usage) -> Message {
        Message {
            id,
            model,
            content,
            stop_reason: None,
            stop_sequence: None,
            usage,
        }
    }
}

impl ToJson for Message {
    fn to_json(&self) -> JsonValue {
        object([
            ("id", text(&self.id)),
            ("type", text("message")),
            ("role", text("assistant")),
            ("model", text(&self.model)),
            ("content", list(&self.content)),
            ("stop_reason", optional_text(self.stop_reason.as_deref())),
            ("stop_sequence", optional_text(self.stop_sequence.as_deref())),
            ("usage", self.usage.to_json()),
        ])
    }
}

/// An increment of the open content block, tagged by `type`.
#[derive(Clone, Debug, PartialEq)]
pub enum BlockDelta {
    ThinkingDelta { thinking: String },
    TextDelta { text: String },
    InputJsonDelta { partial_json: String },
    SignatureDelta { signature: String },
}

impl ToJson for BlockDelta {
    fn to_json(&self) -> JsonValue {
        match self {
            BlockDelta::ThinkingDelta { thinking } => {
                object([("type", text("thinking_delta")), ("thinking", text(thinking))])
            }
            BlockDelta::TextDelta { text: value } => object([("type", text("text_delta")), ("text", text(value))]),
            BlockDelta::InputJsonDelta { partial_json } => object([
                ("type", text("input_json_delta")),
                ("partial_json", arguments_text(partial_json)),
            ]),
            BlockDelta::SignatureDelta { signature } => {
                object([("type", text("signature_delta")), ("signature", text(signature))])
            }
        }
    }
}

/// The stop information of a stream's `message_delta`.
#[derive(Clone, Debug, PartialEq)]
pub struct MessageDeltaBody {
    pub stop_reason: Option<String>,
    pub stop_sequence: Option<String>,
}

/// One event of a message stream; the payload's `type` is the event name.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    MessageStart {
        message: Message,
    },
    ContentBlockStart {
        index: i32,
        content_block: ContentBlock,
    },
    ContentBlockDelta {
        index: i32,
        delta: BlockDelta,
    },
    ContentBlockStop {
        index: i32,
    },
    MessageDelta {
        delta: MessageDeltaBody,
        usage: Usage,
    },
    MessageStop,
    Ping,
    /// An in-band failure, after the headers are committed.
    Error {
        error: AnthropicErrorBody,
    },
}

impl StreamEvent {
    /// The SSE event name, equal to the payload's `type`.
    pub fn name(&self) -> &'static str {
        match self {
            StreamEvent::MessageStart { .. } => "message_start",
            StreamEvent::ContentBlockStart { .. } => "content_block_start",
            StreamEvent::ContentBlockDelta { .. } => "content_block_delta",
            StreamEvent::ContentBlockStop { .. } => "content_block_stop",
            StreamEvent::MessageDelta { .. } => "message_delta",
            StreamEvent::MessageStop => "message_stop",
            StreamEvent::Ping => "ping",
            StreamEvent::Error { .. } => "error",
        }
    }
}

impl ToJson for StreamEvent {
    fn to_json(&self) -> JsonValue {
        let mut fields = Vec::new();
        push(&mut fields, "type", text(self.name()));
        match self {
            StreamEvent::MessageStart { message } => push(&mut fields, "message", message.to_json()),
            StreamEvent::ContentBlockStart { index, content_block } => {
                push(&mut fields, "index", int(*index));
                push(&mut fields, "content_block", content_block.to_json());
            }
            StreamEvent::ContentBlockDelta { index, delta } => {
                push(&mut fields, "index", int(*index));
                push(&mut fields, "delta", delta.to_json());
            }
            StreamEvent::ContentBlockStop { index } => push(&mut fields, "index", int(*index)),
            StreamEvent::MessageDelta { delta, usage } => {
                push(
                    &mut fields,
                    "delta",
                    object([
                        ("stop_reason", optional_text(delta.stop_reason.as_deref())),
                        ("stop_sequence", optional_text(delta.stop_sequence.as_deref())),
                    ]),
                );
                push(&mut fields, "usage", usage.to_json());
            }
            StreamEvent::MessageStop | StreamEvent::Ping => {}
            StreamEvent::Error { error } => push(&mut fields, "error", error.to_json()),
        }
        members(fields)
    }
}

/// The reply of `/v1/messages/count_tokens`.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenCount {
    pub input_tokens: i32,
}

impl ToJson for TokenCount {
    fn to_json(&self) -> JsonValue {
        object([("input_tokens", int(self.input_tokens))])
    }
}

/// The `/v1/models` listing in Anthropic's form.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelList {
    pub data: Vec<Model>,
    pub has_more: bool,
    pub first_id: String,
    pub last_id: String,
}

/// One served model in Anthropic's form.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub id: String,
    pub display_name: String,
    pub created_at: String,
}

impl Model {
    /// The model `id`, created at `created` (seconds since the epoch).
    pub fn of(id: &str, created: i64) -> Model {
        Model {
            id: id.to_owned(),
            display_name: id.to_owned(),
            created_at: instant(created),
        }
    }
}

impl ToJson for Model {
    fn to_json(&self) -> JsonValue {
        object([
            ("type", text("model")),
            ("id", text(&self.id)),
            ("display_name", text(&self.display_name)),
            ("created_at", text(&self.created_at)),
        ])
    }
}

impl ModelList {
    /// A listing of the one served model.
    pub fn of(model: Model) -> ModelList {
        ModelList {
            has_more: false,
            first_id: model.id.clone(),
            last_id: model.id.clone(),
            data: vec![model],
        }
    }
}

impl ToJson for ModelList {
    fn to_json(&self) -> JsonValue {
        object([
            ("data", list(&self.data)),
            ("has_more", JsonValue::Bool(self.has_more)),
            ("first_id", text(&self.first_id)),
            ("last_id", text(&self.last_id)),
        ])
    }
}

/// An ISO-8601 UTC instant of whole seconds, such as `2024-05-17T08:50:00Z`.
fn instant(seconds: i64) -> String {
    let days = seconds.div_euclid(86_400);
    let rest = seconds.rem_euclid(86_400);
    // Civil date from days since 1970-01-01 (proleptic Gregorian).
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    )
}
#[cfg(test)]
#[path = "../tests/unit/anthropic.rs"]
mod tests;
