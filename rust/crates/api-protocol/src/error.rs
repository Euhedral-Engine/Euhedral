//! The API's errors: one status, type, code and message per failure, and the two JSON bodies that carry them.

use crate::json::JsonValue;
use crate::pipeline::PipelineError;
use crate::template::TemplateError;
use crate::wire::{ToJson, message_text, object, optional_text, text};

/// The API surface an error is answered on; each has its own error format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    /// OpenAI's error object, used for every path except the messages paths.
    OpenAi,
    /// Anthropic's error object, used for paths under `/v1/messages`.
    Anthropic,
}

impl Surface {
    /// The surface that answers a request path: the messages paths are Anthropic's, all others OpenAI's.
    pub fn of_path(path: &str) -> Surface {
        if path.starts_with("/v1/messages") {
            Surface::Anthropic
        } else {
            Surface::OpenAi
        }
    }
}

/// An API failure with its HTTP status and error fields, in OpenAI's vocabulary (`type`, `param`, `code`). Messages are
/// safe to show a client.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiError {
    pub status: u16,
    pub kind: &'static str,
    pub code: Option<&'static str>,
    pub param: Option<String>,
    pub message: String,
    /// The high surrogate the excerpt at the end of `message` was cut after, when it was cut inside a character.
    pub cut: Option<u16>,
}

/// OpenAI's error envelope: `{"error": {"message", "type", "param", "code"}}`, every field always present.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenAiErrorEnvelope {
    pub error: OpenAiErrorBody,
}

/// The object inside OpenAI's error envelope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenAiErrorBody {
    pub message: String,
    pub kind: String,
    pub param: Option<String>,
    pub code: Option<String>,
    /// The high surrogate the excerpt at the end of `message` was cut after, if it was cut inside a character.
    pub cut: Option<u16>,
}

/// Anthropic's error envelope: `{"type": "error", "error": {"type", "message"}}`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnthropicErrorEnvelope {
    pub error: AnthropicErrorBody,
}

/// The object inside Anthropic's error envelope, its type named after the status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnthropicErrorBody {
    pub kind: &'static str,
    pub message: String,
    /// The high surrogate the excerpt at the end of `message` was cut after, if it was cut inside a character.
    pub cut: Option<u16>,
}

impl ToJson for OpenAiErrorBody {
    fn to_json(&self) -> JsonValue {
        object([
            ("message", message_text(&self.message, self.cut)),
            ("type", text(&self.kind)),
            ("param", optional_text(self.param.as_deref())),
            ("code", optional_text(self.code.as_deref())),
        ])
    }
}

impl ToJson for OpenAiErrorEnvelope {
    fn to_json(&self) -> JsonValue {
        object([("error", self.error.to_json())])
    }
}

impl ToJson for AnthropicErrorBody {
    fn to_json(&self) -> JsonValue {
        object([
            ("type", text(self.kind)),
            ("message", message_text(&self.message, self.cut)),
        ])
    }
}

impl ToJson for AnthropicErrorEnvelope {
    fn to_json(&self) -> JsonValue {
        object([("type", text("error")), ("error", self.error.to_json())])
    }
}

const INVALID_REQUEST: &str = "invalid_request_error";
const SERVER_ERROR: &str = "server_error";
const UNAVAILABLE: &str = "service_unavailable_error";

impl ApiError {
    fn new(
        status: u16,
        kind: &'static str,
        message: impl Into<String>,
        param: Option<&str>,
        code: Option<&'static str>,
    ) -> ApiError {
        ApiError {
            status,
            kind,
            code,
            param: param.map(str::to_owned),
            message: message.into(),
            cut: None,
        }
    }

    /// A protocol error the web layer raised (405, 415, ...), with its status.
    pub fn protocol(status: u16, message: impl Into<String>) -> ApiError {
        ApiError::new(status, INVALID_REQUEST, message, None, None)
    }

    /// A JSON Schema or grammar that cannot be enforced while sampling.
    pub fn unenforceable_schema(message: impl Into<String>, param: Option<&str>) -> ApiError {
        ApiError::new(400, INVALID_REQUEST, message, param, Some("unsupported_schema"))
    }

    pub fn invalid_request(message: impl Into<String>, param: Option<&str>) -> ApiError {
        ApiError::new(400, INVALID_REQUEST, message, param, None)
    }

    pub fn request_too_large() -> ApiError {
        ApiError::new(
            413,
            INVALID_REQUEST,
            "The chat completion request body exceeds the configured size limit.",
            None,
            Some("request_too_large"),
        )
    }

    pub fn unsupported_parameter(param: &str) -> ApiError {
        ApiError::new(
            400,
            INVALID_REQUEST,
            format!("Unsupported parameter: '{param}' is not supported by this server."),
            Some(param),
            Some("unsupported_parameter"),
        )
    }

    pub fn unrecognized_argument(param: &str) -> ApiError {
        ApiError::new(
            400,
            INVALID_REQUEST,
            format!("Unrecognized request argument supplied: {param}"),
            Some(param),
            Some("unrecognized_argument"),
        )
    }

    pub fn context_length_exceeded(message: impl Into<String>, param: Option<&str>) -> ApiError {
        ApiError::new(400, INVALID_REQUEST, message, param, Some("context_length_exceeded"))
    }

    pub fn model_not_found(model: &str) -> ApiError {
        ApiError::new(
            404,
            INVALID_REQUEST,
            format!("The model '{model}' does not exist or you do not have access to it."),
            Some("model"),
            Some("model_not_found"),
        )
    }

    pub fn not_found(message: impl Into<String>) -> ApiError {
        ApiError::new(404, INVALID_REQUEST, message, None, None)
    }

    pub fn unavailable(message: impl Into<String>) -> ApiError {
        ApiError::new(503, UNAVAILABLE, message, None, Some("engine_unavailable"))
    }

    pub fn server_error() -> ApiError {
        ApiError::new(
            500,
            SERVER_ERROR,
            "The server had an error while processing your request.",
            None,
            None,
        )
    }

    /// The model's output began a tool call that cannot be returned for the offered tools. The reason describes only
    /// the generated text and the request's own definitions.
    pub fn invalid_tool_call(reason: &str) -> ApiError {
        ApiError::invalid_tool_call_cut(reason, None)
    }

    /// As [`invalid_tool_call`](ApiError::invalid_tool_call), for a reason that ends in an excerpt cut after the
    /// high surrogate `cut`.
    pub fn invalid_tool_call_cut(reason: &str, cut: Option<u16>) -> ApiError {
        let mut error = ApiError::new(
            500,
            SERVER_ERROR,
            format!("The model produced an invalid tool call: {reason}."),
            None,
            Some("invalid_tool_call"),
        );
        error.cut = cut;
        error
    }

    /// The model's output under a JSON response format is not a JSON document.
    pub fn invalid_structured_output() -> ApiError {
        ApiError::new(
            500,
            SERVER_ERROR,
            "The model's output is not valid JSON for the requested response format.",
            None,
            Some("invalid_structured_output"),
        )
    }

    /// The client closed its connection; nobody reads this, but it completes the request.
    pub fn client_closed() -> ApiError {
        ApiError::new(
            503,
            UNAVAILABLE,
            "The client closed the connection.",
            None,
            Some("client_closed"),
        )
    }

    pub fn timeout() -> ApiError {
        ApiError::new(
            503,
            UNAVAILABLE,
            "The request timed out before generation completed.",
            None,
            Some("timeout"),
        )
    }

    /// Every generation slot is busy and the queue is full.
    pub fn at_capacity() -> ApiError {
        ApiError::unavailable("The server is at generation capacity; retry later.")
    }

    /// The server is shutting down and takes no more generations.
    pub fn shutting_down() -> ApiError {
        ApiError::unavailable("The server is shutting down.")
    }

    /// A running generation was stopped because the server is shutting down.
    pub fn interrupted_by_shutdown() -> ApiError {
        ApiError::unavailable("Generation was interrupted by server shutdown.")
    }

    /// The engine cannot take work; `reason` is the engine's own text.
    pub fn engine_unavailable(reason: &str) -> ApiError {
        ApiError::unavailable(format!("The inference engine is unavailable: {reason}"))
    }

    /// A request body that is not valid JSON of the documented shape.
    pub fn unparsable_body() -> ApiError {
        ApiError::invalid_request(
            "We could not parse the JSON body of your request. Check that it is valid JSON and that each field has \
             the documented type.",
            None,
        )
    }

    /// A request with a method the URL does not take; Spring's wording.
    pub fn method_not_supported(method: &str) -> ApiError {
        ApiError::protocol(405, format!("Method '{method}' is not supported."))
    }

    /// A request whose content type the URL does not take; Spring's wording.
    pub fn unsupported_media_type(content_type: &str) -> ApiError {
        ApiError::protocol(415, format!("Content-Type '{content_type}' is not supported."))
    }

    /// A request whose content type header cannot be read; Spring's wording.
    pub fn unreadable_content_type() -> ApiError {
        ApiError::protocol(415, "Could not parse Content-Type.")
    }

    /// A request whose `Accept` header allows none of the types the URL produces; Spring's wording, naming the types
    /// the URL produces.
    pub fn not_acceptable(produces: &[&str]) -> ApiError {
        ApiError::protocol(406, format!("Acceptable representations: [{}].", produces.join(", ")))
    }

    /// A request whose `Accept` header cannot be read; Spring's wording.
    pub fn unreadable_accept() -> ApiError {
        ApiError::protocol(406, "Could not parse Accept header.")
    }

    /// Any other client error the web layer raised, with the detail it gave; `Invalid request.` when it gave none.
    pub fn framework(status: u16, detail: Option<&str>) -> ApiError {
        ApiError::protocol(status, detail.unwrap_or("Invalid request."))
    }

    /// A request for a URL the server does not serve.
    pub fn unknown_url(method: &str, path: &str) -> ApiError {
        ApiError::not_found(format!("Unknown request URL: {method} {path}."))
    }

    /// The HTTP status the error is answered with on a surface: Anthropic's clients retry 529 as overloaded, so its
    /// surface answers 529 where the server says 503.
    pub fn status_on(&self, surface: Surface) -> u16 {
        if surface == Surface::Anthropic && self.status == 503 {
            529
        } else {
            self.status
        }
    }

    /// Anthropic's error type for an HTTP status.
    pub fn anthropic_type(status: u16) -> &'static str {
        match status {
            400 | 405 | 406 | 415 => "invalid_request_error",
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            503 => "overloaded_error",
            _ => "api_error",
        }
    }

    /// The error as OpenAI's error object.
    pub fn openai_envelope(&self) -> OpenAiErrorEnvelope {
        OpenAiErrorEnvelope {
            error: OpenAiErrorBody {
                message: self.message.clone(),
                kind: self.kind.to_owned(),
                param: self.param.clone(),
                code: self.code.map(str::to_owned),
                cut: self.cut,
            },
        }
    }

    /// The error as Anthropic's error object.
    pub fn anthropic_envelope(&self) -> AnthropicErrorEnvelope {
        AnthropicErrorEnvelope {
            error: AnthropicErrorBody {
                kind: ApiError::anthropic_type(self.status),
                message: self.message.clone(),
                cut: self.cut,
            },
        }
    }

    /// The JSON body of the error on a surface.
    pub fn body(&self, surface: Surface) -> Vec<u8> {
        let text = match surface {
            Surface::OpenAi => self.openai_envelope().to_json_string(),
            Surface::Anthropic => self.anthropic_envelope().to_json_string(),
        };
        text.into_bytes()
    }
}

/// A conversation the template refuses is the client's: a bad request about its messages.
impl From<TemplateError> for ApiError {
    fn from(error: TemplateError) -> ApiError {
        ApiError::invalid_request(error.to_string(), Some("messages"))
    }
}

/// Output the pipeline cannot accept is a server error: the model produced an invalid tool call.
impl From<PipelineError> for ApiError {
    fn from(error: PipelineError) -> ApiError {
        ApiError::invalid_tool_call_cut(error.message(), error.cut())
    }
}

#[cfg(test)]
#[path = "../tests/unit/error.rs"]
mod tests;
