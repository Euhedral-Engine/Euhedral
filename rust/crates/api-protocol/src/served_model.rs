//! The served-model check every API surface makes first, and the model listing types of the surfaces.

use crate::error::ApiError;
use crate::json::JsonValue;
use crate::wire::{ToJson, int, list, object, text};

/// The model a request names, which must be the served one; a missing or blank name is an invalid request.
/// `missing` is the message when the name is absent or blank.
pub(crate) fn require_served_model(model: Option<&str>, served: &str, missing: &str) -> Result<String, ApiError> {
    match model {
        Some(model) if !is_blank(model) => {
            if model == served {
                Ok(model.to_owned())
            } else {
                Err(ApiError::model_not_found(model))
            }
        }
        _ => Err(ApiError::invalid_request(missing, Some("model"))),
    }
}

/// Blank text: empty or only whitespace as the wire format counts it, which is the space separators other than the
/// no-break spaces, the line and paragraph separators and the controls U+0009 to U+000D and U+001C to U+001F.
pub(crate) fn is_blank(text: &str) -> bool {
    text.chars().all(|character| {
        matches!(character, '\u{9}'..='\u{d}' | '\u{1c}'..='\u{1f}')
            || (character.is_whitespace() && !matches!(character, '\u{a0}' | '\u{2007}' | '\u{202f}' | '\u{85}'))
    })
}

/// The `/v1/models` listing; only the public model id is exposed.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<Model>,
}

/// One served model.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub id: String,
    pub object: String,
    pub created: i64,
    pub owned_by: String,
}

impl Model {
    /// The model `id`, created at `created` (seconds since the epoch).
    pub fn of(id: &str, created: i64) -> Model {
        Model {
            id: id.to_owned(),
            object: "model".to_owned(),
            created,
            owned_by: "euhedral".to_owned(),
        }
    }
}

impl ModelList {
    /// A listing of the one served model.
    pub fn of(model: Model) -> ModelList {
        ModelList {
            object: "list".to_owned(),
            data: vec![model],
        }
    }
}

impl ToJson for Model {
    fn to_json(&self) -> JsonValue {
        object([
            ("id", text(&self.id)),
            ("object", text(&self.object)),
            ("created", int(self.created)),
            ("owned_by", text(&self.owned_by)),
        ])
    }
}

impl ToJson for ModelList {
    fn to_json(&self) -> JsonValue {
        object([("object", text(&self.object)), ("data", list(&self.data))])
    }
}

#[cfg(test)]
#[path = "../tests/unit/served_model.rs"]
mod tests;
