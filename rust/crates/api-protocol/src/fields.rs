//! Reading the members of a request's JSON object and the names a request gives.

use crate::error::ApiError;
use crate::json::JsonValue;

/// A member of an object that is present and not null.
pub(crate) fn member<'a>(object: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    object.get(key).filter(|value| **value != JsonValue::Null)
}

/// The first member of `object` whose name is not in `known` is an unrecognized argument at `path`.
pub(crate) fn check_keys(object: &JsonValue, known: &[&str], path: &str) -> Result<(), ApiError> {
    if let JsonValue::Object(members) = object {
        for (key, _) in members {
            if !known.contains(&key.as_str()) {
                return Err(ApiError::unrecognized_argument(&format!("{path}.{key}")));
            }
        }
    }
    Ok(())
}

/// OpenAI's function-name rule, which every surface's tools follow: 1-64 of `a-z`, `A-Z`, `0-9`, `_` and `-`.
pub(crate) fn is_function_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

#[cfg(test)]
#[path = "../tests/unit/fields.rs"]
mod tests;
