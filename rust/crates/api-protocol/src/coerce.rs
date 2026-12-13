//! How a request's typed scalar fields read the JSON value they are given, with the conversions a lenient JSON
//! reader makes: numbers from numeric text and from fractional numbers (truncated), booleans from integers and
//! `true`/`false` text, strings from numbers and booleans. Text that is empty, blank or `null` reads as an absent
//! value. Anything else that does not fit is an unparsable body.
//!
//! Each function returns `Ok(None)` for a null or absent-like value, `Ok(Some(_))` for a value read, and the
//! unparsable-body error for a value that cannot be read.

use crate::error::ApiError;
use crate::json::JsonValue;

/// True for text that reads as no value: empty, all of at most U+0020, or `null` once trimmed.
fn reads_as_absent(text: &str) -> bool {
    text.chars().all(|character| character <= ' ') || text.trim() == "null"
}

/// The text without the leading and trailing characters of at most U+0020.
fn trimmed(text: &str) -> &str {
    text.trim_matches(|character: char| character <= ' ')
}

fn unreadable<T>() -> Result<Option<T>, ApiError> {
    Err(ApiError::unparsable_body())
}

/// A 64-bit integer: integer literals in range; fractional numbers truncated toward zero when in range; text of an
/// optionally signed run of digits, trimmed.
pub fn long(value: &JsonValue) -> Result<Option<i64>, ApiError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Integer(digits) => digits.as_str().parse::<i64>().map(Some).or_else(|_| unreadable()),
        JsonValue::Float(number) => {
            // 2^63 is the first double above i64::MAX.
            if number.is_finite() && *number >= -9_223_372_036_854_775_808.0 && *number < 9_223_372_036_854_775_808.0 {
                Ok(Some(number.trunc() as i64))
            } else {
                unreadable()
            }
        }
        JsonValue::String(text) => {
            if reads_as_absent(text) {
                return Ok(None);
            }
            let digits = trimmed(text);
            let digits = digits.strip_prefix('+').unwrap_or(digits);
            if digits
                .strip_prefix('-')
                .unwrap_or(digits)
                .bytes()
                .all(|byte| byte.is_ascii_digit())
            {
                digits.parse::<i64>().map(Some).or_else(|_| unreadable())
            } else {
                unreadable()
            }
        }
        _ => unreadable(),
    }
}

/// A 32-bit integer, read as [`long`] and then required to be in range.
pub fn integer(value: &JsonValue) -> Result<Option<i32>, ApiError> {
    match long(value)? {
        None => Ok(None),
        Some(number) => i32::try_from(number).map(Some).or_else(|_| unreadable()),
    }
}

/// A double: any number (an integer literal of any size, or a float, infinite when out of range); text of a decimal
/// number, optionally with a trailing `d`, `D`, `f` or `F`, or one of `NaN`, `Infinity`, `INF` with a sign, trimmed.
pub fn double(value: &JsonValue) -> Result<Option<f64>, ApiError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Integer(digits) => digits.as_str().parse::<f64>().map(Some).or_else(|_| unreadable()),
        JsonValue::Float(number) => Ok(Some(*number)),
        JsonValue::String(text) => {
            if reads_as_absent(text) {
                return Ok(None);
            }
            let text = trimmed(text);
            match text {
                "Infinity" | "INF" | "+Infinity" | "+INF" => return Ok(Some(f64::INFINITY)),
                "-Infinity" | "-INF" => return Ok(Some(f64::NEG_INFINITY)),
                "NaN" => return Ok(Some(f64::NAN)),
                _ => {}
            }
            let number = text.strip_suffix(['d', 'D', 'f', 'F']).unwrap_or(text);
            let plain = number
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'));
            match number.parse::<f64>() {
                Ok(parsed) if plain => Ok(Some(parsed)),
                _ => unreadable(),
            }
        }
        _ => unreadable(),
    }
}

/// A boolean: `true` and `false`; an integer literal (zero is false, any other true); text that is `true`, `True`,
/// `TRUE`, `false`, `False` or `FALSE`, trimmed. Fractional numbers are not read.
pub fn boolean(value: &JsonValue) -> Result<Option<bool>, ApiError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Bool(flag) => Ok(Some(*flag)),
        JsonValue::Integer(digits) => Ok(Some(digits.as_str() != "0")),
        JsonValue::String(text) => {
            if reads_as_absent(text) {
                return Ok(None);
            }
            match trimmed(text) {
                "true" | "True" | "TRUE" => Ok(Some(true)),
                "false" | "False" | "FALSE" => Ok(Some(false)),
                _ => unreadable(),
            }
        }
        _ => unreadable(),
    }
}

/// A string: text as it is; a number or boolean as its text. Arrays and objects are not read.
pub fn string(value: &JsonValue) -> Result<Option<String>, ApiError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::String(text) => Ok(Some(text.clone())),
        JsonValue::Bool(_) | JsonValue::Integer(_) | JsonValue::Float(_) => Ok(Some(value.to_compact_string())),
        _ => unreadable(),
    }
}

/// An array of values; a single value in place of an array is not read.
pub fn array(value: &JsonValue) -> Result<Option<Vec<JsonValue>>, ApiError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::Array(items) => Ok(Some(items.clone())),
        _ => unreadable(),
    }
}

#[cfg(test)]
#[path = "../tests/unit/coerce.rs"]
mod tests;
