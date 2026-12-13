//! Lossy UTF-8 decoding with the replacement rules of the JDK's `new String(bytes, UTF_8)`.
//!
//! Rust's [`String::from_utf8_lossy`] replaces the maximal invalid prefix of a sequence, and so does the JDK, with one
//! difference: the JDK treats a surrogate encoding (lead byte `ED` followed by `A0..=BF`) as one malformed unit,
//! replacing the two bytes `ED xx`, or all three of `ED xx yy` when `yy` is a continuation byte, with a single U+FFFD.
//! Streamed text must follow the JDK rule character for character, so every lossy decode goes through here.

use std::str;

/// The U+FFFD the JDK emits for malformed input.
const REPLACEMENT: char = '\u{fffd}';

/// `bytes` as text, each malformed unit replaced by one U+FFFD, exactly as the JDK's UTF-8 decoder does.
pub(crate) fn decode_lossy(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len());
    let mut rest = bytes;
    while !rest.is_empty() {
        match str::from_utf8(rest) {
            Ok(valid) => {
                output.push_str(valid);
                break;
            }
            Err(error) => {
                let (valid, bad) = rest.split_at(error.valid_up_to());
                // The prefix is valid by the error's contract; the fallback keeps the library free of unwraps.
                output.push_str(str::from_utf8(valid).unwrap_or_default());
                output.push(REPLACEMENT);
                let consumed = match bad {
                    [0xed, 0xa0..=0xbf, 0x80..=0xbf, ..] => 3,
                    [0xed, 0xa0..=0xbf, ..] => 2,
                    _ => error.error_len().unwrap_or(bad.len()),
                };
                rest = &bad[consumed..];
            }
        }
    }
    output
}

#[cfg(test)]
#[path = "../tests/unit/lossy.rs"]
mod tests;
