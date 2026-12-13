use std::sync::Arc;

use crate::error::TokenizerError;
use crate::lossy::decode_lossy;

/// What the vocabulary holds for one token ID.
#[derive(Debug, Clone)]
pub(crate) enum Piece {
    /// The ID is unused.
    Absent,
    /// An ordinary token: the bytes it stands for.
    Bytes(Box<[u8]>),
    /// An added token (special or not): decoded as its own spelling.
    Control(Box<str>),
}

/// Turns generated token IDs into text, holding back an incomplete UTF-8 suffix until the next token completes it.
///
/// Created by [`Tokenizer::decode_stream`](crate::Tokenizer::decode_stream). It shares the vocabulary with the
/// tokenizer and outlives it, so a listener may own one. Everything a token adds is emitted as
/// soon as it is complete text; a control token first flushes the held bytes, so an invalid suffix before it becomes
/// U+FFFD rather than waiting. [`TokenStream::finish`] flushes the rest the same way.
#[derive(Debug)]
pub struct TokenStream {
    pieces: Arc<[Piece]>,
    pending: Vec<u8>,
}

impl TokenStream {
    pub(crate) fn new(pieces: Arc<[Piece]>) -> TokenStream {
        TokenStream {
            pieces,
            pending: Vec::new(),
        }
    }

    /// Appends one token and returns the complete text it finishes (possibly empty).
    pub fn push(&mut self, id: u32) -> Result<String, TokenizerError> {
        let piece = usize::try_from(id)
            .ok()
            .and_then(|index| self.pieces.get(index))
            .ok_or(TokenizerError::UnknownToken(id))?;
        match piece {
            Piece::Absent => Err(TokenizerError::UnknownToken(id)),
            Piece::Control(text) => {
                let mut output = flush(&mut self.pending);
                output.push_str(text);
                Ok(output)
            }
            Piece::Bytes(bytes) => {
                self.pending.extend_from_slice(bytes);
                Ok(emit_complete(&mut self.pending))
            }
        }
    }

    /// Appends a chunk of tokens and returns the text they complete.
    pub fn push_all(&mut self, ids: &[u32]) -> Result<String, TokenizerError> {
        let mut output = String::new();
        for id in ids {
            output.push_str(&self.push(*id)?);
        }
        Ok(output)
    }

    /// Ends the stream: a truncated UTF-8 suffix becomes U+FFFD.
    pub fn finish(mut self) -> String {
        flush(&mut self.pending)
    }
}

fn flush(pending: &mut Vec<u8>) -> String {
    let text = decode_lossy(pending);
    pending.clear();
    text
}

fn emit_complete(pending: &mut Vec<u8>) -> String {
    let safe = complete_utf8_length(pending);
    if safe == 0 {
        return String::new();
    }
    let text = decode_lossy(&pending[..safe]);
    pending.drain(..safe);
    text
}

/// The length of the longest prefix of `bytes` that no later byte can change: whole characters, and bytes that can
/// never start or continue a character (those decode to U+FFFD at once). A suffix that may still become a character
/// is held back.
fn complete_utf8_length(bytes: &[u8]) -> usize {
    let mut offset = 0;
    while offset < bytes.len() {
        let expected = match bytes[offset] {
            0x00..=0x7f => 1,
            0xc2..=0xdf => 2,
            0xe0..=0xef => 3,
            0xf0..=0xf4 => 4,
            _ => 1,
        };
        if expected == 1 {
            offset += 1;
            continue;
        }
        let available = bytes.len() - offset;
        let mut continuations = 0;
        while continuations < expected - 1 && continuations + 1 < available {
            if !(0x80..=0xbf).contains(&bytes[offset + continuations + 1]) {
                break;
            }
            continuations += 1;
        }
        if continuations < expected - 1 {
            if continuations == available - 1 {
                return offset;
            }
            offset += 1;
            continue;
        }
        offset += expected;
    }
    offset
}

#[cfg(test)]
#[path = "../tests/unit/stream.rs"]
mod tests;
