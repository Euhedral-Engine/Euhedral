//! How a prompt is cut into the quanta of its prefill (the prompt loop): full chunks of the planner's
//! prefill chunk first, the remainder last. Only the last chunk scores its final row; the others run for their state
//! alone.

use super::FlashError;

const OP: &str = "prompt chunks";

/// One chunk of a prompt: where it starts in the prompt, how many rows it has and whether it scores its last row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptChunk {
    pub start: usize,
    pub rows: usize,
    pub scores: bool,
}

/// The chunks of a prompt of `tokens` tokens for chunks of at most `chunk` rows, in order. A prompt without a token,
/// or a chunk of no rows, is refused with the value.
pub fn prompt_chunks(tokens: usize, chunk: usize) -> Result<Vec<PromptChunk>, FlashError> {
    if tokens == 0 {
        return Err(FlashError::refused(OP, "a prompt of 0 tokens".to_owned()));
    }
    if chunk == 0 {
        return Err(FlashError::refused(OP, "a chunk of 0 rows".to_owned()));
    }
    let count = tokens.div_ceil(chunk);
    Ok((0..count)
        .map(|index| {
            let start = index * chunk;
            PromptChunk {
                start,
                rows: chunk.min(tokens - start),
                scores: index + 1 == count,
            }
        })
        .collect())
}

#[cfg(test)]
#[path = "../../tests/unit/flash/chunks.rs"]
mod tests;
