//! How a prompt is cut into the quanta of its prefill. Only the last chunk scores its final row.

use euhedral_inference_model::flash_config::LARGEST_PREFILL_CHUNK_TOKENS;
use euhedral_inference_model::residency::layout::PAGE_TOKENS;

use super::FlashError;
use super::step::MIDDLE_BUCKET;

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
    let base = LARGEST_PREFILL_CHUNK_TOKENS as usize;
    let small = MIDDLE_BUCKET as usize;
    let widened = chunk > base;
    let base_tail = tokens % base;
    // Keep a short final quantum on its original graph. A wide partition borrows a page to keep any new tail
    // on the full prefill graph.
    let bulk = if widened && tokens > base && base_tail <= small {
        tokens - base_tail
    } else {
        tokens
    };
    let split = bulk != tokens;
    let mut chunks = Vec::with_capacity(bulk.div_ceil(chunk) + usize::from(split));
    let mut start = 0;
    while start < bulk {
        let left = bulk - start;
        let rows = if widened && left > chunk && left - chunk <= small {
            chunk - PAGE_TOKENS as usize
        } else {
            left.min(chunk)
        };
        let end = start + rows;
        chunks.push(PromptChunk {
            start,
            rows,
            scores: end == tokens,
        });
        start = end;
    }
    if split {
        chunks.push(PromptChunk {
            start: bulk,
            rows: base_tail,
            scores: true,
        });
    }
    Ok(chunks)
}

#[cfg(test)]
#[path = "../../tests/unit/flash/chunks.rs"]
mod tests;
