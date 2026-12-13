//! The reference writer: the logits of a model over a text, written as a `.kld` file ([`euhedral_inference_quantization::kld`]) that the scorer
//! and the allocation search read.
//!
//! The text is tokenized without a start token and cut into consecutive chunks of `context` tokens. Each chunk is
//! forced through the model: its first `context / 2 + 1` tokens are the prefix, and the logits row that predicts each
//! of the next `context - 1 - context / 2` tokens becomes one record (see [`encode_record`]).
//!
//! The file is written in place as `OUT.partial`, of its final size, with an 8-byte count of the chunks that are
//! complete after the last record ([`partial`]). A run that stops carries on after the last complete chunk when it
//! starts again on the same tokens; finishing cuts the count off and renames the file to `OUT`. [`run`] drives the
//! chunks on a [`Forcer`] (the engine) and writes the rows from frames of the `host` runtime.

pub mod partial;
pub mod run;

use std::io;
use std::path::Path;

use euhedral_inference_tokenizer::{Tokenizer, read_artifact_tokenizer};
use thiserror::Error;

pub use partial::{Mark, Partial, RowFile};
pub use run::{DEFAULT_BATCH, DEFAULT_ROWS, Forcer, Options, Written, write};

use euhedral_inference_quantization::kld::FLOOR;
use euhedral_inference_quantization::resume::ResumeError;
use euhedral_inference_quantization::tokenizer_files::read_checkpoint_tokenizer;

/// The smallest context a reference can have: a prefix, and at least one forced token.
pub const MIN_CONTEXT: usize = 4;

/// What stops a reference from being written.
#[derive(Debug, Error)]
pub enum ReferenceError {
    /// The request cannot be run: nothing was written.
    #[error("{0}")]
    Refused(String),
    /// A partial file belongs to other tokens, another context or another vocabulary.
    #[error("{0} was started for other tokens, another context or vocabulary; remove it to start again")]
    Mismatch(String),
    /// The engine did not force a chunk.
    #[error("the model run failed: {0}")]
    Engine(String),
    #[error("{0}")]
    Io(String),
    #[error(transparent)]
    File(#[from] ResumeError),
}

impl ReferenceError {
    fn io(context: &str, error: &io::Error) -> ReferenceError {
        ReferenceError::Io(format!("{context}: {error}"))
    }
}

/// The bytes of one record: the log-softmax of a row of BF16 logits as llama.cpp stores it. The row is clamped below
/// at `low = max(min, max - 16)`; with `lse = ln(sum exp(logit - max))` the record holds `scale = (max - low) / 65535`
/// and `minimum = low - max - lse` as f32, then a code per vocabulary entry, `rint((max(logit, low) - low) / scale)`,
/// padded to an even count. The log-probability of entry `i` is `scale * code[i] + minimum`.
pub fn encode_record(logits: &[u8]) -> Vec<u8> {
    let values: Vec<f32> = logits
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| f32::from_bits(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16))
        .collect();
    let (mut max, mut min) = (values[0], values[0]);
    for &value in &values {
        max = max.max(value);
        min = min.min(value);
    }
    let low = min.max(max + FLOOR as f32);
    let mut sum = 0.0f64;
    for &value in &values {
        sum += f64::from(value - max).exp();
    }
    let log_sum_exp = sum.ln() as f32;
    let scale = (max - low) / 65535.0;
    let minimum = low - max - log_sum_exp;
    let inverse = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let mut record = Vec::with_capacity(8 + 2 * (2 * values.len().div_ceil(2)));
    record.extend_from_slice(&scale.to_le_bytes());
    record.extend_from_slice(&minimum.to_le_bytes());
    for &value in &values {
        let code = (inverse * (value.max(low) - low)).round_ties_even() as i32;
        record.extend_from_slice(&(code.clamp(0, 65535) as u16).to_le_bytes());
    }
    // The count is padded to an even number of codes.
    record.resize(8 + 2 * (2 * values.len().div_ceil(2)), 0);
    record
}

/// `tokens` as consecutive chunks of `context` tokens, `limit` of them when `limit` is positive, else as many whole
/// chunks as there are.
pub fn split_chunks(tokens: &[u32], context: usize, limit: usize) -> Result<Vec<Vec<u32>>, ReferenceError> {
    if context < MIN_CONTEXT {
        return Err(ReferenceError::Refused(format!(
            "the context is at least {MIN_CONTEXT} tokens"
        )));
    }
    let whole = tokens.len() / context;
    if limit > whole {
        return Err(ReferenceError::Refused(format!(
            "{limit} chunks need {} tokens, the text has {}",
            limit.saturating_mul(context),
            tokens.len()
        )));
    }
    let count = if limit > 0 { limit } else { whole };
    if count < 1 {
        return Err(ReferenceError::Refused(format!(
            "the text has {} tokens, fewer than one chunk of {context}",
            tokens.len()
        )));
    }
    Ok((0..count)
        .map(|chunk| tokens[chunk * context..(chunk + 1) * context].to_vec())
        .collect())
}

/// Fails on the first token `is_control` names, unless the text may hold them: llama.cpp reads the spelling of a
/// control token as plain text, so a text that holds one is refused rather than tokenized another way.
pub fn refuse_control(
    tokens: &[u32],
    is_control: impl Fn(u32) -> bool,
    spelling: impl Fn(u32) -> String,
) -> Result<(), ReferenceError> {
    match tokens.iter().find(|token| is_control(**token)) {
        Some(token) => Err(ReferenceError::Refused(format!(
            "the text holds the control token {}; pass --parse-special to make it one token",
            spelling(*token)
        ))),
        None => Ok(()),
    }
}

/// The chunks of `text` as the tokenizer at `tokenizer` makes them: a checkpoint directory (its tokenizer files, as
/// `package-tokenizer` reads them) or an artifact (its tokenizer section). Reads synchronously: call it on a thread
/// that may wait, before the engine starts.
pub fn tokenize(
    tokenizer: &Path,
    text: &str,
    context: usize,
    limit: usize,
    parse_special: bool,
) -> Result<Vec<Vec<u32>>, ReferenceError> {
    let tokenizer = read_tokenizer(tokenizer).map_err(ReferenceError::Refused)?;
    chunk_text(&tokenizer, text, context, limit, parse_special)
}

/// The tokenizer at `path`: a checkpoint directory (its tokenizer files, as `package-tokenizer` reads them) or an
/// artifact (its tokenizer section). Reads synchronously: call it on a thread that may wait, before the engine starts.
pub fn read_tokenizer(path: &Path) -> Result<Tokenizer, String> {
    if path.is_dir() {
        read_checkpoint_tokenizer(path).map_err(|error| error.to_string())
    } else {
        read_artifact_tokenizer(path).map_err(|error| error.to_string())
    }
}

/// The chunks of `text` as `tokenizer` makes them.
pub fn chunk_text(
    tokenizer: &Tokenizer,
    text: &str,
    context: usize,
    limit: usize,
    parse_special: bool,
) -> Result<Vec<Vec<u32>>, ReferenceError> {
    let tokens = tokenizer
        .encode(text)
        .map_err(|error| ReferenceError::Refused(error.to_string()))?;
    if !parse_special {
        refuse_control(
            &tokens,
            |token| tokenizer.is_control_token(token),
            |token| tokenizer.control_token_text(token).unwrap_or_default().to_owned(),
        )?;
    }
    split_chunks(&tokens, context, limit)
}

#[cfg(test)]
#[path = "../../tests/unit/reference.rs"]
mod tests;
