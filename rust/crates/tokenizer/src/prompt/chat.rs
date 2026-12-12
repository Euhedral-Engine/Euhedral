//! The chat prompt corpus, generator `euhedral-chat-v2`.
//!
//! Real instructions in the model's chat template with thinking disabled, so generation behaves like a served request.
//! A target gets one prompt per task. When it leaves room, a prompt quotes the longest paragraph-aligned prefix of a
//! frozen document that keeps it within the target, and its task refers to that document; otherwise it carries a
//! standalone task. The document is a snapshot of repository documents and sources of
//! about 60K tokens, so 16K and 32K prompts are real long contexts. The token count is at most the target. Every task
//! asks for long-form output.

use crate::TokenizerError;

use super::{Built, PromptError};

pub const GENERATOR: &str = "euhedral-chat-v2";

/// The least document a prompt quotes; shorter targets use standalone tasks.
const MIN_DOCUMENT_TOKENS: usize = 64;

/// The tasks of one target; iteration `i` takes task `i` modulo this.
pub const TASKS: usize = 4;

const DOCUMENT_TASKS: [&str; TASKS] = [
    "Summarize the document above in detail, section by section.",
    "Write a Java implementation of the main mechanism the document above describes, with comments explaining each \
     part.",
    "List the design decisions in the document above and explain the trade-off behind each one.",
    "Write a tutorial for a new engineer that explains the ideas in the document above, with examples.",
];

const STANDALONE_TASKS: [&str; TASKS] = [
    "Write a Java class that implements an LRU cache, with comments, and explain how it works.",
    "Explain in detail how a CPU executes an instruction, from fetch to write-back.",
    "Write a Python script that reads a CSV file of sales and prints totals per month, then explain it line by line.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
];

/// The frozen document, read from the benchmark's resources.
pub const DOCUMENT: &str = include_str!("../../../../resources/bench/chat-corpus-v1-document.md");

/// Builds every task's prompt text for `target_tokens`, in task order: the
/// target is refused when any task's standalone prompt is above it, not only the one an iteration runs.
pub fn build_all<C>(target_tokens: usize, count: C) -> Result<Vec<Built>, PromptError>
where
    C: FnMut(&str) -> Result<usize, TokenizerError>,
{
    build_all_from(target_tokens, DOCUMENT, count)
}

/// As [`build_all`], quoting `document`.
pub fn build_all_from<C>(target_tokens: usize, document: &str, mut count: C) -> Result<Vec<Built>, PromptError>
where
    C: FnMut(&str) -> Result<usize, TokenizerError>,
{
    (0..TASKS)
        .map(|task| build_from(task, target_tokens, document, &mut count))
        .collect()
}

/// Builds task `task`'s prompt text for `target_tokens`; `count` is the number of tokens a text encodes to.
pub fn build<C>(task: usize, target_tokens: usize, count: C) -> Result<Built, PromptError>
where
    C: FnMut(&str) -> Result<usize, TokenizerError>,
{
    build_from(task, target_tokens, DOCUMENT, count)
}

/// As [`build`], quoting `document`. A checkout may hold the document with CRLF line endings; prompts are built from
/// its LF form so they, and their hashes, are the same on every platform.
pub fn build_from<C>(task: usize, target_tokens: usize, document: &str, mut count: C) -> Result<Built, PromptError>
where
    C: FnMut(&str) -> Result<usize, TokenizerError>,
{
    if target_tokens == 0 {
        return Err(PromptError::ZeroTarget);
    }
    let document = document.replace("\r\n", "\n");
    let paragraphs = paragraphs(&document);
    let task = task % TASKS;

    let standalone = chat(None, STANDALONE_TASKS[task]);
    let standalone_tokens = count(&standalone)?;
    if standalone_tokens > target_tokens {
        return Err(PromptError::TargetTooSmall {
            target: target_tokens,
            shortest: standalone_tokens,
        });
    }
    let instruction = DOCUMENT_TASKS[task];
    if count(&chat(Some(paragraphs[0]), instruction))? > target_tokens {
        return Ok(Built {
            text: standalone,
            tokens: standalone_tokens,
        });
    }
    let mut low = 1;
    let mut high = paragraphs.len();
    while low < high {
        let middle = (low + high).div_ceil(2);
        if count(&chat(Some(&paragraphs[..middle].join("\n\n")), instruction))? <= target_tokens {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let quoted = chat(Some(&paragraphs[..low].join("\n\n")), instruction);
    let quoted_tokens = count(&quoted)?;
    if quoted_tokens.saturating_sub(standalone_tokens) >= MIN_DOCUMENT_TOKENS {
        Ok(Built {
            text: quoted,
            tokens: quoted_tokens,
        })
    } else {
        Ok(Built {
            text: standalone,
            tokens: standalone_tokens,
        })
    }
}

/// The document's paragraphs as `split("\n\n")` yields them: trailing empty ones are dropped.
fn paragraphs(document: &str) -> Vec<&str> {
    let mut paragraphs: Vec<&str> = document.split("\n\n").collect();
    while paragraphs.len() > 1 && paragraphs.last() == Some(&"") {
        paragraphs.pop();
    }
    paragraphs
}

fn chat(document: Option<&str>, task: &str) -> String {
    let user = match document {
        Some(document) => format!("Here is a document:\n\n{document}\n\n{task}"),
        None => task.to_string(),
    };
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
}

#[cfg(test)]
#[path = "../../tests/unit/prompt/chat.rs"]
mod tests;
