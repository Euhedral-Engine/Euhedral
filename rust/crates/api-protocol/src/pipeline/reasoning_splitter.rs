//! Splits output that opens inside the model's think block into reasoning and answer at `</think>`.

use crate::pipeline::text_space::{held_tag_prefix, strip_leading_space, trailing_space_start};

/// The end of the think block.
pub const THINK_END: &str = "</think>";

/// One part of the split output, in generation order: all reasoning, then all answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Split {
    Reasoning(String),
    Answer(String),
}

/// Inverts the template's `'<think>\n' + reasoning|trim + '\n</think>\n\n' + content`: the reasoning is trimmed and
/// the answer's leading whitespace dropped. Reasoning text that could still be part of `</think>`, or whitespace
/// that could still precede it, is held until the next chunk decides it, so reasoning streams in order with at
/// most that much delay. Without a `</think>` the block never closes: [`finish`](Self::finish) releases the held
/// reasoning and the answer stays empty.
#[derive(Debug, Default)]
pub struct ReasoningSplitter {
    held: String,
    answering: bool,
    reasoning_started: bool,
    answer_started: bool,
}

impl ReasoningSplitter {
    pub fn new() -> Self {
        Self::default()
    }

    /// True once `</think>` has been generated.
    pub fn answering(&self) -> bool {
        self.answering
    }

    /// Takes the next chunk of output and appends the parts it settles to `out`.
    pub fn accept(&mut self, chunk: &str, out: &mut Vec<Split>) {
        if self.answering {
            self.answer(chunk, out);
            return;
        }
        self.held.push_str(chunk);
        if let Some(end) = self.held.find(THINK_END) {
            let reasoning = self.held[..trailing_space_start(&self.held, end)].to_string();
            self.reasoning(&reasoning, out);
            let rest = self.held[end + THINK_END.len()..].to_string();
            self.held.clear();
            self.answering = true;
            self.answer(&rest, out);
            return;
        }
        let limit = self.held.len() - held_tag_prefix(&self.held, THINK_END);
        let safe = trailing_space_start(&self.held, limit);
        let reasoning = self.held[..safe].to_string();
        self.held.drain(..safe);
        self.reasoning(&reasoning, out);
    }

    pub(super) fn close_by_id(&mut self) {
        self.answering = true;
    }

    /// Generation ended: what is held is reasoning that never reached `</think>`, less its trailing whitespace.
    pub fn finish(&mut self, out: &mut Vec<Split>) {
        if !self.answering {
            let reasoning = self.held[..trailing_space_start(&self.held, self.held.len())].to_string();
            self.reasoning(&reasoning, out);
        }
        self.held.clear();
    }

    fn reasoning(&mut self, text: &str, out: &mut Vec<Split>) {
        let text = if self.reasoning_started {
            text
        } else {
            strip_leading_space(text)
        };
        if text.is_empty() {
            return;
        }
        self.reasoning_started = true;
        out.push(Split::Reasoning(text.to_string()));
    }

    fn answer(&mut self, text: &str, out: &mut Vec<Split>) {
        let text = if self.answer_started {
            text
        } else {
            strip_leading_space(text)
        };
        if text.is_empty() {
            return;
        }
        self.answer_started = true;
        out.push(Split::Answer(text.to_string()));
    }
}

#[cfg(test)]
#[path = "../../tests/unit/pipeline/reasoning_splitter.rs"]
mod tests;
