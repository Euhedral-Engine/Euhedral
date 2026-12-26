//! Qwen4 text chat framing. Ordinary parts use isolated BPE segments, and only the protocol inserts control IDs.

use crate::Tokenizer;
use crate::error::TokenizerError;
use crate::template::{ContentPart, Effort, Message, TemplateInput, TemplateOptions};

pub(crate) const BASE_TOKENS: u32 = 248_044;
pub(crate) const VOCABULARY_SIZE: u32 = 248_320;
pub(crate) const EOS_ID: u32 = 248_044;
const IM_START_ID: u32 = 248_045;
pub(crate) const IM_END_ID: u32 = 248_046;
const THINK_START_ID: u32 = 248_068;
pub const THINK_END_ID: u32 = 248_069;

/// Whether the ID occupies a Qwen4 control or reserved slot.
pub fn is_control_id(id: u32) -> bool {
    (BASE_TOKENS..VOCABULARY_SIZE).contains(&id)
}

pub(crate) const EXPRESSION: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(crate) const SCAFFOLD: [(&str, u32); 7] = [
    ("<|endoftext|>", EOS_ID),
    ("<|im_start|>", IM_START_ID),
    ("<|im_end|>", IM_END_ID),
    ("<tool_call>", 248_058),
    ("</tool_call>", 248_059),
    ("<think>", THINK_START_ID),
    ("</think>", THINK_END_ID),
];

struct Prompt<'a> {
    tokenizer: &'a Tokenizer,
    ids: Vec<u32>,
}

impl Prompt<'_> {
    fn text(&mut self, text: &str) -> Result<(), TokenizerError> {
        self.ids.extend(self.tokenizer.encode(text)?);
        Ok(())
    }

    fn role(&mut self, label: &str) -> Result<(), TokenizerError> {
        self.ids.push(IM_START_ID);
        self.text(label)
    }

    fn end(&mut self) -> Result<(), TokenizerError> {
        self.ids.push(IM_END_ID);
        self.text("\n")
    }

    fn parts(&mut self, parts: &[ContentPart]) -> Result<(), TokenizerError> {
        for ContentPart::Text(text) in parts {
            self.text(text)?;
        }
        Ok(())
    }

    fn assistant(&mut self, parts: &[ContentPart], reasoning: &str) -> Result<(), TokenizerError> {
        self.role("assistant\n")?;
        self.ids.push(THINK_START_ID);
        self.text(trim(reasoning))?;
        self.ids.push(THINK_END_ID);
        let first = parts.iter().position(|ContentPart::Text(text)| !trim(text).is_empty());
        let last = parts.iter().rposition(|ContentPart::Text(text)| !trim(text).is_empty());
        if let (Some(first), Some(last)) = (first, last) {
            for (index, ContentPart::Text(text)) in parts.iter().enumerate().take(last + 1).skip(first) {
                let text = if index == first {
                    text.trim_start_matches(whitespace)
                } else {
                    text
                };
                let text = if index == last {
                    text.trim_end_matches(whitespace)
                } else {
                    text
                };
                self.text(text)?;
            }
        }
        self.end()
    }
}

fn whitespace(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\u{1c}'..='\u{1f}')
}

fn trim(text: &str) -> &str {
    text.trim_matches(whitespace)
}

/// The Qwen4 chat prompt including its generation prefill. Tools use a separate protocol and are refused here.
pub fn encode_chat(
    tokenizer: &Tokenizer,
    input: &TemplateInput,
    options: &TemplateOptions,
) -> Result<Vec<u32>, TokenizerError> {
    if !tokenizer.is_qwen4() {
        return Err(TokenizerError::unsupported(
            "Qwen4 chat requires its ordinary BPE tokenizer",
        ));
    }
    if !input.tools.is_empty()
        || input.messages.iter().any(|message| match message {
            Message::Assistant(assistant) => !assistant.tool_calls.is_empty(),
            Message::Tool(_) => true,
            _ => false,
        })
    {
        return Err(TokenizerError::unsupported("Qwen4 text chat does not serve tools"));
    }
    let effort = match options.effort {
        None => "off",
        Some(Effort::Low) => "low",
        Some(Effort::High) => "high",
        Some(Effort::XHigh) => "xhigh",
        Some(Effort::Medium) => return Err(TokenizerError::unsupported("Qwen4 reasoning effort cannot be medium")),
    };
    let mut prompt = Prompt {
        tokenizer,
        ids: Vec::new(),
    };
    prompt.role("system\n")?;
    prompt.text(&format!("Reasoning effort is set to {effort}."))?;
    prompt.end()?;
    let last_user = input
        .messages
        .iter()
        .rposition(|message| matches!(message, Message::User(_)));
    for (index, message) in input.messages.iter().enumerate() {
        match message {
            Message::System(parts) => {
                prompt.role("system\n")?;
                prompt.parts(parts)?;
                prompt.end()?;
            }
            Message::User(parts) => {
                prompt.role("user\n")?;
                prompt.parts(parts)?;
                prompt.end()?;
            }
            Message::Assistant(assistant) => {
                let reasoning = if !options.preserve_thinking && last_user.is_some_and(|last| index < last) {
                    ""
                } else {
                    &assistant.reasoning
                };
                prompt.assistant(&assistant.content, reasoning)?;
            }
            Message::Tool(_) => {
                return Err(TokenizerError::unsupported(
                    "Qwen4 text chat does not serve tool results",
                ));
            }
        }
    }
    prompt.role("assistant\n")?;
    prompt.ids.push(THINK_START_ID);
    if options.effort.is_none() {
        prompt.ids.push(THINK_END_ID);
    }
    Ok(prompt.ids)
}
