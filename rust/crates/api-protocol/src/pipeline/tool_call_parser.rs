//! Splits decoded model output into assistant text and the checkpoint's `<tool_call>` blocks.

use std::collections::BTreeSet;

use crate::ToolDefinition;
#[cfg(test)]
use crate::json::JsonInteger;
use crate::json::{JsonValue, put};
use crate::pipeline::text_space::{held_tag_prefix, is_block_space, trailing_space_start};

const CALL_START: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";
const FUNCTION_START: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER_START: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";

/// A complete call: the function's name and its arguments as a compact JSON object.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: String,
}

/// Parsed output in generation order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolEvent {
    Content(String),
    Call(ToolCall),
}

/// The model's output claims to be a tool call but is not one this request can accept; the message says why.
///
/// A message that quotes the start of a value ends in `...'`. When the quote was cut inside a character, `cut` is the
/// high surrogate that was left alone: a message cannot hold it, so it is left out of the text and written back just
/// before that `...'` when the message is written as JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MalformedToolCall {
    pub message: String,
    pub cut: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Content,
    Call,
    BetweenCalls,
    /// The single call a request without parallel calls allows is complete; everything after it is discarded.
    Done,
}

/// The format is the inverse of the template's assistant rendering:
/// `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>`.
/// A block is parsed only once its closing tag has arrived, so every emitted call is complete and its arguments are
/// a valid JSON object. Text that could still begin a `<tool_call>` tag, and whitespace that could still precede
/// one, is held back until the next chunk decides it.
#[derive(Debug)]
pub struct ToolCallParser {
    callable: Vec<ToolDefinition>,
    parallel: bool,
    /// A required or named choice: the grammar forces a call, so an answer without one is malformed.
    requires_call: bool,
    buffer: String,
    state: State,
    calls: usize,
}

impl ToolCallParser {
    pub fn new(callable: Vec<ToolDefinition>, parallel: bool, requires_call: bool) -> Self {
        Self {
            callable,
            parallel,
            requires_call,
            buffer: String::new(),
            state: State::Content,
            calls: 0,
        }
    }

    /// The number of complete calls so far.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Takes the next chunk and appends what it settles to `out`; events before a failure stay in `out`.
    pub fn accept(&mut self, chunk: &str, out: &mut Vec<ToolEvent>) -> Result<(), MalformedToolCall> {
        self.buffer.push_str(chunk);
        self.drain(out)
    }

    /// Releases held-back text once generation has ended. After a stop token an unfinished call is malformed; after
    /// an exhausted budget it is truncated output and is dropped.
    pub fn finish(&mut self, stop_token_reached: bool, out: &mut Vec<ToolEvent>) -> Result<(), MalformedToolCall> {
        self.drain(out)?;
        if self.state == State::Content {
            if self.requires_call && self.calls == 0 && stop_token_reached {
                return Err(malformed("the model did not make the required function call"));
            }
            if !self.buffer.is_empty() {
                out.push(ToolEvent::Content(self.buffer.clone()));
            }
        } else if stop_token_reached && (self.state == State::Call || !self.buffer.is_empty()) {
            return Err(malformed("generation ended inside a tool call"));
        }
        self.buffer.clear();
        Ok(())
    }

    fn drain(&mut self, out: &mut Vec<ToolEvent>) -> Result<(), MalformedToolCall> {
        loop {
            match self.state {
                State::Content => {
                    let Some(start) = self.buffer.find(CALL_START) else {
                        let limit = self.buffer.len() - held_tag_prefix(&self.buffer, CALL_START);
                        let safe = trailing_space_start(&self.buffer, limit);
                        if safe > 0 {
                            out.push(ToolEvent::Content(self.buffer[..safe].to_string()));
                        }
                        self.buffer.drain(..safe);
                        return Ok(());
                    };
                    // The template renders content|trim before calls, so trailing space before one is dropped.
                    let end = trailing_space_start(&self.buffer, start);
                    if end > 0 {
                        out.push(ToolEvent::Content(self.buffer[..end].to_string()));
                    }
                    self.buffer.drain(..start + CALL_START.len());
                    self.state = State::Call;
                }
                State::Call => {
                    let Some(end) = self.call_end() else {
                        return Ok(());
                    };
                    let block = self.buffer[..end].to_string();
                    self.buffer.drain(..end + CALL_END.len());
                    self.parse_block(&block, out)?;
                    self.state = if self.parallel {
                        State::BetweenCalls
                    } else {
                        State::Done
                    };
                }
                State::BetweenCalls => {
                    let text = self.buffer.len() - self.buffer.trim_start_matches(is_block_space).len();
                    self.buffer.drain(..text);
                    if self.buffer.is_empty() {
                        return Ok(());
                    }
                    if self.buffer.starts_with(CALL_START) {
                        self.buffer.drain(..CALL_START.len());
                        self.state = State::Call;
                    } else if CALL_START.starts_with(self.buffer.as_str()) {
                        return Ok(());
                    } else {
                        return Err(malformed("the model produced text after a tool call"));
                    }
                }
                State::Done => {
                    self.buffer.clear();
                    return Ok(());
                }
            }
        }
    }

    /// The template closes the function before the call. A `</tool_call>` inside a parameter value is ignored.
    fn call_end(&self) -> Option<usize> {
        let mut from = 0;
        while let Some(found) = self.buffer[from..].find(CALL_END) {
            let end = from + found;
            // Without a function opening before it, this cannot be parameter text; reject the closed block now.
            if !self.buffer[..end].contains(FUNCTION_START) {
                return Some(end);
            }
            let before = self.buffer[..end].trim_end_matches(is_block_space);
            if before.ends_with(FUNCTION_END) {
                return Some(end);
            }
            from = end + CALL_END.len();
        }
        None
    }

    fn parse_block(&mut self, block: &str, out: &mut Vec<ToolEvent>) -> Result<(), MalformedToolCall> {
        let mut position = skip_space(block, 0);
        if !block[position..].starts_with(FUNCTION_START) {
            return Err(malformed("a tool call has no <function=...> tag"));
        }
        let Some(name_end) = block[position..].find('>').map(|offset| position + offset) else {
            return Err(malformed("a tool call has an unterminated <function=...> tag"));
        };
        let name = &block[position + FUNCTION_START.len()..name_end];
        let Some(tool) = self.callable.iter().find(|tool| tool.name == name) else {
            return Err(malformed(&format!(
                "the model called a function that was not offered: {name}"
            )));
        };
        position = name_end + 1;
        let mut arguments: Vec<(String, JsonValue)> = Vec::new();
        loop {
            position = skip_space(block, position);
            if block[position..].starts_with(FUNCTION_END) {
                if skip_space(block, position + FUNCTION_END.len()) != block.len() {
                    return Err(malformed("a tool call has text after </function>"));
                }
                break;
            }
            if !block[position..].starts_with(PARAMETER_START) {
                return Err(malformed(&format!(
                    "a tool call for {name} has text outside its parameters"
                )));
            }
            let Some(key_end) = block[position..].find('>').map(|offset| position + offset) else {
                return Err(malformed(&format!(
                    "a tool call for {name} has an unterminated <parameter=...> tag"
                )));
            };
            let key = &block[position + PARAMETER_START.len()..key_end];
            let Some(value_end) = parameter_end(block, key_end + 1) else {
                return Err(malformed(&format!("parameter {key} of {name} is not closed")));
            };
            if arguments.iter().any(|(existing, _)| existing == key) {
                return Err(malformed(&format!("parameter {key} of {name} was repeated")));
            }
            if !tool.accepts_parameter(key) {
                return Err(malformed(&format!("{name} has no parameter {key}")));
            }
            let raw = strip_one_newline(&block[key_end + 1..value_end]);
            put(&mut arguments, key.to_string(), argument_value(tool, key, raw)?);
            position = value_end + PARAMETER_END.len();
        }
        for required in tool.required_parameters() {
            if !arguments.iter().any(|(existing, _)| *existing == required) {
                return Err(malformed(&format!(
                    "required parameter {required} of {name} is missing"
                )));
            }
        }
        self.calls += 1;
        out.push(ToolEvent::Call(ToolCall {
            name: name.to_string(),
            arguments: JsonValue::Object(arguments).to_compact_string(),
        }));
        Ok(())
    }
}

/// The first `</parameter>` followed by another parameter or `</function>`; values may contain the tag.
fn parameter_end(block: &str, from: usize) -> Option<usize> {
    let mut search = from;
    while let Some(found) = block[search..].find(PARAMETER_END) {
        let end = search + found;
        let next = skip_space(block, end + PARAMETER_END.len());
        if block[next..].starts_with(PARAMETER_START) || block[next..].starts_with(FUNCTION_END) {
            return Some(end);
        }
        search = end + 1;
    }
    None
}

/// Inverts the template: strings render verbatim, every other value as JSON. The schema's declared types decide
/// between the two readings; an untyped parameter takes the JSON reading when it parses.
fn argument_value(tool: &ToolDefinition, key: &str, raw: &str) -> Result<JsonValue, MalformedToolCall> {
    let types = tool.parameter_types(key);
    let text = || JsonValue::String(raw.to_string());
    if types.len() == 1 && types.contains("string") {
        return Ok(text());
    }
    let Some(parsed) = JsonValue::parse_keeping_unpaired(raw) else {
        if types.is_empty() || types.contains("string") {
            return Ok(text());
        }
        // Qwen writes Python literals at times; the reference parsers read them for these types.
        let literal = raw.trim_matches(is_block_space);
        if types.contains("boolean") && literal.eq_ignore_ascii_case("true") {
            return Ok(JsonValue::Bool(true));
        }
        if types.contains("boolean") && literal.eq_ignore_ascii_case("false") {
            return Ok(JsonValue::Bool(false));
        }
        if types.contains("null") && literal == "None" {
            return Ok(JsonValue::Null);
        }
        let (quote, cut) = excerpt(raw);
        return Err(MalformedToolCall {
            message: format!(
                "parameter {key} of {} is not valid JSON of type {}: {quote}",
                tool.name,
                type_list(&types)
            ),
            cut,
        });
    };
    // Out-of-range literals parse as infinities, which no JSON arguments string can carry.
    if !parsed.is_finite() {
        return Err(malformed(&format!(
            "parameter {key} of {} has a number outside the double range",
            tool.name
        )));
    }
    let kind = parsed.type_name();
    // A JSON string literal is never how the template renders a string, so keep the model's exact text.
    if kind == "string" && (types.is_empty() || types.contains("string")) {
        return Ok(text());
    }
    if types.is_empty() || types.contains(kind) || (kind == "integer" && types.contains("number")) {
        return Ok(parsed);
    }
    if types.contains("string") {
        return Ok(text());
    }
    let (quote, cut) = excerpt(raw);
    Err(MalformedToolCall {
        message: format!(
            "parameter {key} of {} is not of type {}: {quote}",
            tool.name,
            type_list(&types)
        ),
        cut,
    })
}

/// The declared types as a bracketed list, in alphabetical order.
fn type_list(types: &BTreeSet<String>) -> String {
    let names: Vec<&str> = types.iter().map(String::as_str).collect();
    format!("[{}]", names.join(", "))
}

/// The start of a value, for an error message: at most 80 UTF-16 code units, then `...`. A character cut in half by
/// the limit leaves its high surrogate alone at the end; the quote leaves it out and returns it as the second part.
fn excerpt(raw: &str) -> (String, Option<u16>) {
    const LIMIT: usize = 80;
    if raw.encode_utf16().count() <= LIMIT {
        return (format!("'{raw}'"), None);
    }
    let mut cut = String::new();
    let mut lone = None;
    let mut units = 0;
    for value in raw.chars() {
        let width = value.len_utf16();
        if units + width > LIMIT {
            if units < LIMIT {
                let mut pair = [0; 2];
                value.encode_utf16(&mut pair);
                lone = Some(pair[0]);
            }
            break;
        }
        cut.push(value);
        units += width;
    }
    (format!("'{cut}...'"), lone)
}

fn strip_one_newline(value: &str) -> &str {
    let value = value.strip_prefix('\n').unwrap_or(value);
    value.strip_suffix('\n').unwrap_or(value)
}

fn skip_space(text: &str, position: usize) -> usize {
    text.len() - text[position..].trim_start_matches(is_block_space).len()
}

fn malformed(message: &str) -> MalformedToolCall {
    MalformedToolCall {
        message: message.to_string(),
        cut: None,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/pipeline/tool_call_parser.rs"]
mod tests;
