//! The Qwen tokenizer an artifact packages, and the text the API and the corpora build for it: the JSON value, tool
//! definitions and chat template, and the deterministic prompt corpora.
//!
//! [`Tokenizer::from_section`] builds the tokenizer from the [`TokenizerSection`](euhedral_inference_edrl::TokenizerSection) the
//! `edrl` crate reads. Encoding runs on the `tokenizers` library (byte-level BPE, NFC, one isolated split); decoding
//! is [`TokenStream`], which holds back an incomplete UTF-8 suffix between tokens.

#![cfg_attr(not(test), warn(unreachable_pub))]

mod artifact;
mod byte_level;
mod chat_template;
mod error;
mod files;
pub mod json;
mod lossy;
pub mod prompt;
pub mod qwen4;
mod stream;
pub mod template;
mod tokenizer;
mod tool_definition;

pub use artifact::{
    ArtifactTokenizerError, read_artifact_section, read_artifact_section_from, read_artifact_tokenizer,
};
pub use chat_template::chat_template;
pub use error::TokenizerError;
pub use euhedral_inference_edrl::TokenizerSection;
pub use stream::TokenStream;
pub use tokenizer::Tokenizer;
pub use tool_definition::ToolDefinition;
