//! The tokenizer of Qwen3.8-27B's files, built as the artifact packages it: the section the writer encodes from them.
#![allow(dead_code, reason = "each test file uses some of these")]
#![allow(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "a test fixture: a failed unwrap is the failure"
)]

use euhedral_inference_edrl::{
    FOOTER_BYTES, TokenizerFooter, TokenizerSection, TokenizerTexts, encode_tokenizer_section,
};
use euhedral_inference_tokenizer::Tokenizer;
use test_support::{QWEN_SPECIAL_TOKENS, qwen_tokenizer_files};

/// The tokenizer section of the model's files, or `None` on a Cargo run of a machine without them.
pub fn real_section() -> Option<TokenizerSection> {
    let files = qwen_tokenizer_files().expect("the tokenizer files")?;
    let bytes = encode_tokenizer_section(&TokenizerTexts {
        tokenizer: &files.tokenizer,
        tokenizer_config: &files.tokenizer_config,
        chat_template: &files.chat_template,
        special_tokens: QWEN_SPECIAL_TOKENS,
    })
    .unwrap();
    let (body, footer) = bytes.split_at(bytes.len() - FOOTER_BYTES);
    let footer = TokenizerFooter::parse(footer.try_into().unwrap()).unwrap().unwrap();
    Some(TokenizerSection::parse(body.to_vec(), &footer).unwrap())
}

/// The tokenizer of [`real_section`].
pub fn real_tokenizer() -> Option<Tokenizer> {
    Some(Tokenizer::from_section(&real_section()?).unwrap())
}
