//! The tokenizer files of Qwen3.8-27B that the tokenizer tests build the artifact's tokenizer section from.
//!
//! Under Bazel (`TEST_SRCDIR` is set) the files are the `http_file` inputs of the module, found in the runfiles through
//! `EUHEDRAL_TEST_QWEN_TOKENIZER_JSON`, `EUHEDRAL_TEST_QWEN_TOKENIZER_CONFIG` and `EUHEDRAL_TEST_QWEN_CHAT_TEMPLATE`; a
//! missing one is an error. Under Cargo they are the files of the directory the setting `euhedral.qwen.tokenizer-dir`
//! names (a checkpoint's), and a machine without it skips.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::test_setting;

const DIRECTORY_KEY: &str = "euhedral.qwen.tokenizer-dir";
const FILES: [(&str, &str); 3] = [
    ("EUHEDRAL_TEST_QWEN_TOKENIZER_JSON", "tokenizer.json"),
    ("EUHEDRAL_TEST_QWEN_TOKENIZER_CONFIG", "tokenizer_config.json"),
    ("EUHEDRAL_TEST_QWEN_CHAT_TEMPLATE", "chat_template.jinja"),
];

/// The special-token ids of the model's `generation_config.json`, as the artifact's `special_tokens.json` holds them.
pub const QWEN_SPECIAL_TOKENS: &str = r#"{"bos_token_id":248044,"eos_token_id":[248046,248044],"pad_token_id":248044}"#;

/// The texts of the three files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QwenTokenizerFiles {
    pub tokenizer: String,
    pub tokenizer_config: String,
    pub chat_template: String,
}

/// The files, or `None` (after a skip line) on a Cargo run of a machine without the setting.
///
/// # Errors
///
/// Under Bazel, a file that is not wired into the test or not in its runfiles; under Cargo, a directory that lacks one.
#[allow(
    clippy::print_stdout,
    clippy::disallowed_methods,
    reason = "the skip line is this helper's output; single reader of the environment for tests"
)]
pub fn qwen_tokenizer_files() -> Result<Option<QwenTokenizerFiles>, String> {
    let paths = locate(|name| env::var(name).ok(), test_setting(DIRECTORY_KEY))?;
    let Some(paths) = paths else {
        println!(
            "skipped: set EUHEDRAL_TEST_QWEN_TOKENIZER_DIR or {DIRECTORY_KEY} in ~/.config/euhedral/test.properties"
        );
        return Ok(None);
    };
    let [tokenizer, tokenizer_config, chat_template] = paths;
    Ok(Some(QwenTokenizerFiles {
        tokenizer: read(&tokenizer)?,
        tokenizer_config: read(&tokenizer_config)?,
        chat_template: read(&chat_template)?,
    }))
}

/// The three paths: from the runfiles when `environment` says it runs under Bazel, else in `directory`.
fn locate(
    environment: impl Fn(&str) -> Option<String>,
    directory: Option<String>,
) -> Result<Option<[PathBuf; 3]>, String> {
    let Some(source) = environment("TEST_SRCDIR") else {
        return Ok(directory.map(|directory| FILES.map(|(_, name)| Path::new(&directory).join(name))));
    };
    let root = environment("RUNFILES_DIR").unwrap_or(source);
    let mut paths = FILES.map(|_| PathBuf::new());
    for (path, (variable, name)) in paths.iter_mut().zip(FILES) {
        let relative = environment(variable)
            .filter(|relative| !relative.is_empty())
            .ok_or_else(|| format!("{variable} is not set: the test does not list {name} as its input"))?;
        *path = Path::new(&root).join(relative);
    }
    Ok(Some(paths))
}

#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: a test helper reads a fixture file"
)]
fn read(path: &Path) -> Result<String, String> {
    fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))
}

#[cfg(test)]
#[path = "../tests/unit/qwen.rs"]
mod tests;
