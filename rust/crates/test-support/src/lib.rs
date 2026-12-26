//! Machine settings for tests.
//!
//! Tests that need a model artifact, a tokenizer directory or another machine-specific path never hard-code it. They
//! ask for a `euhedral.*` key, which is looked up in three places, in this order: the environment, the Rust-owned
//! settings file, and `gradle.properties` in the Gradle user home, where a machine's settings may already live.
//!
//! The settings file is the path in `EUHEDRAL_TEST_CONFIG` if that is set, else
//! `$XDG_CONFIG_HOME/euhedral/test.properties`, else `~/.config/euhedral/test.properties`. It uses the `key=value`
//! properties format, as `gradle.properties` does.
//!
//! For the key `euhedral.qwen.artifact` the environment variable is `EUHEDRAL_TEST_QWEN_ARTIFACT`: the `euhedral.`
//! prefix is dropped, the rest is upper-cased, and `.` and `-` become `_`.

#![cfg_attr(not(test), warn(unreachable_pub))]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

mod qwen;

pub use qwen::{QWEN_SPECIAL_TOKENS, QwenTokenizerFiles, qwen_tokenizer_files};

const KEY_PREFIX: &str = "euhedral.";
const ENV_PREFIX: &str = "EUHEDRAL_TEST_";
const CONFIG_VARIABLE: &str = "EUHEDRAL_TEST_CONFIG";

/// The value of a `euhedral.*` key: the environment variable `EUHEDRAL_TEST_<KEY>` first, then the settings file (see
/// the crate docs), then `gradle.properties` in the Gradle user home (`GRADLE_USER_HOME`, else `~/.gradle`).
#[allow(
    clippy::disallowed_methods,
    reason = "single reader of the environment: this test helper resolves machine settings for tests"
)]
pub fn test_setting(key: &str) -> Option<String> {
    let environment = |name: &str| env::var(name).ok();
    let settings = settings_file(environment, home_dir());
    lookup(key, environment, settings.as_deref(), gradle_user_home().as_deref())
}

/// Like [`test_setting`], but prints a skip line and returns `None` when the key is absent or names a path that does not exist, so a test can
/// `let Some(path) = require_property(key) else { return };`. libtest captures the line from a passing test; run
/// with `--nocapture` to see it.
#[allow(clippy::print_stdout, reason = "the skip line is this helper's output")]
pub fn require_property(key: &str) -> Option<String> {
    let Some(value) = test_setting(key) else {
        println!(
            "skipped: set {} or {key} in ~/.config/euhedral/test.properties",
            env_name(key)
        );
        return None;
    };
    if !Path::new(&value).exists() {
        println!("skipped: {key} names a path that does not exist here");
        return None;
    }
    Some(value)
}

/// The environment variable that overrides `key`.
fn env_name(key: &str) -> String {
    let rest = key.strip_prefix(KEY_PREFIX).unwrap_or(key);
    let mapped: String = rest
        .chars()
        .map(|c| {
            if c == '.' || c == '-' {
                '_'
            } else {
                c.to_ascii_uppercase()
            }
        })
        .collect();
    format!("{ENV_PREFIX}{mapped}")
}

/// The lookup with the environment, the settings file and the Gradle home injected, so tests touch no real one.
fn lookup(
    key: &str,
    environment: impl Fn(&str) -> Option<String>,
    settings: Option<&Path>,
    gradle_home: Option<&Path>,
) -> Option<String> {
    if let Some(value) = environment(&env_name(key)).filter(|value| !value.is_empty()) {
        return Some(value);
    }
    if let Some(value) = settings.and_then(|file| properties_file_value(file, key)) {
        return Some(value);
    }
    properties_file_value(&gradle_home?.join("gradle.properties"), key)
}

/// The Rust-owned settings file: `EUHEDRAL_TEST_CONFIG` if it is set, else `$XDG_CONFIG_HOME/euhedral/test.properties`,
/// else `~/.config/euhedral/test.properties` under `home`.
fn settings_file(environment: impl Fn(&str) -> Option<String>, home: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(path) = environment(CONFIG_VARIABLE).filter(|path| !path.is_empty()) {
        return Some(PathBuf::from(path));
    }
    if let Some(config) = environment("XDG_CONFIG_HOME").filter(|dir| !dir.is_empty()) {
        return Some(PathBuf::from(config).join("euhedral").join("test.properties"));
    }
    Some(home?.join(".config").join("euhedral").join("test.properties"))
}

/// The value of `key` in the properties file at `path`; a missing or unreadable file has no keys.
#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: a test helper reads a properties file"
)]
fn properties_file_value(path: &Path, key: &str) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    properties_value(&text, key)
}

#[allow(
    clippy::disallowed_methods,
    reason = "single reader of the environment: this test helper resolves machine settings for tests"
)]
fn home_dir() -> Option<PathBuf> {
    let user = env::var_os("HOME").or_else(|| env::var_os("USERPROFILE"))?;
    Some(PathBuf::from(user))
}

#[allow(
    clippy::disallowed_methods,
    reason = "single reader of the environment: this test helper resolves machine settings for tests"
)]
fn gradle_user_home() -> Option<PathBuf> {
    if let Some(home) = env::var_os("GRADLE_USER_HOME").filter(|home| !home.is_empty()) {
        return Some(PathBuf::from(home));
    }
    Some(home_dir()?.join(".gradle"))
}

/// The value of `key` in `.properties` text, unescaped as that format defines it (`C:\\models` is `C:\models`).
fn properties_value(text: &str, key: &str) -> Option<String> {
    java_properties::read(text.as_bytes()).ok()?.remove(key)
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: the tests write a fixture file"
)]
#[path = "../tests/unit/crate_root.rs"]
mod tests;
