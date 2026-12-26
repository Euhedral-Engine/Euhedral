//! What the sources say that the manifests do not: files a macro includes from outside the package, and the sibling test
//! files a test names with `mod`.

use std::fs;
use std::path::{Path, PathBuf};

/// A source file's `include_str!` / `include_bytes!` literals, as written.
pub(crate) fn includes(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    for mac in ["include_str!", "include_bytes!"] {
        let mut rest = text;
        while let Some(at) = rest.find(mac) {
            rest = &rest[at + mac.len()..];
            let Some(args) = rest.trim_start().strip_prefix('(') else {
                continue;
            };
            let Some(args) = args.trim_start().strip_prefix('"') else {
                continue;
            };
            if let Some(end) = args.find('"') {
                found.push(args[..end].to_owned());
            }
        }
    }
    found
}

/// The names `mod name;` declares (declarations without a body).
pub(crate) fn modules(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim();
            let line = line.strip_prefix("pub ").unwrap_or(line);
            let name = line.strip_prefix("mod ")?.strip_suffix(';')?;
            Some(name.trim().to_owned())
        })
        .collect()
}

/// Whether `text` has tests that run on the host and tests marked `#[ignore]`: `(host, ignored)`. A `#[test]` is ignored
/// when an attribute between it and its `fn` starts with `#[ignore`.
pub(crate) fn test_kinds(text: &str) -> (bool, bool) {
    let (mut host, mut ignored) = (false, false);
    let mut lines = text.lines().map(str::trim);
    while let Some(line) = lines.next() {
        if line != "#[test]" {
            continue;
        }
        let mut is_ignored = false;
        for attribute in lines.by_ref() {
            if attribute.starts_with("#[ignore") {
                is_ignored = true;
            }
            if !attribute.starts_with('#') && !attribute.starts_with("//") {
                break;
            }
        }
        if is_ignored {
            ignored = true;
        } else {
            host = true;
        }
    }
    (host, ignored)
}

/// A lexical token of Rust source that matters to the `cfg` search: comments and the contents of strings outside a `cfg`
/// are not tokens of code.
#[derive(Debug, PartialEq)]
enum Token<'a> {
    Ident(&'a str),
    Str(&'a str),
    Punct(char),
}

/// The tokens of `text`: identifiers, string literals (plain, byte and raw, with their contents), and single punctuation
/// characters. Line comments, nested block comments, character literals and lifetimes are dropped.
fn tokens(text: &str) -> Vec<Token<'_>> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let byte = bytes[at];
        if byte == b'/' && bytes.get(at + 1) == Some(&b'/') {
            at = text[at..].find('\n').map_or(bytes.len(), |end| at + end);
        } else if byte == b'/' && bytes.get(at + 1) == Some(&b'*') {
            let mut depth = 0usize;
            while at < bytes.len() {
                if text[at..].starts_with("/*") {
                    depth += 1;
                    at += 2;
                } else if text[at..].starts_with("*/") {
                    depth -= 1;
                    at += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    at += 1;
                }
            }
        } else if byte == b'"' {
            let (content, end) = plain_string(text, at + 1);
            out.push(Token::Str(content));
            at = end;
        } else if byte == b'\'' {
            at = quote(text, at);
        } else if byte.is_ascii_alphabetic() || byte == b'_' {
            let end = text[at..]
                .find(|symbol: char| !(symbol.is_alphanumeric() || symbol == '_'))
                .map_or(bytes.len(), |end| at + end);
            let word = &text[at..end];
            let raw_hashes = text[end..].bytes().take_while(|&hash| hash == b'#').count();
            let raw_start = end + raw_hashes;
            if matches!(word, "r" | "br" | "cr") && bytes.get(raw_start) == Some(&b'"') {
                let closing = format!("\"{}", "#".repeat(raw_hashes));
                let body = raw_start + 1;
                let stop = text[body..].find(&closing).map_or(bytes.len(), |stop| body + stop);
                out.push(Token::Str(&text[body..stop]));
                at = (stop + closing.len()).min(bytes.len());
            } else if matches!(word, "b" | "c") && bytes.get(end) == Some(&b'"') {
                let (content, close) = plain_string(text, end + 1);
                out.push(Token::Str(content));
                at = close;
            } else {
                out.push(Token::Ident(word));
                at = end;
            }
        } else {
            let symbol = text[at..].chars().next().unwrap_or(' ');
            if !symbol.is_whitespace() {
                out.push(Token::Punct(symbol));
            }
            at += symbol.len_utf8();
        }
    }
    out
}

/// The contents of the string that starts at `from` (after its opening quote) and the index after its closing quote.
fn plain_string(text: &str, from: usize) -> (&str, usize) {
    let bytes = text.as_bytes();
    let mut at = from;
    while at < bytes.len() {
        match bytes[at] {
            b'\\' => at += 2,
            b'"' => return (&text[from..at], at + 1),
            _ => at += 1,
        }
    }
    (&text[from.min(bytes.len())..], bytes.len())
}

/// The index after the character literal or lifetime that starts at `at` (a `'`).
fn quote(text: &str, at: usize) -> usize {
    let rest = &text[at + 1..];
    let mut symbols = rest.chars();
    match (symbols.next(), symbols.next()) {
        (Some('\\'), _) => rest.find('\'').map_or(text.len(), |end| at + 1 + end + 1),
        (Some(first), Some('\'')) => at + 1 + first.len_utf8() + 1,
        _ => at + 1,
    }
}

/// Whether the source holds a `cfg` condition (`#[cfg(..)]`, `cfg!(..)`, `cfg_attr(..)`) that is true on Windows by naming
/// it: the word `windows` bare (`cfg(windows)`) or quoted (`target_os = "windows"`), under `any` or `all`. Under `not` it
/// does not count: the code that `cfg(not(windows))` guards is not built on Windows. Comments and string literals outside
/// a condition are not read.
pub(crate) fn mentions_windows(text: &str) -> bool {
    let found = tokens(text);
    let mut at = 0;
    while at < found.len() {
        let is_cfg = matches!(found[at], Token::Ident("cfg" | "cfg_attr"));
        at += 1;
        if !is_cfg {
            continue;
        }
        if found.get(at) == Some(&Token::Punct('!')) {
            at += 1;
        }
        if found.get(at) != Some(&Token::Punct('(')) {
            continue;
        }
        let body = &found[at + 1..];
        let end = closing(body);
        if names_windows(&body[..end]) {
            return true;
        }
        at += 1;
    }
    false
}

/// The index of the parenthesis that closes the one before `body` (its length when none does).
fn closing(body: &[Token<'_>]) -> usize {
    let mut depth = 1usize;
    for (at, token) in body.iter().enumerate() {
        match token {
            Token::Punct('(') => depth += 1,
            Token::Punct(')') => {
                depth -= 1;
                if depth == 0 {
                    return at;
                }
            }
            _ => {}
        }
    }
    body.len()
}

/// Whether the condition `body` names Windows outside every `not(..)`.
fn names_windows(body: &[Token<'_>]) -> bool {
    let mut at = 0;
    while at < body.len() {
        match &body[at] {
            Token::Ident("not") if body.get(at + 1) == Some(&Token::Punct('(')) => {
                at += 2 + closing(&body[at + 2..]);
            }
            Token::Ident("windows") | Token::Str("windows") => return true,
            _ => {}
        }
        at += 1;
    }
    false
}

/// `path` with `.` and `..` folded away, without touching the file system.
pub(crate) fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part.as_os_str().to_str() {
            Some(".") => {}
            Some("..") => {
                out.pop();
            }
            _ => out.push(part),
        }
    }
    out
}

/// Every `.rs` file under `dir` (recursively), skipping Cargo's output.
pub(crate) fn rust_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        let entries = match fs::read_dir(&next) {
            Ok(entries) => entries,
            Err(_) => continue,
        };
        for entry in entries {
            let path = entry.map_err(|error| error.to_string())?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                found.push(path);
            }
        }
    }
    found.sort();
    Ok(found)
}

#[cfg(test)]
#[path = "../tests/unit/scan.rs"]
mod tests;
