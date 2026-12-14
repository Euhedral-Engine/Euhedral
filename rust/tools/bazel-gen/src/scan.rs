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

/// Whether the source holds a `cfg` condition (`#[cfg(..)]`, `cfg!(..)`, `cfg_attr(..)`) that names Windows: the word
/// `windows` bare (`cfg(windows)`) or quoted (`target_os = "windows"`), also under `not` or `any`. Comment lines are skipped.
pub(crate) fn mentions_windows(text: &str) -> bool {
    let code: String = text
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .flat_map(|line| [line, "\n"])
        .collect();
    let mut rest = code.as_str();
    while let Some(at) = rest.find("cfg") {
        rest = &rest[at + 3..];
        let after = rest
            .strip_prefix('!')
            .or_else(|| rest.strip_prefix("_attr"))
            .unwrap_or(rest);
        if let Some(args) = after.strip_prefix('(')
            && has_word(parenthesised(args), "windows")
        {
            return true;
        }
    }
    false
}

/// The text of `args` up to the parenthesis that closes the one before it (all of it when none does).
fn parenthesised(args: &str) -> &str {
    let mut depth = 1usize;
    for (at, symbol) in args.char_indices() {
        match symbol {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return &args[..at];
                }
            }
            _ => {}
        }
    }
    args
}

/// Whether `word` occurs in `text` with no identifier character on either side.
fn has_word(text: &str, word: &str) -> bool {
    let identifier = |symbol: char| symbol.is_alphanumeric() || symbol == '_';
    text.match_indices(word).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let after = text[at + word.len()..].chars().next();
        !before.is_some_and(identifier) && !after.is_some_and(identifier)
    })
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
