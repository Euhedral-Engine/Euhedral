//! The files of the crates follow the repository's rules: every library crate carries the no-wait `clippy.toml` (the
//! one in `rust/clippy-no-wait.toml`), and no source file defines an inline test module (its tests live in the crate's
//! `tests/unit` folder, included with `#[path]`).
//!
//! The files are the test's data under Bazel (`rust/` is a directory of its runfiles) and the checkout under Cargo; the
//! rules themselves are functions of text, so their tests plant violations without any file.

use std::collections::BTreeMap;
use std::fs;
use std::mem;
use std::path::{Path, PathBuf};

/// The crates whose main thread may block, which do not carry the no-wait `clippy.toml`.
const BINARIES: &[&str] = &["bench", "quantize", "server", "xtask", "bazel-gen"];

/// The source directories checked, relative to `rust/`: a directory whose children each hold a `src`, or a `src`.
const SOURCE_ROOTS: &[(&str, bool)] = &[("crates", true), ("tools", true), ("xtask", false)];

/// The features that put a test seam into a binary: off by default, and enabled only by a crate's own dev-dependency on
/// itself, which `cargo build` and a release, bundle or image build do not read.
const TEST_FEATURES: &[&str] = &["test-kernel-images"];

/// The `rust/` directory: two levels above this package.
fn rust_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_else(|| panic!("the package directory has no rust/ above it"))
}

fn read(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| panic!("{} does not read: {error}", path.display()))
}

/// The directories of `directory`, by name.
fn subdirectories(directory: &Path) -> Vec<PathBuf> {
    let entries =
        fs::read_dir(directory).unwrap_or_else(|error| panic!("{} does not list: {error}", directory.display()));
    let mut found: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    found.sort();
    found
}

/// Every `.rs` file under `directory`, with its text.
fn rust_files(directory: &Path, into: &mut BTreeMap<String, String>, prefix: &str) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            rust_files(&path, into, &format!("{prefix}{name}/"));
        } else if name.ends_with(".rs") {
            into.insert(format!("{prefix}{name}"), read(&path));
        }
    }
}

/// Whether the text of an attribute (between `#[` and its closing `]`) is a cfg that holds only under test:
/// `cfg(test)`, or `cfg(all(...))` with `test` as one argument. `cfg(any(test, ...))` is not: that module also builds
/// without tests.
fn test_only_cfg(attribute: &str) -> bool {
    let text: String = attribute.chars().filter(|ch| !ch.is_whitespace()).collect();
    if text == "cfg(test)" {
        return true;
    }
    let Some(inner) = text.strip_prefix("cfg(all(").and_then(|rest| rest.strip_suffix("))")) else {
        return false;
    };
    let mut depth = 0i32;
    let mut part = String::new();
    let mut parts = Vec::new();
    for ch in inner.chars() {
        match ch {
            ',' if depth == 0 => parts.push(mem::take(&mut part)),
            '(' => {
                depth += 1;
                part.push(ch);
            }
            ')' => {
                depth -= 1;
                part.push(ch);
            }
            _ => part.push(ch),
        }
    }
    parts.push(part);
    parts.iter().any(|part| part == "test")
}

/// The index just past the `]` that closes the attribute whose `#` is at `start`.
fn attribute_end(text: &str, start: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (offset, ch) in text[start + 1..].char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + 1 + offset + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// Whether the item at `position` opens an inline module body (`mod name {`, with a visibility), not `mod name;`.
fn opens_module_body(text: &str, position: usize) -> Option<String> {
    let mut rest = &text[position..];
    if let Some(after) = rest.strip_prefix("pub") {
        let after = after.trim_start();
        rest = match after.strip_prefix('(') {
            Some(inner) => inner.split_once(')')?.1.trim_start(),
            None => after,
        };
    }
    let rest = rest.strip_prefix("mod")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim_start();
    let name_end = rest.find(|ch: char| !(ch.is_alphanumeric() || ch == '_'))?;
    if name_end == 0 || !rest[name_end..].trim_start().starts_with('{') {
        return None;
    }
    Some(rest[..name_end].to_owned())
}

/// The line and name of each inline module body under a test-only cfg attribute. The attributes may share a line with
/// the module and may span lines.
fn inline_test_modules(text: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    let mut seen = Vec::new();
    for (start, _) in text.match_indices("#[") {
        let mut position = start;
        let mut test_only = false;
        loop {
            position += text[position..].len() - text[position..].trim_start().len();
            if !text[position..].starts_with("#[") {
                break;
            }
            let Some(end) = attribute_end(text, position) else {
                break;
            };
            test_only |= test_only_cfg(&text[position + 2..end - 1]);
            position = end;
        }
        if !test_only || seen.contains(&position) {
            continue;
        }
        seen.push(position);
        if let Some(name) = opens_module_body(text, position) {
            let line = text[..position].matches('\n').count() + 1;
            found.push((line, name));
        }
    }
    found
}

/// Why each source of `sources` (path -> text) is refused.
fn source_violations(sources: &BTreeMap<String, String>) -> Vec<String> {
    let mut refused = Vec::new();
    for (path, text) in sources {
        for (line, name) in inline_test_modules(text) {
            refused.push(format!(
                "{path}:{line}: the inline test module {name} under #[cfg(test)]: move its body to the crate's tests/unit folder and include it with `#[cfg(test)] #[path = \"...\"] mod {name};`"
            ));
        }
    }
    refused
}

/// Why each crate of `clippy` (crate -> its `clippy.toml`, or none) is refused against the canonical text.
fn clippy_violations(canonical: &str, clippy: &BTreeMap<String, Option<String>>) -> Vec<String> {
    let mut refused = Vec::new();
    for (name, text) in clippy {
        if BINARIES.contains(&name.as_str()) {
            continue;
        }
        match text {
            None => refused.push(format!("{name} has no clippy.toml (the no-wait rules)")),
            Some(text) if text != canonical => {
                refused.push(format!("{name}'s clippy.toml differs from clippy-no-wait.toml"));
            }
            Some(_) => {}
        }
    }
    refused
}

#[test]
fn no_source_defines_an_inline_test_module() {
    let rust = rust_dir();
    let mut sources = BTreeMap::new();
    for (root, nested) in SOURCE_ROOTS {
        let base = rust.join(root);
        let crates = if *nested { subdirectories(&base) } else { vec![base] };
        for krate in crates {
            let label = krate
                .strip_prefix(&rust)
                .unwrap_or(&krate)
                .to_string_lossy()
                .into_owned();
            rust_files(&krate.join("src"), &mut sources, &format!("{label}/src/"));
        }
    }
    assert!(!sources.is_empty(), "no source was found under {}", rust.display());
    let refused = source_violations(&sources);
    assert!(refused.is_empty(), "inline test modules:\n{}", refused.join("\n"));
}

#[test]
fn every_library_crate_carries_the_no_wait_clippy_rules() {
    let rust = rust_dir();
    let canonical = read(&rust.join("clippy-no-wait.toml"));
    let mut clippy = BTreeMap::new();
    for krate in subdirectories(&rust.join("crates")) {
        let name = krate
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let file = krate.join("clippy.toml");
        clippy.insert(name, file.is_file().then(|| read(&file)));
    }
    assert!(clippy.len() > 1, "no crate was found under {}", rust.display());
    let refused = clippy_violations(&canonical, &clippy);
    assert!(refused.is_empty(), "clippy.toml files:\n{}", refused.join("\n"));
}

/// Why each manifest of `manifests` (crate -> its `Cargo.toml` text) lets a test feature into a shipped build: a
/// mention outside the `[features]` and `[dev-dependencies]` tables, or in the `default` feature.
fn feature_violations(manifests: &BTreeMap<String, String>) -> Vec<String> {
    let mut refused = Vec::new();
    for (name, text) in manifests {
        let mut table = "";
        for (index, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.starts_with('[') {
                table = line;
                continue;
            }
            let Some(feature) = TEST_FEATURES.iter().find(|feature| line.contains(**feature)) else {
                continue;
            };
            let place = format!("{name}/Cargo.toml:{}", index + 1);
            if table != "[features]" && table != "[dev-dependencies]" {
                refused.push(format!(
                    "{place}: {feature} is named under {table}, where a shipped build reads it"
                ));
            } else if table == "[features]" && line.starts_with("default") {
                refused.push(format!("{place}: {feature} is in the default features"));
            }
        }
    }
    refused
}

#[test]
fn no_shipped_build_enables_a_test_feature() {
    let rust = rust_dir();
    let mut manifests = BTreeMap::new();
    for krate in subdirectories(&rust.join("crates")) {
        let name = krate
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        manifests.insert(name, read(&krate.join("Cargo.toml")));
    }
    assert!(
        manifests.contains_key("server"),
        "no server crate was found under {}",
        rust.display()
    );
    let refused = feature_violations(&manifests);
    assert!(refused.is_empty(), "test features:\n{}", refused.join("\n"));
}

#[test]
fn a_test_feature_in_the_defaults_or_a_dependency_is_refused() {
    let manifests = BTreeMap::from([
        (
            "ok".to_owned(),
            "[features]\ntest-kernel-images = []\n[dev-dependencies]\nok = { path = \".\", features = [\"test-kernel-images\"] }\n"
                .to_owned(),
        ),
        (
            "defaulted".to_owned(),
            "[features]\ndefault = [\"test-kernel-images\"]\ntest-kernel-images = []\n".to_owned(),
        ),
        (
            "depends".to_owned(),
            "[dependencies]\nserver = { path = \"../server\", features = [\"test-kernel-images\"] }\n".to_owned(),
        ),
    ]);
    assert_eq!(
        feature_violations(&manifests),
        vec![
            "defaulted/Cargo.toml:2: test-kernel-images is in the default features".to_owned(),
            "depends/Cargo.toml:2: test-kernel-images is named under [dependencies], where a shipped build reads it"
                .to_owned(),
        ]
    );
}

fn refused_in(text: &str) -> Vec<String> {
    source_violations(&BTreeMap::from([(
        "crates/x/src/planted.rs".to_owned(),
        text.to_owned(),
    )]))
}

fn expect(text: &str, expected: &str) {
    let found = refused_in(text);
    assert!(
        found.iter().any(|why| why.contains(expected)),
        "expected `{expected}`, got {found:?}"
    );
}

#[test]
fn an_inline_test_module_is_refused_at_its_line() {
    expect(
        "pub fn f() {}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn planted() {}\n}\n",
        "planted.rs:4: the inline test module tests",
    );
}

#[test]
fn an_inline_test_module_after_a_multi_line_attribute_is_refused() {
    expect(
        "#[cfg(test)]\n#[allow(\n    clippy::expect_used,\n    reason = \"a test\"\n)]\nmod tests {\n    #[test]\n    fn planted() {}\n}\n",
        "planted.rs:6: the inline test module tests",
    );
}

#[test]
fn the_one_line_and_visibility_forms_are_refused() {
    expect("#[cfg(test)] mod tests {\n    fn planted() {}\n}\n", "planted.rs:1:");
    expect(
        "#[cfg(test)] pub(crate) mod fake {\n}\n",
        "planted.rs:1: the inline test module fake",
    );
}

#[test]
fn a_cfg_all_with_test_and_a_spaced_cfg_are_refused() {
    expect("#[cfg(all(test, feature = \"x\"))]\nmod tests {\n}\n", "planted.rs:2:");
    expect("#[ cfg( test ) ]\nmod tests {\n}\n", "planted.rs:2:");
}

#[test]
fn a_file_module_include_and_a_cfg_that_also_builds_without_tests_are_accepted() {
    assert!(refused_in("#[cfg(test)]\n#[path = \"../tests/unit/planted.rs\"]\nmod tests;\n").is_empty());
    assert!(refused_in("#[cfg(any(test, debug_assertions))]\nmod counts {\n}\n").is_empty());
    assert!(refused_in("mod plain {\n}\n").is_empty());
}

#[test]
fn a_drifted_or_missing_clippy_file_is_refused() {
    let canonical = "disallowed-methods = []\n";
    let clippy = BTreeMap::from([
        ("edrl".to_owned(), Some(format!("{canonical}# drift\n"))),
        ("settings".to_owned(), None),
        ("cuda".to_owned(), Some(canonical.to_owned())),
        ("server".to_owned(), None),
    ]);
    let found = clippy_violations(canonical, &clippy);
    assert_eq!(
        found,
        vec![
            "edrl's clippy.toml differs from clippy-no-wait.toml".to_owned(),
            "settings has no clippy.toml (the no-wait rules)".to_owned(),
        ]
    );
}
