//! The scan of a source for a `cfg` that names Windows.

use super::*;

#[test]
fn bare_quoted_nested_and_multiline_windows_cfgs_are_found() {
    for text in [
        "#[cfg(windows)]\nfn a() {}\n",
        "#[cfg(target_os = \"windows\")]\nfn a() {}\n",
        "if cfg!(windows) { 1 } else { 2 }\n",
        "#[cfg(not(windows))]\n#[cfg(windows)]\nfn a() {}\n",
        "#[cfg(all(not(unix), windows))]\nfn a() {}\n",
        "/* a comment */ #[cfg(windows)]\nfn a() {}\n",
        "#[cfg(r#\"windows\"#)]\nfn a() {}\n",
        "#[cfg(any(target_os = \"linux\", windows))]\nfn a() {}\n",
        "#[cfg(any(\n    target_os = \"linux\",\n    windows,\n))]\nfn a() {}\n",
        "#[cfg_attr(windows, allow(dead_code))]\nfn a() {}\n",
    ] {
        assert!(mentions_windows(text), "{text}");
    }
}

#[test]
fn other_platforms_comments_strings_and_negated_windows_are_not_windows() {
    for text in [
        "#[cfg(unix)]\nfn a() {}\n",
        "#[cfg(target_os = \"linux\")]\nfn a() {}\n",
        "// #[cfg(windows)]\nfn a() {}\n",
        "#[cfg(feature = \"windows_sys\")]\nfn a() {}\n",
        "let windows = 3;\n",
        "#[cfg(not(windows))]\nfn a() {}\n",
        "#[cfg(not(any(target_os = \"windows\", unix)))]\nfn a() {}\n",
        "let text = \"#[cfg(windows)]\";\n",
        "let text = r#\"cfg!(windows)\"#;\n",
        "/* #[cfg(windows)] /* nested */ #[cfg(windows)] */\nfn a() {}\n",
        "fn a<'a>(c: char) -> bool { c == '\"' } // cfg(windows)\n",
        "use windows_sys::Win32;\n",
    ] {
        assert!(!mentions_windows(text), "{text}");
    }
}

#[test]
fn host_and_ignored_tests_are_told_apart_by_the_attributes_between_the_test_and_its_fn() {
    let host = "#[test]\nfn a() {}\n";
    let ignored = "#[test]\n#[ignore = \"needs a GPU\"]\nfn b() {}\n";
    let reversed = "#[test]\n// the card\n#[ignore]\nasync fn c() {}\n";
    assert_eq!(test_kinds(host), (true, false));
    assert_eq!(test_kinds(ignored), (false, true));
    assert_eq!(test_kinds(reversed), (false, true));
    assert_eq!(test_kinds(&format!("{host}{ignored}")), (true, true));
    assert_eq!(test_kinds("fn helper() {}\n"), (false, false));
}
