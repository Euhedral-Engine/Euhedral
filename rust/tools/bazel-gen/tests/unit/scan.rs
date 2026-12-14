//! The scan of a source for a `cfg` that names Windows.

use super::*;

#[test]
fn bare_quoted_negated_and_nested_windows_cfgs_are_found() {
    for text in [
        "#[cfg(windows)]\nfn a() {}\n",
        "#[cfg(target_os = \"windows\")]\nfn a() {}\n",
        "if cfg!(windows) { 1 } else { 2 }\n",
        "#[cfg(not(windows))]\nfn a() {}\n",
        "#[cfg(any(target_os = \"linux\", windows))]\nfn a() {}\n",
        "#[cfg(any(\n    target_os = \"linux\",\n    windows,\n))]\nfn a() {}\n",
        "#[cfg_attr(windows, allow(dead_code))]\nfn a() {}\n",
    ] {
        assert!(mentions_windows(text), "{text}");
    }
}

#[test]
fn other_platforms_comments_and_longer_names_are_not_windows() {
    for text in [
        "#[cfg(unix)]\nfn a() {}\n",
        "#[cfg(target_os = \"linux\")]\nfn a() {}\n",
        "// #[cfg(windows)]\nfn a() {}\n",
        "#[cfg(feature = \"windows_sys\")]\nfn a() {}\n",
        "let windows = 3;\n",
        "use windows_sys::Win32;\n",
    ] {
        assert!(!mentions_windows(text), "{text}");
    }
}
