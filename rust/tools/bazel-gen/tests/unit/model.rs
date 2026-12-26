//! Operating-system applicability and test target coverage.

use std::path::PathBuf;
use std::{env, process};

use super::*;

#[test]
fn linux_or_android_target_applies_to_linux_only() {
    let target = "cfg(any(target_os = \"linux\", target_os = \"android\"))";
    assert_eq!(applies(Some(target)), Ok(Applies::Linux));
}

#[test]
fn modelled_targets_map_to_their_own_family() {
    assert_eq!(applies(None), Ok(Applies::Always));
    assert_eq!(applies(Some("cfg(unix)")), Ok(Applies::Unix));
    assert_eq!(applies(Some("cfg(windows)")), Ok(Applies::Windows));
}

#[test]
fn target_that_is_not_modelled_is_refused() {
    let wider = "cfg(any(target_os = \"linux\", target_os = \"macos\"))";
    let Err(error) = applies(Some(wider)) else {
        panic!("a cfg the model cannot express is refused");
    };
    assert!(error.contains(wider), "{error}");
}

#[test]
fn a_host_target_cannot_hide_ignored_cases_in_a_sibling_module() {
    let scratch = env::var_os("TEST_TMPDIR").map_or_else(env::temp_dir, PathBuf::from);
    let root = scratch.join(format!("bazel-gen-mixed-tests-{}", process::id()));
    let dir = "package";
    let package = root.join(dir);
    fs::create_dir_all(&package).unwrap();
    fs::write(package.join("host.rs"), "#[test]\nfn host() {}\n").unwrap();
    fs::write(package.join("sibling.rs"), "#[test]\n#[ignore]\nfn ignored() {}\n").unwrap();
    let tests = [Target {
        name: "integration".into(),
        root: "host.rs".into(),
    }];
    let siblings = BTreeMap::from([("integration".into(), vec!["sibling.rs".into()])]);
    let detected = scan_mixed(&root, dir, &tests, &siblings);
    fs::remove_dir_all(&root).unwrap();
    assert_eq!(
        detected,
        Ok(BTreeMap::from([("integration".into(), "package/sibling.rs".into())]))
    );
}
