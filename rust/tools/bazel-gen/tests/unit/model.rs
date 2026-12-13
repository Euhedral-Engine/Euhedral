//! The operating systems a dependency's target applies to.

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
