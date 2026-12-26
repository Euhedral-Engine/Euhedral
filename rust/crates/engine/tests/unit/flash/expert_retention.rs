use super::*;

#[test]
fn flash_teardown_frees_expert_backing_only_after_confirmed_device_writes() {
    let unconfirmed = Release::decide(true, || true).after_teardown(|| false);
    assert!(matches!(
        unconfirmed,
        Release::Keep("the device did not confirm every expert write")
    ));

    let retired = Release::decide(true, || true).after_teardown(|| true);
    assert!(matches!(retired, Release::Free));
}
