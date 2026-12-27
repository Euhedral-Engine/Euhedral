use super::*;

#[test]
fn a_bank_is_published_only_after_its_copy_is_confirmed_and_the_request_is_live() {
    let copied = Ok::<_, &str>(());
    assert!(publication_result(Some(true), copied, false).is_ok());
    let refused = publication_result(Some(true), Err("copy refused"), false).unwrap_err();
    assert_eq!(refused.error, "copy refused");
    assert!(!refused.uncertain);
    let cancelled = publication_result(Some(true), copied, true).unwrap_err();
    assert!(cancelled.error.contains("cancelled"));
    assert!(!cancelled.uncertain);

    for confirmation in [None, Some(false)] {
        let failure = publication_result(confirmation, copied, true).unwrap_err();
        assert!(failure.uncertain, "an unconfirmed copy retains both allocations");
    }
}
