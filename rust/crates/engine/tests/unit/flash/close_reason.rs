use super::*;

#[test]
fn a_spent_sequence_claim_reports_the_original_window_and_retained_bytes() {
    let outcome = Release::from_close(Err(CloseRefusal::Deadline), Some(Duration::from_millis(750)), || {
        panic!("cache closed before the sequence owner")
    });
    let (result, fate) = concluded(outcome);
    assert!(fate.kept && !fate.freed);
    assert!(matches!(result, Err(EngineError::Runtime(message))
        if message.contains("750 ms shutdown window") && message.contains("64 bytes")));
}

#[test]
fn unconfirmed_external_retirement_keeps_the_model_with_its_own_reason() {
    let outcome = Release::from_close(Err(CloseRefusal::ExternalRetirement), None, || {
        panic!("cache closed before external retirement")
    });
    let (result, fate) = concluded(outcome);
    assert!(fate.kept && !fate.freed);
    assert!(matches!(result, Err(EngineError::Runtime(message))
        if message.contains("no confirmed retirement") && message.contains("64 bytes")));
}
