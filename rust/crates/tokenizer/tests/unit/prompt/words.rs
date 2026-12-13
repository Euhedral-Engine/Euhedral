use super::*;
use crate::prompt::sha256_hex;

/// One token per word plus one for a trailing period.
fn count(text: &str) -> Result<usize, TokenizerError> {
    Ok(text.split(' ').count() + usize::from(text.ends_with('.')))
}

#[test]
fn reaches_the_target_deterministically() {
    let first = build(100, 5, count).unwrap();
    let second = build(100, 5, count).unwrap();
    assert_eq!(first.text, second.text);
    assert_eq!(first.tokens, 100);
    assert_ne!(sha256_hex(&first.text), sha256_hex(&build(100, 6, count).unwrap().text));
}

#[test]
fn words_come_from_the_list_in_draw_order() {
    let built = build(8, DEFAULT_SEED, count).unwrap();
    // The indices are the first draws of the generator for this seed; this test fixes them, as the order the words
    // are drawn in.
    let expected: Vec<&str> = [36, 49, 6, 25, 30, 62, 47, 44]
        .iter()
        .map(|index| WORDS[*index])
        .collect();
    assert_eq!(built.text.split(' ').collect::<Vec<_>>(), expected);
}

#[test]
fn reports_the_actual_count_when_the_target_cannot_be_hit_exactly() {
    // Every word costs two tokens, so an odd target is unreachable and must not be claimed.
    let built = build(7, 1, |text| Ok(text.split(' ').count() * 2)).unwrap();
    assert_eq!(built.tokens, 6);
    assert!(matches!(
        build(1, 1, |_| Ok(2)),
        Err(PromptError::TargetTooSmall { target: 1, shortest: 2 })
    ));
}

#[test]
fn a_punctuation_suffix_fills_the_last_token() {
    // Two tokens per word, and a trailing comma adds one: a target of 7 takes three words and the comma, since the
    // period before it adds nothing.
    let built = build(7, 1, |text| {
        Ok(text.split(' ').count() * 2 + usize::from(text.ends_with(',')))
    })
    .unwrap();
    assert_eq!(built.tokens, 7);
    assert!(built.text.ends_with(','));
    assert_eq!(built.text.split(' ').count(), 3);
}

#[test]
fn a_zero_target_is_refused() {
    assert!(matches!(build(0, 1, count), Err(PromptError::ZeroTarget)));
}
