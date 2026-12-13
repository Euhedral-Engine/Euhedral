use super::*;

/// Drafts a step makes when its drafts carry these log-probabilities.
fn drafted(length: &DraftLength, log_probabilities: &[f64]) -> usize {
    let mut drafted = 1;
    let mut sum = log_probabilities[0];
    while length.continues(drafted, sum) {
        sum += log_probabilities[drafted];
        drafted += 1;
    }
    drafted
}

#[test]
fn draft_length_follows_the_confidence_table() {
    // A fixed length ignores confidence.
    let four = DraftLength::fixed(4).unwrap();
    assert!(!four.gated());
    assert_eq!(drafted(&four, &[-9.0; 5]), 4);
    assert_eq!(drafted(&four, &[0.0; 5]), 4);

    // A gated length drafts the least, then while the sum holds.
    let gated = DraftLength::new(3, 7, 1, -0.5).unwrap();
    assert!(gated.gated());
    assert_eq!(
        drafted(&gated, &[-2.0; 7]),
        3,
        "unconfident drafts still reach the least"
    );
    assert_eq!(drafted(&gated, &[-0.01; 8]), 7, "confident drafts run to the most");
    assert_eq!(
        drafted(&gated, &[-0.1, -0.1, -0.1, -0.1, -0.2, -0.1, -0.1]),
        5,
        "the sum crosses the threshold with the fifth draft, which is still made; the sixth is not"
    );
    assert_eq!(
        drafted(&gated, &[-0.25, -0.25, 0.0, -0.1, 0.0, 0.0, 0.0]),
        4,
        "a sum exactly at the threshold continues"
    );

    // A block step checks only at block boundaries.
    let blocks = DraftLength::new(3, 6, 3, -0.5).unwrap();
    assert_eq!(
        drafted(&blocks, &[-0.1, -0.1, -0.1, -5.0, -5.0, -5.0, -5.0]),
        6,
        "a confident first block drafts the whole second block however unconfident it is"
    );
    assert_eq!(
        drafted(&blocks, &[-0.1, -0.1, -0.4, 0.0, 0.0, 0.0, 0.0]),
        3,
        "an unconfident first block stops at the least"
    );
    assert_eq!(
        drafted(&DraftLength::new(3, 7, 3, -0.5).unwrap(), &[0.0; 8]),
        7,
        "the cap cuts a block short"
    );

    // An unscored draft stops at the least.
    assert_eq!(drafted(&DraftLength::new(3, 7, 1, -0.5).unwrap(), &[f64::NAN; 4]), 3);
}

#[test]
fn invalid_lengths_are_refused() {
    assert!(DraftLength::new(0, 3, 1, -1.0).is_err());
    assert!(DraftLength::new(4, 3, 1, -1.0).is_err());
    assert!(DraftLength::new(1, MAX_DRAFTS + 1, 1, -1.0).is_err());
    assert_eq!(DraftLength::new(1, 3, 1, f32::NAN), Err(DraftLengthError::Threshold));
    assert_eq!(DraftLength::new(1, 3, 0, -1.0), Err(DraftLengthError::Step));
    assert!(DraftLength::fixed(0).is_err());
    assert_eq!(DraftLength::fixed(MAX_DRAFTS).unwrap().most(), MAX_DRAFTS);
}
