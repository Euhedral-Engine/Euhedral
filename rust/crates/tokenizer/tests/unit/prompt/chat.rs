use super::*;

/// One token per whitespace-separated word: enough to exercise sizing deterministically.
fn count(text: &str) -> Result<usize, TokenizerError> {
    Ok(text.split_whitespace().count())
}

#[test]
fn large_targets_quote_the_document_within_the_target() {
    for task in 0..TASKS {
        let built = build(task, 2000, count).unwrap();
        assert!(built.tokens <= 2000);
        assert!(built.tokens > 1500, "fills most of the target: {}", built.tokens);
        assert!(built.text.starts_with("<|im_start|>user\nHere is a document:"));
        assert!(built.text.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        assert_eq!(count(&built.text).unwrap(), built.tokens);
    }
}

#[test]
fn short_targets_use_standalone_tasks() {
    for task in 0..TASKS {
        let built = build(task, 40, count).unwrap();
        assert!(!built.text.contains("Here is a document"));
        assert!(built.tokens <= 40);
    }
}

#[test]
fn a_target_below_the_standalone_prompt_is_refused() {
    assert!(matches!(
        build(0, 5, count),
        Err(PromptError::TargetTooSmall { target: 5, .. })
    ));
    assert!(matches!(build(0, 0, count), Err(PromptError::ZeroTarget)));
}

#[test]
fn a_target_between_the_shortest_and_the_longest_standalone_prompt_is_refused_whole() {
    // All four tasks are built, and the target is refused when any standalone prompt is above it.
    let words: Vec<usize> = STANDALONE_TASKS
        .iter()
        .map(|task| count(&chat(None, task)).unwrap())
        .collect();
    let shortest = *words.iter().min().unwrap();
    let longest = *words.iter().max().unwrap();
    assert!(shortest < longest, "the tasks differ in length: {words:?}");
    let target = shortest;
    let shortest_task = words.iter().position(|&tokens| tokens == shortest).unwrap();
    // The shortest task alone fits, as the old per-iteration build allowed.
    assert!(build(shortest_task, target, count).is_ok());
    let refused = build_all(target, count).unwrap_err();
    assert!(matches!(refused, PromptError::TargetTooSmall { target: t, .. } if t == target));
    // At the longest standalone prompt every task fits.
    let built = build_all(longest, count).unwrap();
    assert_eq!(built.len(), TASKS);
    assert!(built.iter().all(|prompt| prompt.tokens <= longest));
}

#[test]
fn building_is_deterministic_and_tasks_differ() {
    assert_eq!(build(1, 2000, count).unwrap(), build(1, 2000, count).unwrap());
    assert_ne!(build(0, 2000, count).unwrap().text, build(1, 2000, count).unwrap().text);
    assert_eq!(build(1, 2000, count).unwrap(), build(1 + TASKS, 2000, count).unwrap());
}

#[test]
fn crlf_checkouts_build_the_same_prompts() {
    let lf = DOCUMENT.replace("\r\n", "\n");
    let crlf = lf.replace('\n', "\r\n");
    assert_eq!(
        build_from(2, 2000, &lf, count).unwrap(),
        build_from(2, 2000, &crlf, count).unwrap()
    );
    assert_eq!(build_from(2, 2000, &lf, count).unwrap(), build(2, 2000, count).unwrap());
}

#[test]
fn trailing_empty_paragraphs_are_dropped_like_javas_split() {
    assert_eq!(paragraphs("a\n\nb\n\n\n\n"), ["a", "b"]);
    assert_eq!(paragraphs("a\n\n\n\nb"), ["a", "", "b"]);
    assert_eq!(paragraphs("a"), ["a"]);
}

#[test]
fn a_document_that_adds_too_little_falls_back_to_the_standalone_task() {
    // Room for the first paragraph but fewer than 64 tokens beyond the standalone prompt.
    let built = build_from(0, 60, "tiny document\n\nsecond paragraph", count).unwrap();
    assert!(!built.text.contains("Here is a document"));
}
