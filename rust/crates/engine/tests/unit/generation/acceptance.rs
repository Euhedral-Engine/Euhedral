use super::*;

const EOS: u32 = 99;

/// The key the device's argmax writes for `token`.
fn key(token: u32) -> u64 {
    (0x3f80 << 32) | u64::from(0xFFFF_FFFF - token)
}

fn keys(tokens: &[u32]) -> Vec<u64> {
    tokens.iter().map(|token| key(*token)).collect()
}

/// Resolves rows `[t0, d1..]` and the selected token of each row.
fn resolve(rows: &[u32], selected: &[u32], budget: u32) -> Accepted {
    accept(&rows[1..], &keys(selected), &[EOS], budget)
}

#[test]
fn acceptance_counts_prefix_matches() {
    // Rows [t0, d1, d2, d3]; selections g0..g3.
    let none = resolve(&[5, 6, 7, 8], &[1, 2, 3, 4], 16);
    assert_eq!(none.accepted_drafts, 0);
    assert_eq!(none.outputs, [1]);
    assert_eq!(none.count, 1);

    let two = resolve(&[5, 6, 7, 8], &[6, 7, 3, 4], 16);
    assert_eq!(two.accepted_drafts, 2);
    assert_eq!(two.outputs, [6, 7, 3]);
    assert_eq!(two.count, 3);

    let all = resolve(&[5, 6, 7, 8], &[6, 7, 8, 9], 16);
    assert_eq!(all.accepted_drafts, 3);
    assert_eq!(all.outputs, [6, 7, 8, 9], "the full step adds the verifier's token");
    assert_eq!(all.count, 4);
    assert!(!all.unselected && all.eos_at.is_none());

    // A draft that matches only after a mismatch is not accepted.
    let late = resolve(&[5, 6, 7, 8], &[6, 0, 8, 9], 16);
    assert_eq!(late.accepted_drafts, 1);
    assert_eq!(late.outputs, [6, 0]);

    // No drafts: one row, one output.
    let single = accept(&[], &keys(&[3]), &[EOS], 16);
    assert_eq!((single.accepted_drafts, single.outputs.as_slice()), (0, [3].as_slice()));
}

#[test]
fn acceptance_cuts_at_eos() {
    let accepted_end = resolve(&[5, EOS, 7, 8], &[EOS, 7, 8, 9], 16);
    assert_eq!(
        accepted_end.accepted_drafts, 3,
        "the cut comes after the count of accepted drafts"
    );
    assert_eq!(accepted_end.outputs, [EOS], "the end token is never fed back");
    assert_eq!((accepted_end.count, accepted_end.eos_at), (1, Some(0)));

    let base_end = resolve(&[5, 6, 7, 8], &[6, EOS, 1, 2], 16);
    assert_eq!(base_end.outputs, [6, EOS]);
    assert_eq!((base_end.count, base_end.eos_at), (2, Some(1)));

    // Only the first end token counts.
    let twice = resolve(&[5, 6, EOS, 8], &[6, EOS, EOS, 2], 16);
    assert_eq!(twice.outputs, [6, EOS]);
    assert_eq!(twice.eos_at, Some(1));
}

#[test]
fn acceptance_respects_budget() {
    let budget = resolve(&[5, 6, 7, 8], &[6, 7, 8, 9], 2);
    assert_eq!(budget.outputs, [6, 7]);
    assert_eq!(budget.count, 2);
    assert_eq!(
        budget.accepted_drafts, 3,
        "the budget cuts the outputs, not the verifier's count"
    );
    // An end token past the budget is not reached.
    let past = resolve(&[5, 6, 7, 8], &[6, 7, EOS, 9], 2);
    assert_eq!(past.outputs, [6, 7]);
    assert_eq!(past.eos_at, None);
    // An end token at the budget is.
    let at = resolve(&[5, 6, 7, 8], &[6, EOS, 8, 9], 2);
    assert_eq!(at.outputs, [6, EOS]);
    assert_eq!(at.eos_at, Some(1));
    // A budget of one commits the verifier's first token only.
    let one = resolve(&[5, 6, 7, 8], &[6, 7, 8, 9], 1);
    assert_eq!(one.outputs, [6]);
}

#[test]
fn a_row_with_no_selectable_token_ends_the_outputs() {
    // The verifier's token after the accepted drafts is missing.
    let drafts = [6, 7];
    let mut selected = keys(&[6, 7]);
    selected.push(0);
    let missing = accept(&drafts, &selected, &[EOS], 16);
    assert_eq!(missing.outputs, [6, 7]);
    assert!(missing.unselected);
    // A missing row past a mismatch is never needed.
    let mut after = keys(&[1]);
    after.extend([0, 0]);
    let fine = accept(&drafts, &after, &[EOS], 16);
    assert_eq!(fine.outputs, [1]);
    assert!(!fine.unselected);
    // The budget cut before the missing row hides it.
    let cut = accept(&drafts, &selected, &[EOS], 2);
    assert_eq!(cut.outputs, [6, 7]);
    assert!(!cut.unselected);
}

/// The same cases as above, from the tokens the rows selected.
fn resolve_tokens(rows: &[u32], selected: &[u32], budget: u32) -> Accepted {
    accept_tokens(&rows[1..], selected, &[EOS], budget)
}

#[test]
fn tokens_resolve_as_the_keys_of_the_same_tokens_do() {
    let cases: [(&[u32], &[u32], u32); 8] = [
        (&[5, 6, 7, 8], &[1, 2, 3, 4], 16),
        (&[5, 6, 7, 8], &[6, 7, 3, 4], 16),
        (&[5, 6, 7, 8], &[6, 7, 8, 9], 16),
        (&[5, 6, 7, 8], &[6, 0, 8, 9], 16),
        (&[5, EOS, 7, 8], &[EOS, 7, 8, 9], 16),
        (&[5, 6, 7, 8], &[6, EOS, 1, 2], 16),
        (&[5, 6, 7, 8], &[6, 7, 8, 9], 2),
        (&[5, 6, 7, 8], &[6, 7, EOS, 9], 2),
    ];
    for (rows, selected, budget) in cases {
        assert_eq!(
            resolve_tokens(rows, selected, budget),
            resolve(rows, selected, budget),
            "rows {rows:?} selected {selected:?} budget {budget}"
        );
    }
}

#[test]
fn a_sampled_row_that_differs_ends_the_accepted_drafts_there() {
    // A draft is kept only while it is the token the row selected at its position.
    let accepted = resolve_tokens(&[5, 6, 7, 8], &[6, 9, 8, 4], 16);
    assert_eq!(accepted.accepted_drafts, 1);
    assert_eq!(accepted.outputs, [6, 9]);
    assert_eq!(accepted.count, 2);
    assert!(accepted.eos_at.is_none() && !accepted.unselected);
    // The stop token inside the accepted prefix ends the outputs, and is the last of them.
    let stopped = resolve_tokens(&[5, 6, EOS, 8], &[6, EOS, 8, 4], 16);
    assert_eq!(stopped.outputs, [6, EOS]);
    assert_eq!(stopped.eos_at, Some(1));
    // The budget ends them before a stop token past it.
    let cut = resolve_tokens(&[5, 6, 7, EOS], &[6, 7, EOS, 4], 2);
    assert_eq!(cut.outputs, [6, 7]);
    assert_eq!(cut.eos_at, None);
    // Fewer tokens than rows: the rows after the last one that selected are not there.
    let short = accept_tokens(&[6, 7], &[6], &[EOS], 16);
    assert_eq!(short.outputs, [6]);
    assert!(short.unselected);
}

#[test]
#[should_panic(expected = "at most one selected token per row")]
fn more_tokens_than_rows_is_refused() {
    accept_tokens(&[6], &[6, 7, 8], &[EOS], 16);
}
