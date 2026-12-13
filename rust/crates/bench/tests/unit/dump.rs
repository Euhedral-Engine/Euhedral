use std::time::Duration;

use super::*;

fn outcome(generated: usize) -> GenerationOutcome {
    GenerationOutcome {
        reason: FinishReason::Length,
        prompt_tokens: 4,
        generated,
        elapsed: Duration::ZERO,
        cached_prompt_tokens: 0,
    }
}

/// Drives a report with `rows` as `(step, logits bytes)` and returns what `teacher_forced_report` would decide.
fn run(rows: &[(usize, usize)], steps: usize, generated: usize) -> Result<Vec<u8>, ConfigError> {
    let done = Handoff::new();
    let waiting = Arc::clone(&done);
    let mut report = Report::new(Vec::new(), 4, done);
    for (step, width) in rows {
        report.row(*step, 7, &vec![0u8; *width]);
    }
    report.finished(outcome(generated));
    accept(await_value(&waiting), steps)
}

fn message(result: Result<Vec<u8>, ConfigError>) -> String {
    let ConfigError::Invalid(message) = result.expect_err("the report is refused");
    message
}

#[test]
fn a_complete_report_is_accepted() {
    let bytes = run(&[(0, 4), (1, 4), (2, 4)], 3, 3).unwrap();
    assert_eq!(bytes.len(), 3 * (4 + 4));
}

#[test]
fn a_row_of_the_wrong_width_refuses_the_report_naming_the_row() {
    // The engine counted all three steps; the report holds two rows.
    let text = message(run(&[(0, 4), (1, 6), (2, 4)], 3, 3));
    assert!(
        text.contains("row 1 has 6 bytes") && text.contains("after 1 of 3 rows"),
        "{text}"
    );
}

#[test]
fn a_row_out_of_order_refuses_the_report_naming_the_row() {
    let text = message(run(&[(0, 4), (2, 4), (1, 4)], 3, 3));
    assert!(text.contains("row 2 arrived when row 1 was next"), "{text}");
}

#[test]
fn missing_rows_and_a_short_run_refuse_the_report() {
    assert!(message(run(&[(0, 4), (1, 4)], 3, 3)).contains("2 of 3 rows arrived"));
    assert!(message(run(&[(0, 4), (1, 4), (2, 4)], 3, 2)).contains("after 2 of 3 steps"));
}
