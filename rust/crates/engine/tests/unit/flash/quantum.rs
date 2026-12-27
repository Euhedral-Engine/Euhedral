//! What a Flash-Next quantum admits: its rows fit the workspace, its tokens are in the vocabulary, and what it scores
//! fits the logits.

use euhedral_inference_model::workspace_layout::WorkspaceError;

use super::*;

const CAPACITY: WorkspaceRows = WorkspaceRows {
    rows: 4,
    logits_rows: 1,
};
const VOCABULARY: usize = 10;

#[test]
fn a_quantum_that_fits_the_workspace_and_the_vocabulary_is_admitted_with_the_rows_its_scoring_fills() {
    for (scoring, logits_rows) in [(ScoringKind::None, 0), (ScoringKind::Device, 1), (ScoringKind::Host, 1)] {
        assert_eq!(
            admit(&[0, 9, 3, 4], scoring, CAPACITY, VOCABULARY),
            Ok(logits_rows),
            "{scoring:?}"
        );
    }
}

#[test]
fn a_token_at_or_above_the_vocabulary_is_refused_with_its_row() {
    assert_eq!(
        admit(&[1, 10, 11], ScoringKind::None, CAPACITY, VOCABULARY),
        Err(QuantumError::TokenOutsideVocabulary {
            id: 10,
            row: 1,
            vocabulary: VOCABULARY
        })
    );
}

#[test]
fn more_rows_than_the_workspace_holds_are_refused() {
    assert_eq!(
        admit(&[0; 5], ScoringKind::None, CAPACITY, VOCABULARY),
        Err(QuantumError::Workspace(WorkspaceError::TooManyRows {
            rows: 5,
            capacity: 4
        }))
    );
}

#[test]
fn a_scoring_the_logits_cannot_hold_is_refused() {
    let none = WorkspaceRows {
        rows: 4,
        logits_rows: 0,
    };
    assert_eq!(admit(&[0], ScoringKind::None, none, VOCABULARY), Ok(0));
    for scoring in [ScoringKind::Device, ScoringKind::Host] {
        assert_eq!(
            admit(&[0], scoring, none, VOCABULARY),
            Err(QuantumError::Workspace(WorkspaceError::TooManyLogitsRows {
                rows: 1,
                capacity: 0
            })),
            "{scoring:?}"
        );
    }
}

#[test]
fn an_uploaded_input_record_needs_the_marker_of_its_upload() {
    assert!(check_upload(false, false).is_ok(), "nothing was uploaded");
    assert!(check_upload(true, true).is_ok(), "the upload's marker was recorded");
    assert!(
        matches!(check_upload(true, false), Err(StageError::Fatal(_))),
        "an upload with no marker was admitted"
    );
}

#[test]
fn singleton_prompt_arithmetic_is_reserved_for_one_qwen4_prefill_row() {
    use super::PromptArithmetic;

    for (qwen4, prefill, rows, verifies, expected) in [
        (true, true, 1, false, PromptArithmetic::Singleton),
        (true, false, 1, false, PromptArithmetic::Ordinary),
        (true, true, 1, true, PromptArithmetic::Ordinary),
        (true, true, 0, false, PromptArithmetic::Ordinary),
        (true, true, 2, false, PromptArithmetic::Ordinary),
        (false, true, 1, false, PromptArithmetic::Ordinary),
    ] {
        assert_eq!(PromptArithmetic::for_step(qwen4, prefill, rows, verifies), expected);
    }
}
