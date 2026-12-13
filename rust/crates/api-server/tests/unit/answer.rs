use super::*;

fn answered() -> Option<Record> {
    Some(Record::Answered(Completed {
        parts: Vec::new(),
        reason: FinishReason::End,
        stop_sequence: None,
        result: GenerationResult {
            completion_tokens: 1,
            stop_token_reached: true,
            token_ids: Vec::new(),
            reasoning_tokens: 0,
            cached_prompt_tokens: 0,
        },
        streamed_calls: 0,
    }))
}

#[test]
fn an_answer_whose_stream_was_completed_is_recorded_as_answered() {
    assert!(matches!(
        recorded_after_end(answered(), true),
        Some(Record::Answered(_))
    ));
}

#[test]
fn an_answer_whose_stream_was_reset_at_its_end_is_recorded_as_a_client_that_left() {
    let Some(Record::Failed(error, outcome, log)) = recorded_after_end(answered(), false) else {
        panic!("the answer was not recorded as a failure");
    };
    assert_eq!(error, ApiError::client_closed());
    assert_eq!(outcome, Outcome::Cancelled);
    assert_eq!(log, None);
}

#[test]
fn a_failure_or_nothing_is_recorded_as_it_was_whatever_became_of_the_stream() {
    assert!(recorded_after_end(None, false).is_none());
    let failed = Some(Record::Failed(ApiError::server_error(), Outcome::Failed, None));
    assert!(matches!(
        recorded_after_end(failed, false),
        Some(Record::Failed(_, Outcome::Failed, None))
    ));
}
