#![allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]

use super::*;

#[test]
fn a_run_is_stalled_only_when_no_call_finished_since_the_last_look() {
    let mut watch = Watch { last: 0 };
    assert!(watch.stalled(0), "nothing finished at all");
    assert!(!watch.stalled(3));
    assert!(!watch.stalled(4));
    assert!(watch.stalled(4));
    assert!(!watch.stalled(5), "a beat after a stall counts again");
}

#[test]
fn an_answer_already_given_ends_the_following_at_once() {
    let (wait, reply) = pair();
    reply.beat().unwrap();
    reply.send(Ok(3));
    assert_eq!(wait.follow(STALL).unwrap(), 3);
}

#[test]
fn a_run_dropped_without_an_answer_ends_the_following_with_the_reason() {
    let (wait, reply) = pair::<u32>();
    drop(reply);
    assert!(matches!(wait.follow(STALL), Err(RunError::Broken(message)) if message.contains("without answering")));
}

#[test]
fn a_run_that_finishes_no_call_and_gives_no_answer_fails_naming_what_never_happened() {
    let (wait, reply) = pair::<u32>();
    let error = wait.follow(Duration::from_millis(20)).unwrap_err();
    assert!(
        matches!(&error, RunError::Broken(message) if message.contains("finished no window, update, read or write")),
        "{error}"
    );
    drop(reply);
}

#[test]
fn a_run_given_up_as_hung_is_told_so_at_its_next_finished_call() {
    let (wait, reply) = pair::<u32>();
    reply.beat().unwrap();
    wait.follow(Duration::from_millis(20)).unwrap_err();
    let error = reply.beat().unwrap_err();
    assert!(
        matches!(&error, RunError::Broken(message) if message.contains("given up as hung")),
        "{error}"
    );
}

#[test]
fn the_first_answer_counts() {
    let (wait, reply) = pair();
    reply.send(Ok(1));
    reply.send(Ok(2));
    reply.send(Err(RunError::Broken("late".to_owned())));
    assert_eq!(wait.block().unwrap(), 1);
}

#[test]
fn a_reply_dropped_unanswered_answers_that_it_ended() {
    let (wait, reply) = pair::<u32>();
    drop(reply);
    let error = wait.block().unwrap_err();
    assert!(matches!(error, RunError::Broken(message) if message.contains("without answering")));
}

#[test]
fn an_answer_survives_the_drop_of_its_reply() {
    let (wait, reply) = pair();
    reply.send(Ok(7));
    drop(reply);
    assert_eq!(wait.block().unwrap(), 7);
}

#[test]
fn a_call_that_cannot_start_returns_its_own_error() {
    let result = call::<u32, RunError>(|_| Err(RunError::Broken("no start".to_owned())));
    assert!(matches!(result, Err(RunError::Broken(message)) if message == "no start"));
}

#[test]
fn a_call_returns_what_its_continuation_answers() {
    let result = call::<u32, RunError>(|reply| {
        reply.send(Ok(5));
        Ok(())
    });
    assert_eq!(result.unwrap(), 5);
}
