#![allow(
    clippy::unwrap_used,
    reason = "a completion or receipt that is missing fails the test"
)]

use std::sync::Arc;

use euhedral_core::generics::AbstractExecutor;
use euhedral_core::impls::DefaultExecutor;

use super::{Handoff, ReferenceError, ResumeError, on_file};

#[test]
fn a_completed_file_step_releases_the_starters_handle_before_sealing() {
    let only_file = Arc::new(());
    let starter_file = Arc::clone(&only_file);
    let result = Handoff::new();
    let receipt = Arc::clone(&result);
    on_file(
        Box::new(move |reply| {
            receipt.send((reply.unwrap(), Arc::into_inner(only_file).is_some()));
        }),
        move |then| {
            DefaultExecutor::new().run(then(Ok(17)));
            drop(starter_file);
            Ok(())
        },
    );
    assert_eq!(result.take(), Some((17, true)));
}

#[test]
fn a_file_step_can_complete_after_its_starter_returns() {
    let result = Handoff::new();
    let receipt = Arc::clone(&result);
    let mut pending = None;
    on_file(Box::new(move |reply| receipt.send(reply.unwrap())), |then| {
        pending = Some(then);
        Ok(())
    });
    assert_eq!(result.take(), None);
    DefaultExecutor::new().run(pending.unwrap()(Ok(17)));
    assert_eq!(result.take(), Some(17));
}

#[test]
fn a_refused_file_step_returns_its_submission_error() {
    let result = Handoff::new();
    let receipt = Arc::clone(&result);
    on_file::<()>(Box::new(move |reply| receipt.send(reply)), |_| Err(ResumeError::Offset));
    assert!(matches!(
        result.take(),
        Some(Err(ReferenceError::File(ResumeError::Offset)))
    ));
}
