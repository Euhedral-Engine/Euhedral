//! The score command's refusals: a reference it cannot read is a run failure that names its file, and a wrong argument
//! is a usage failure.

#![allow(
    clippy::disallowed_methods,
    reason = "a test file: it writes its reference file before the command runs"
)]

use std::fs;
use std::path::PathBuf;

use super::{Failure, score_command};

/// Writes `bytes` to a reference file in `directory` and runs `score` on it. The run stops at the reference's read, before
/// any engine starts and before the artifact is opened.
fn score_reference(directory: &tempfile::TempDir, bytes: &[u8]) -> (PathBuf, Result<u8, Failure>) {
    let reference = directory.path().join("reference.kld");
    fs::write(&reference, bytes).unwrap();
    let args: Vec<String> = [
        "--artifact",
        "model.edrl",
        "--results",
        "results.txt",
        "--cuda-library",
        "unused.so",
        "--reference",
    ]
    .map(String::from)
    .into_iter()
    .chain([
        reference.display().to_string(),
        "--name".to_string(),
        "reference".to_string(),
    ])
    .collect();
    (reference, score_command(&args))
}

#[test]
fn an_empty_reference_is_a_run_failure_naming_its_file() {
    let directory = tempfile::tempdir().unwrap();
    let (reference, outcome) = score_reference(&directory, b"");
    let Err(Failure::RunFailed(message)) = outcome else {
        panic!("an empty reference is a failed run, not a usage mistake");
    };
    assert!(
        message.contains(&reference.display().to_string()),
        "the failure names the reference file: {message}"
    );
    assert!(message.contains("ends inside the header"), "{message}");
}

#[test]
fn a_reference_with_a_cut_short_header_is_a_run_failure_naming_its_file() {
    let directory = tempfile::tempdir().unwrap();
    let (reference, outcome) = score_reference(&directory, b"_logits_\x00\x00");
    let Err(Failure::RunFailed(message)) = outcome else {
        panic!("a reference cut short in its header is a failed run, not a usage mistake");
    };
    assert!(
        message.contains(&reference.display().to_string()),
        "the failure names the reference file: {message}"
    );
    assert!(message.contains("ends inside the header: 10 of 20 bytes"), "{message}");
}

#[test]
fn an_unknown_score_option_is_a_usage_failure() {
    let outcome = score_command(&["--bogus".to_string()]);
    let Err(Failure::Usage(message)) = outcome else {
        panic!("an unknown option is a usage mistake");
    };
    assert!(message.contains("--bogus"), "{message}");
}
