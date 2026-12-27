use std::path::Path;

use super::*;

fn run_words(words: &[&str]) -> Outcome {
    run(&words.iter().map(|word| word.to_string()).collect::<Vec<_>>())
}

#[test]
fn the_commands_have_distinct_names() {
    let mut names: Vec<&str> = COMMANDS.iter().map(|command| command.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), COMMANDS.len());
}

#[test]
fn no_command_and_an_unknown_command_print_the_usage() {
    let none = run_words(&[]);
    assert_eq!(none.code, EXIT_USAGE);
    assert!(none.message.contains("calibrate --model"));
    let unknown = run_words(&["frobnicate"]);
    assert_eq!(unknown.code, EXIT_USAGE);
    assert!(unknown.message.starts_with("unknown command 'frobnicate'"));
}

#[test]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
fn the_flags_of_package_tokenizer_are_checked_before_anything_runs() {
    let words = |words: &[&str]| words.iter().map(|word| word.to_string()).collect::<Vec<_>>();
    let parsed = package::parse(&words(&["--artifact", "a", "--tokenizer=c", "--out", "o"])).unwrap();
    assert_eq!(parsed.out.as_deref(), Some(Path::new("o")));
    assert!(package::parse(&words(&["--artifact", "a"])).is_err());
    assert!(package::parse(&words(&["--artifact", "a", "--artifact", "b", "--tokenizer", "c"])).is_err());
    assert!(package::parse(&words(&["--artifact", "a", "--tokenizer", "c", "--bogus"])).is_err());
    assert!(package::parse(&words(&["--artifact"])).is_err());
    assert_eq!(run_words(&["package-tokenizer"]).code, EXIT_USAGE);
}

#[test]
fn a_dropped_command_is_known_but_not_listed() {
    for name in ["train-blocks", "train-model", "rotate"] {
        assert_eq!(run_words(&[name]).code, EXIT_NOT_AVAILABLE);
        assert!(!usage().lines().any(|line| line.trim_start().starts_with(name)));
    }
}

#[test]
fn export_int8_head_lists_its_cpu_only_arguments_and_refuses_invalid_requests() {
    let help = run_words(&["export-int8-head", "--help"]);
    assert_eq!(help.code, EXIT_OK);
    assert!(help.message.contains("--artifact ARTIFACT --out PACK"));
    assert_eq!(
        run_words(&["export-int8-head", "--artifact", "missing"]).code,
        EXIT_USAGE
    );
    assert_eq!(
        run_words(&["export-int8-head", "--artifact=a", "--out=b", "--out=c"]).code,
        EXIT_USAGE
    );
    let outcome = run_words(&[
        "export-int8-head",
        "--artifact",
        "nonexistent-head.edrl",
        "--out",
        "nonexistent-pack.int8",
    ]);
    assert_eq!(outcome.code, EXIT_RUN_FAILED);
    assert!(outcome.message.contains("nonexistent-head.edrl"));
}
