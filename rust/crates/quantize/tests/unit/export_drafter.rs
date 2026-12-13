#![allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]

use std::path::Path;

use super::*;

fn words(words: &[&str]) -> Vec<String> {
    words.iter().map(|word| word.to_string()).collect()
}

#[test]
fn the_parameters_are_optional_and_the_other_flags_are_not() {
    let plain = flags(&words(&["--model", "m", "--artifact", "a", "--out", "o"])).unwrap();
    assert_eq!(plain.parameters, None);
    assert_eq!(plain.out, Path::new("o"));
    let trained = flags(&words(&[
        "--out",
        "o",
        "--parameters",
        "p",
        "--artifact",
        "a",
        "--model",
        "m",
    ]))
    .unwrap();
    assert_eq!(trained.parameters.as_deref(), Some(Path::new("p")));
    for skip in ["--model", "--artifact", "--out"] {
        let mut args = words(&["--model", "m", "--artifact", "a", "--out", "o"]);
        let at = args.iter().position(|arg| arg == skip).unwrap();
        args.drain(at..at + 2);
        assert!(flags(&args).unwrap_err().contains("needs --model"), "without {skip}");
    }
}

#[test]
fn a_flag_that_is_unknown_or_valueless_is_refused() {
    let base = ["--model", "m", "--artifact", "a", "--out", "o"];
    let with = |extra: &[&str]| words(&[base.as_slice(), extra].concat());
    assert!(
        flags(&with(&["--bogus", "1"]))
            .unwrap_err()
            .contains("unknown export-drafter option --bogus")
    );
    assert!(flags(&with(&["--parameters"])).unwrap_err().contains("needs a value"));
}
