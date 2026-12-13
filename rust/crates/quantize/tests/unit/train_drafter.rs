#![allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]

use super::*;

fn words(words: &[&str]) -> Vec<String> {
    words.iter().map(|word| word.to_string()).collect()
}

const REQUIRED: [&str; 10] = [
    "--corpus",
    "c",
    "--model",
    "m",
    "--artifact",
    "a",
    "--out",
    "o",
    "--cuda-libraries",
    "l",
];

fn with(extra: &[&str]) -> Vec<String> {
    words(&[REQUIRED.as_slice(), extra].concat())
}

#[test]
fn the_defaults_are_javas() {
    let parsed = flags(&with(&[])).unwrap();
    assert_eq!(parsed.settings, Training::default());
    assert_eq!(parsed.stop_after_saves, 0);
    assert_eq!(parsed.library, None);
    assert_eq!(parsed.out, PathBuf::from("o"));
    assert_eq!(
        (
            parsed.settings.depths,
            parsed.settings.rows,
            parsed.settings.keys,
            parsed.settings.tokens
        ),
        (4, 1024, 4096, 16384)
    );
}

#[test]
fn every_value_flag_sets_its_own_setting() {
    let parsed = flags(&with(&[
        "--depths",
        "3",
        "--rows",
        "256",
        "--keys",
        "512",
        "--tokens",
        "100",
        "--epochs",
        "2",
        "--projection-rate",
        "0.5",
        "--norm-rate",
        "0.25",
        "--warmup",
        "7",
        "--holdout",
        "9",
        "--evaluate-every",
        "11",
        "--limit",
        "13",
        "--stop-after-saves",
        "1",
        "--library",
        "lib.so",
    ]))
    .unwrap();
    let settings = Training {
        depths: 3,
        rows: 256,
        keys: 512,
        tokens: 100,
        epochs: 2,
        projection_rate: 0.5,
        norm_rate: 0.25,
        warmup: 7,
        holdout: 9,
        evaluate_every: 11,
        limit: 13,
    };
    assert_eq!(parsed.settings, settings);
    assert_eq!(parsed.stop_after_saves, 1);
    assert_eq!(parsed.library, Some(PathBuf::from("lib.so")));
}

#[test]
fn a_missing_required_flag_is_refused() {
    for skip in (0..REQUIRED.len()).step_by(2) {
        let mut args = words(&REQUIRED);
        args.drain(skip..skip + 2);
        assert!(
            flags(&args).unwrap_err().contains("needs --corpus"),
            "without {}",
            REQUIRED[skip]
        );
    }
}

#[test]
fn a_flag_that_is_unknown_valueless_or_not_a_number_is_refused() {
    assert!(
        flags(&with(&["--bogus", "1"]))
            .unwrap_err()
            .contains("unknown train-drafter option --bogus")
    );
    assert!(flags(&with(&["--depths"])).unwrap_err().contains("needs a value"));
    assert!(
        flags(&with(&["--depths", "x"]))
            .unwrap_err()
            .contains("whole number, not \"x\"")
    );
    assert!(flags(&with(&["--depths", "-1"])).unwrap_err().contains("whole number"));
    assert!(
        flags(&with(&["--norm-rate", "fast"]))
            .unwrap_err()
            .contains("needs a number, not \"fast\"")
    );
    assert!(
        flags(&with(&["--limit", "many"]))
            .unwrap_err()
            .contains("whole number, not \"many\"")
    );
}

#[test]
fn the_flags_that_take_no_value_set_only_their_own_switch() {
    let parsed = flags(&with(&["--fresh", "--poison-memory", "--fail-in-save", "2"])).unwrap();
    assert!(parsed.fresh);
    assert_eq!(parsed.poison, Some(0xff));
    assert_eq!(parsed.fail_in_save, 2);
    assert_eq!(parsed.settings, Training::default());
    let plain = flags(&with(&[])).unwrap();
    assert!((plain.fresh, plain.poison, plain.fail_in_save) == (false, None, 0));
}

#[test]
fn the_stall_is_half_an_hour_unless_asked_for_and_never_nothing() {
    assert_eq!(flags(&with(&[])).unwrap().stall, STALL);
    assert_eq!(
        flags(&with(&["--stall-seconds", "90"])).unwrap().stall,
        Duration::from_secs(90)
    );
    assert!(
        flags(&with(&["--stall-seconds", "0"]))
            .unwrap_err()
            .contains("at least 1 second")
    );
}

#[test]
fn settings_the_run_cannot_work_with_are_refused_before_anything_starts() {
    for bad in [
        ["--holdout", "0"],
        ["--epochs", "0"],
        ["--tokens", "0"],
        ["--depths", "17"],
        ["--projection-rate", "0"],
        ["--norm-rate", "NaN"],
        ["--keys", "100"],
    ] {
        assert!(flags(&with(&bad)).is_err(), "{bad:?}");
    }
}
