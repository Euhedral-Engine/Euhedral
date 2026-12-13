use super::*;
use euhedral_inference_settings::SpeculationMode;

#[test]
fn the_engine_settings_turn_speculation_off() {
    let parsed = flags(&words(
        "--artifact a --results r --reference x --name n --library lib.so",
    ))
    .unwrap();
    assert_eq!(settings(&parsed, 512).unwrap().speculation.mode, SpeculationMode::None);
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

#[test]
fn references_pair_with_their_names_and_the_forcing_defaults_to_the_references() {
    let parsed = flags(&words(
        "--artifact a.edrl --results r.txt --reference x.kld --name x --reference y.kld --name y --batch 2",
    ))
    .unwrap();
    assert_eq!(
        parsed.references,
        [
            (PathBuf::from("x.kld"), "x".to_owned()),
            (PathBuf::from("y.kld"), "y".to_owned())
        ]
    );
    assert_eq!((parsed.rows, parsed.batch), (DEFAULT_ROWS, 2));
    assert_eq!(parsed.library, None);
    assert!(parsed.values.is_none());
}

#[test]
fn rows_and_batch_keep_to_the_caps_of_the_reference_command() {
    let with = |extra: &str| {
        flags(&words(&format!(
            "--artifact a --results r --reference x --name n --library lib.so {extra}"
        )))
    };
    let ok = with("--rows 8 --batch 4 --host-mib 512 --workers 2").unwrap();
    assert_eq!((ok.rows, ok.batch, ok.host_mib, ok.workers), (8, 4, Some(512), Some(2)));
    assert_eq!(ok.library, Some(PathBuf::from("lib.so")));
    for refused in ["--rows 9", "--rows 0", "--batch 0", "--rows 8 --batch 5", "--workers 0"] {
        assert!(with(refused).is_err(), "{refused}");
    }
    assert!(with("--rows 4 --batch 8").is_ok());
}

#[test]
fn missing_and_malformed_flags_are_usage_errors_and_nothing_is_started() {
    for bad in [
        "--artifact a --results r",
        "--artifact a --results r --reference x",
        "--artifact a --results r --reference x --name n --name m",
        "--artifact a --results r --reference x --name n --rows 0",
        "--artifact a --results r --reference x --name n --batch many",
        "--artifact a --results r --reference x --name n --frob 1",
        "--artifact a --reference x --name n",
    ] {
        let outcome = run(&words(bad));
        assert_eq!(outcome.code, EXIT_USAGE, "{bad}");
    }
}

#[test]
fn the_values_file_is_three_counts_then_the_values_chunk_after_chunk() {
    let bytes = values_file(&[vec![1.0, 2.0], vec![3.0, 4.0]], 1);
    assert_eq!(bytes.len(), 12 + 32);
    assert_eq!(&bytes[..12], [2, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0]);
    assert_eq!(&bytes[12..20], 1.0f64.to_le_bytes());
    assert_eq!(&bytes[36..44], 4.0f64.to_le_bytes());
}
