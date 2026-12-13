use std::collections::BTreeMap;
use std::fs::{create_dir, read_dir, read_to_string, write as write_file};

use euhedral_inference_quantization::mixed::{Key, Shape};

use super::*;

fn words(words: &[&str]) -> Vec<String> {
    words.iter().map(|word| word.to_string()).collect()
}

const MINIMAL: [&str; 6] = ["--source", "nvfp4=a.edrl", "--base", "nvfp4", "--out", "COSTS.json"];

#[test]
fn the_flags_default_to_the_rows_repeats_and_rotation_of_the_command() {
    let flags = parse(&words(&MINIMAL)).unwrap();
    assert_eq!(flags.rows, DEFAULT_ROWS.to_vec());
    assert_eq!((flags.repeats, flags.rotate_mib), (DEFAULT_REPEATS, DEFAULT_ROTATE_MIB));
    assert_eq!(flags.sources.get(&QuantOption::Nvfp4), Some(&PathBuf::from("a.edrl")));
}

#[test]
fn the_flags_set_the_rows_repeats_and_rotation() {
    let mut args = words(&MINIMAL);
    args.extend(words(&["--rows", "1, 4,512", "--repeats", "5", "--rotate-mib", "0"]));
    let flags = parse(&args).unwrap();
    assert_eq!((flags.rows, flags.repeats, flags.rotate_mib), (vec![1, 4, 512], 5, 0));
}

#[test]
fn an_unknown_option_and_malformed_flags_are_refused() {
    let with = |extra: &[&str]| {
        let mut args = words(&MINIMAL);
        args.extend(words(extra));
        parse(&args)
    };
    assert!(parse(&words(&["--source", "nvfp4=a", "--base", "trellis-9.0", "--out", "o"])).is_err());
    assert!(parse(&words(&["--source", "int8=a", "--base", "nvfp4", "--out", "o"])).is_err());
    assert!(parse(&words(&["--source", "nvfp4", "--base", "nvfp4", "--out", "o"])).is_err());
    assert!(with(&["--source", "nvfp4=b"]).is_err());
    assert!(with(&["--rows", "1,0"]).is_err());
    assert!(with(&["--rows", ""]).is_err());
    assert!(with(&["--repeats", "0"]).is_err());
    assert!(with(&["--bogus", "1"]).is_err());
    assert!(with(&["--repeats"]).is_err());
    assert!(parse(&words(&["--source", "nvfp4=a", "--base", "trellis-3.0", "--out", "o"])).is_err());
    assert!(parse(&words(&["--source", "nvfp4=a", "--base", "nvfp4"])).is_err());
}

fn table() -> CostTable {
    let key = Key {
        shape: Shape { input: 64, output: 128 },
        option: QuantOption::Nvfp4,
        rows: 4,
    };
    CostTable::new(BTreeMap::from([(key, 12.5)]), 0.0, BTreeMap::new())
}

#[test]
fn a_written_table_is_whole_under_its_name_and_leaves_no_part() {
    let directory = tempfile::tempdir().unwrap();
    let out = directory.path().join("COSTS.json");
    write(&out, &table()).unwrap();
    let read = CostTable::parse(&read_to_string(&out).unwrap()).unwrap();
    assert_eq!(read, table());
    let names: Vec<_> = read_dir(directory.path()).unwrap().collect();
    assert_eq!(names.len(), 1);
}

#[test]
fn a_failed_write_leaves_no_output_and_no_part_and_keeps_an_earlier_output() {
    let directory = tempfile::tempdir().unwrap();
    // The destination is a directory: the rename onto it fails after the part was written.
    let out = directory.path().join("COSTS.json");
    create_dir(&out).unwrap();
    write_file(out.join("keep"), b"earlier").unwrap();
    assert!(write(&out, &table()).is_err());
    assert!(out.join("keep").is_file());
    assert!(!part_of(&out).exists());
}

#[test]
fn an_output_in_a_missing_directory_is_refused_before_any_source_is_opened() {
    let directory = tempfile::tempdir().unwrap();
    let out = directory.path().join("missing").join("COSTS.json");
    let outcome = run(&words(&[
        "--source",
        "nvfp4=no-such-artifact.edrl",
        "--base",
        "nvfp4",
        "--out",
        out.to_str().unwrap(),
        "--cuda-library",
        "no-such-library.so",
    ]));
    assert_eq!(outcome.code, EXIT_USAGE);
    assert!(
        outcome.message.contains("--out") && outcome.message.contains("COSTS.json"),
        "{}",
        outcome.message
    );
}

#[test]
fn a_writable_output_passes_the_check_and_leaves_nothing_behind() {
    let directory = tempfile::tempdir().unwrap();
    check_out(&directory.path().join("COSTS.json")).unwrap();
    assert_eq!(read_dir(directory.path()).unwrap().count(), 0);
}
