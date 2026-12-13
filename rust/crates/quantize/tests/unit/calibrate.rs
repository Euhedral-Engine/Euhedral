use super::*;
use euhedral_inference_quantization::calibrate::manifest::{Manifest, differences};
use euhedral_inference_quantization::exl3::allocation::Linear;
use euhedral_inference_quantization::npy::encode_elements;

#[cfg(unix)]
fn snapshot(files: &[&str]) -> tempfile::TempDir {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let blobs = dir.path().join("blobs");
    fs::create_dir(&blobs).unwrap();
    let snapshot = dir.path().join("snapshot");
    fs::create_dir(&snapshot).unwrap();
    for file in files {
        fs::write(blobs.join(file), b"x").unwrap();
        symlink(blobs.join(file), snapshot.join(file)).unwrap();
    }
    dir
}

#[cfg(unix)]
#[test]
fn a_snapshot_whose_files_are_all_symbolic_links_lists_them_all() {
    let dir = snapshot(&["config.json", "tokenizer.json"]);
    let listed = source_files(&dir.path().join("snapshot")).unwrap();
    assert_eq!(listed, ["config.json", "tokenizer.json"]);
}

#[cfg(unix)]
#[test]
fn a_link_to_nothing_is_not_a_source_file() {
    use std::os::unix::fs::symlink;
    let dir = snapshot(&["config.json"]);
    symlink(dir.path().join("gone"), dir.path().join("snapshot").join("vocab.json")).unwrap();
    assert_eq!(source_files(&dir.path().join("snapshot")).unwrap(), ["config.json"]);
}

#[test]
fn a_source_without_a_config_is_refused_naming_it() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer.json"), b"x").unwrap();
    let refused = source_files(dir.path()).unwrap_err();
    assert!(refused.contains("config.json"), "{refused}");
}

fn words(words: &[&str]) -> Vec<String> {
    words.iter().map(|word| word.to_string()).collect()
}

const BASE: [&str; 8] = [
    "--model",
    "m",
    "--quantization",
    "nvfp4",
    "--tokens",
    "t.npy",
    "--out",
    "o",
];

fn with(extra: &[&str]) -> Vec<String> {
    words(&BASE.iter().chain(extra).copied().collect::<Vec<_>>())
}

#[test]
fn the_defaults_are_javas() {
    let flags = flags(&with(&[])).unwrap();
    assert_eq!((flags.batch, flags.layers, flags.sequences), (8, 64, 0));
    assert_eq!(flags.damp, 0.01);
    assert!(!flags.act_order && !flags.compressed);
    assert_eq!((flags.nvfp4_above, flags.nvfp4_scale_max), (2, 448.0));
}

#[test]
fn the_flags_set_what_they_name() {
    let flags = flags(&with(&[
        "--layers",
        "2",
        "--batch",
        "4",
        "--sequences",
        "16",
        "--act-order",
        "--compressed",
        "--damp",
        "0.05",
        "--skip-mtp",
        "--draft-ids-from",
        "a",
    ]))
    .unwrap();
    assert_eq!((flags.layers, flags.batch, flags.sequences), (2, 4, 16));
    assert!(flags.act_order && flags.compressed);
    assert_eq!(flags.damp, 0.05);
    assert!(flags.skip_mtp);
    assert_eq!(flags.draft_ids_from, Some(PathBuf::from("a")));
    let plain = super::flags(&with(&[])).unwrap();
    assert!(!plain.skip_mtp && plain.draft_ids_from.is_none());
}

#[test]
fn the_default_layers_run_the_whole_64_layer_model_and_a_count_below_it_a_part() {
    let default = flags(&with(&[])).unwrap();
    let whole = plan_for(default.layers, 64);
    assert_eq!((whole.layers, whole.stop()), (64, 64));
    assert!(
        !whole.stops_early(),
        "the default finishes: it is a run of the whole model"
    );
    let part = plan_for(10, 64);
    assert_eq!((part.layers, part.stop()), (64, 10));
    assert!(part.stops_early(), "a run of 10 layers never finishes");
    assert!(
        !plan_for(100, 64).stops_early(),
        "a count past the model's is the whole model"
    );
    assert!(!plan_for(64, 64).stops_early());
}

#[test]
fn the_memory_and_lane_flags_are_accepted_and_sized_by_the_platform_when_absent() {
    let defaults = flags(&with(&[])).unwrap();
    assert!(defaults.rounding_lanes.is_none() && defaults.memory_reserve_mib.is_none());
    assert!(defaults.library.is_none() && defaults.math_directory.is_none());
    let named = flags(&with(&[
        "--rounding-lanes",
        "2",
        "--memory-reserve-mib",
        "512",
        "--staging-mib",
        "256",
        "--lane-pinned-mib",
        "128",
        "--upload-chunk-mib",
        "16",
    ]))
    .unwrap();
    assert_eq!((named.rounding_lanes, named.memory_reserve_mib), (Some(2), Some(512)));
    assert_eq!(
        (named.staging_mib, named.lane_pinned_mib, named.upload_chunk_mib),
        (Some(256), Some(128), Some(16))
    );
    assert!(flags(&with(&["--rounding-lanes", "0"])).is_err());
    assert!(flags(&with(&["--memory-reserve-mib", "x"])).is_err());
}

#[test]
fn a_flag_that_is_refused_says_what_it_was_given_and_sizes_have_bounds() {
    let why = flags(&with(&["--batch", "many"])).unwrap_err();
    assert!(why.contains("many"), "{why}");
    let why = flags(&with(&["--rounding-lanes", "65"])).unwrap_err();
    assert!(why.contains("65") && why.contains("64"), "{why}");
    assert!(flags(&with(&["--rounding-lanes", "64"])).is_ok());
    let huge = (MOST_MIB + 1).to_string();
    assert!(
        flags(&with(&["--staging-mib", huge.as_str()]))
            .unwrap_err()
            .contains(&huge)
    );
    assert_eq!(mib_bytes("--x", MOST_MIB).unwrap(), MOST_MIB << 20);
    assert!(mib_bytes("--x", MOST_MIB + 1).unwrap_err().contains("--x"));
}

#[test]
fn a_run_without_draft_ids_is_refused_for_any_layer_count_naming_the_flag() {
    for layers in ["1", "10", "64"] {
        let given = flags(&with(&["--layers", layers])).unwrap();
        let why = draft_ids_flag(&given).unwrap_err();
        assert!(why.contains("--draft-ids-from"), "{why}");
    }
    let given = flags(&with(&["--draft-ids-from", "a"])).unwrap();
    assert_eq!(draft_ids_flag(&given).unwrap(), Path::new("a"));
}

fn key_of(extra: &[&str], draft_ids: &[i32]) -> String {
    let given = flags(&with(extra)).unwrap();
    let recipe = Recipe::new(given.quantization, given.compressed, given.output_head.as_deref()).unwrap();
    let search = Nvfp4Search::new(given.nvfp4_above, given.nvfp4_scale_max).unwrap();
    run_key(&given, &recipe, &search, (&[1, 2, 3, 4], 2), (draft_ids, "files"), None)
}

#[test]
fn a_model_rewritten_at_the_same_path_is_another_run_naming_its_files() {
    let given = flags(&with(&[])).unwrap();
    let recipe = Recipe::new(given.quantization, given.compressed, given.output_head.as_deref()).unwrap();
    let search = Nvfp4Search::new(given.nvfp4_above, given.nvfp4_scale_max).unwrap();
    let key = |files: &str| run_key(&given, &recipe, &search, (&[1, 2, 3, 4], 2), (&[1, 2], files), None);
    assert_eq!(key("a"), key("a"));
    let fields = differences(&Manifest::new(&key("a"), 4), &Manifest::new(&key("b"), 4), &KEY_FIELDS);
    assert_eq!(fields, vec!["the model's files"]);
}

#[test]
fn the_key_has_one_part_per_field_and_changes_with_the_skip_and_with_the_draft_ids() {
    let key = key_of(&[], &[1, 2]);
    assert_eq!(key.split('|').count(), KEY_FIELDS.len());
    assert_eq!(key, key_of(&[], &[1, 2]));
    assert_ne!(
        key,
        key_of(&["--skip-mtp"], &[1, 2]),
        "a start with the MTP block skipped"
    );
    assert_ne!(key, key_of(&[], &[1, 3]), "a start with other ids");
    let fields = |other: &str| differences(&Manifest::new(&key, 4), &Manifest::new(other, 4), &KEY_FIELDS);
    assert_eq!(fields(&key_of(&["--skip-mtp"], &[1, 2])), vec!["--skip-mtp"]);
    assert_eq!(fields(&key_of(&[], &[1, 3])), vec!["the draft ids"]);
}

#[test]
fn fresh_is_a_switch_and_off_unless_named() {
    assert!(!flags(&with(&[])).unwrap().fresh);
    assert!(flags(&with(&["--fresh"])).unwrap().fresh);
}

#[test]
fn a_library_is_what_the_flag_names_else_the_platforms_default_else_a_refusal() {
    let named = Some(PathBuf::from("a"));
    let default = Some(PathBuf::from("b"));
    assert_eq!(
        resolved(named.clone(), default.clone(), "--x").unwrap(),
        PathBuf::from("a")
    );
    assert_eq!(resolved(None, default, "--x").unwrap(), PathBuf::from("b"));
    assert!(resolved(named.clone(), None, "--x").is_ok());
    assert!(
        resolved(None, None, "--cuda-library")
            .unwrap_err()
            .contains("--cuda-library")
    );
}

fn trellis_with(extra: &[&str]) -> Vec<String> {
    let mut all = vec!["--format", "trellis"];
    all.extend(extra);
    let mut given = words(&BASE);
    given[3] = "trellis".to_owned();
    given.extend(words(&all));
    given
}

#[test]
fn the_trellis_format_takes_its_bits_and_sizes_with_java_defaults_and_bounds() {
    let given = flags(&trellis_with(&["--bits", "3.5"])).unwrap().trellis.unwrap();
    assert_eq!(
        given,
        TrellisFlags {
            bits: 3.5,
            viterbi_scratch_mib: 256,
            write_buffer_mib: 16
        }
    );
    let sized = flags(&trellis_with(&[
        "--bits",
        "2",
        "--viterbi-scratch-mib",
        "64",
        "--write-buffer-mib",
        "1023",
    ]))
    .unwrap()
    .trellis
    .unwrap();
    assert_eq!((sized.viterbi_scratch_mib, sized.write_buffer_mib), (64, 1023));
    for (option, value) in [
        ("--write-buffer-mib", "0"),
        ("--write-buffer-mib", "1024"),
        ("--viterbi-scratch-mib", "0"),
        ("--bits", "0"),
        ("--bits", "-1"),
        ("--bits", "nan"),
        ("--bits", "x"),
    ] {
        let refused = flags(&trellis_with(&["--bits", "3", option, value])).unwrap_err();
        assert!(refused.contains(option), "{option} {value}: {refused}");
    }
}

#[test]
fn the_trellis_format_and_its_options_need_each_other_and_each_refusal_names_what_it_refused() {
    let missing = flags(&trellis_with(&[])).unwrap_err();
    assert!(missing.contains("--bits"), "{missing}");
    let format = flags(&with(&["--format", "trellis", "--bits", "3"])).unwrap_err();
    assert!(
        format.contains("--format trellis") && format.contains("--quantization trellis"),
        "{format}"
    );
    let mut quantization = trellis_with(&["--bits", "3"]);
    quantization.drain(quantization.len() - 4..quantization.len() - 2);
    let quantization = flags(&quantization).unwrap_err();
    assert!(quantization.contains("--quantization trellis"), "{quantization}");
    for option in TRELLIS_OPTIONS {
        let refused = flags(&with(&[option, "3"])).unwrap_err();
        assert!(
            refused.contains(option) && refused.contains("--format trellis"),
            "{refused}"
        );
    }
    let skipped = flags(&trellis_with(&["--bits", "3", "--skip-mtp"])).unwrap_err();
    assert!(skipped.contains("--skip-mtp"), "{skipped}");
}

fn trellis_keys_of(extra: &[&str], target: f64) -> (String, String) {
    let mut all = vec!["--bits"];
    let bits = target.to_string();
    all.push(&bits);
    all.extend(extra);
    let given = flags(&trellis_with(&all)).unwrap();
    let recipe = Recipe::new(given.quantization, given.compressed, given.output_head.as_deref()).unwrap();
    let search = Nvfp4Search::new(given.nvfp4_above, given.nvfp4_scale_max).unwrap();
    let linears: Vec<Linear> = (0..4)
        .flat_map(|layer| {
            ["up", "down"].into_iter().map(move |role| Linear {
                name: format!("layers.{layer}.{role}"),
                layer,
                numel: 1 << 20,
                priority: 0,
                group: role.to_owned(),
            })
        })
        .collect();
    let allocation = Allocation::refuse(&linears, 4, target, 1 << 30).unwrap();
    let plain = run_key(&given, &recipe, &search, (&[1, 2, 3, 4], 2), (&[1, 2], "files"), None);
    let trellis = run_key(
        &given,
        &recipe,
        &search,
        (&[1, 2, 3, 4], 2),
        (&[1, 2], "files"),
        Some(&allocation),
    );
    (plain, trellis)
}

fn trellis_key_of(extra: &[&str], target: f64) -> String {
    trellis_keys_of(extra, target).1
}

#[test]
fn a_trellis_key_carries_the_bits_and_the_allocation_and_a_gptq_key_is_unchanged() {
    let key = trellis_key_of(&[], 3.0);
    assert_eq!(key.split('|').count(), TRELLIS_KEY_FIELDS.len());
    assert_eq!(
        key,
        trellis_key_of(&["--viterbi-scratch-mib", "64", "--write-buffer-mib", "2"], 3.0)
    );
    let fields = |other: &str| differences(&Manifest::new(&key, 4), &Manifest::new(other, 4), &TRELLIS_KEY_FIELDS);
    let other = fields(&trellis_key_of(&[], 4.0));
    assert!(
        other.iter().any(|field| *field == "--bits") && other.iter().any(|field| *field == "the allocation"),
        "{other:?}"
    );
    let (plain, _) = trellis_keys_of(&[], 3.0);
    assert_eq!(plain.split('|').count(), KEY_FIELDS.len());
    assert!(
        key.starts_with(&format!("{plain}|")),
        "the trellis parts follow the GPTQ ones"
    );
}

#[test]
fn a_wrong_flag_is_refused_before_anything_runs() {
    assert!(flags(&words(&["--model", "m"])).unwrap_err().contains("needs"));
    assert!(flags(&with(&["--bogus", "1"])).unwrap_err().contains("unknown"));
    assert!(flags(&with(&["--layers", "0"])).is_err());
    assert!(flags(&with(&["--layers", "x"])).is_err());
    assert!(flags(&with(&["--batch", "0"])).is_err());
    assert!(flags(&with(&["--batch", "65"])).is_err());
    assert!(flags(&with(&["--damp", "0"])).is_err());
    assert!(flags(&with(&["--nvfp4-scale-max", "449"])).is_err());
    assert!(flags(&with(&["--layers"])).is_err());
}

fn tokens_file(directory: &Path, shape: &[u64], values: &[i32]) -> PathBuf {
    let path = directory.join("tokens.npy");
    fs::write(&path, encode_elements(shape, values).unwrap()).unwrap();
    path
}

#[test]
fn the_tokens_are_the_first_sequences_of_the_file_or_all_of_them() {
    let directory = tempfile::tempdir().unwrap();
    let path = tokens_file(directory.path(), &[3, 2], &[1, 2, 3, 4, 5, 6]);
    assert_eq!(read_tokens(&path, 0).unwrap(), (vec![1, 2, 3, 4, 5, 6], 2));
    assert_eq!(read_tokens(&path, 2).unwrap(), (vec![1, 2, 3, 4], 2));
    assert_eq!(
        read_tokens(&path, 9).unwrap(),
        (vec![1, 2, 3, 4, 5, 6], 2),
        "a limit past the end takes all"
    );
}

#[test]
fn a_tokens_file_that_is_not_sequences_of_tokens_is_refused() {
    let directory = tempfile::tempdir().unwrap();
    let flat = tokens_file(directory.path(), &[4], &[1, 2, 3, 4]);
    assert!(read_tokens(&flat, 0).unwrap_err().contains("[sequences, length]"));
    let empty = tokens_file(directory.path(), &[0, 3], &[]);
    assert!(read_tokens(&empty, 0).unwrap_err().contains("no tokens"));
    let none_long = tokens_file(directory.path(), &[2, 0], &[]);
    assert!(read_tokens(&none_long, 0).unwrap_err().contains("no tokens"));
    assert!(read_tokens(&directory.path().join("missing.npy"), 0).is_err());
    fs::write(directory.path().join("bad.npy"), b"not a npy").unwrap();
    assert!(read_tokens(&directory.path().join("bad.npy"), 0).is_err());
}
