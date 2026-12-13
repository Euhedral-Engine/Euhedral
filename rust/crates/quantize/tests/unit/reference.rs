use super::*;
use euhedral_inference_settings::{Auto, ByteSize, SpeculationMode};

#[test]
fn the_engine_settings_turn_speculation_off() {
    let parsed = flags(&words("--artifact a --text t --out o")).unwrap();
    assert_eq!(settings(&parsed).unwrap().speculation.mode, SpeculationMode::None);
}

fn words(text: &str) -> Vec<String> {
    text.split_whitespace().map(str::to_owned).collect()
}

#[test]
fn the_tokenizer_and_context_default_to_the_artifact_and_the_usual_context() {
    let parsed = flags(&words("--artifact a.edrl --text t.txt --out o.kld")).unwrap();
    assert_eq!(parsed.tokenizer, PathBuf::from("a.edrl"));
    assert_eq!((parsed.context, parsed.chunks, parsed.parse_special), (2560, 0, false));
    let parsed = flags(&words(
        "--artifact a --tokenizer b --text t --out o --context 64 --chunks 2 --parse-special",
    ))
    .unwrap();
    assert_eq!(parsed.tokenizer, PathBuf::from("b"));
    assert_eq!((parsed.context, parsed.chunks, parsed.parse_special), (64, 2, true));
}

#[test]
fn the_java_command_line_runs_unchanged_and_each_option_reaches_its_setting() {
    let parsed = flags(&words(
        "--artifact a.edrl --tokenizer /ckpt --text t --out o --chunks 2 --parse-special --rows 4 --batch 3 \
         --host-mib 2048 --workers 6 --library libx.so",
    ))
    .unwrap();
    assert_eq!(parsed.tokenizer, PathBuf::from("/ckpt"));
    assert_eq!(parsed.library, Some(PathBuf::from("libx.so")));
    let settings = settings(&parsed).unwrap();
    assert_eq!(settings.batching.forced_rows, 4);
    assert_eq!(settings.batching.max_sequences, 3);
    assert_eq!(settings.memory.host_weights_limit, Auto::Value(ByteSize::mib(2048)));
    assert_eq!(settings.host.task_parallelism, 6);
    let alias = flags(&words("--artifact a --text t --out o --cuda-library libx.so")).unwrap();
    assert_eq!(alias.library, Some(PathBuf::from("libx.so")));
}

#[test]
fn rows_and_batch_default_to_eight_and_four_and_are_bounded_like_the_original() {
    let parsed = flags(&words("--artifact a --text t --out o")).unwrap();
    assert_eq!((parsed.rows, parsed.batch), (8, 4));
    let settings = settings(&parsed).unwrap();
    assert_eq!((settings.batching.forced_rows, settings.batching.max_sequences), (8, 4));
    for bad in ["--rows 9", "--rows 0", "--batch 0", "--rows 8 --batch 5"] {
        let message = flags(&words(&format!("--artifact a --text t --out o {bad}")))
            .err()
            .unwrap();
        assert!(
            message.contains("--rows") && message.contains("--batch"),
            "{bad}: {message}"
        );
    }
}

#[test]
fn a_refused_option_names_the_ones_that_are_accepted() {
    let message = flags(&words("--artifact a --text t --out o --frob 1")).err().unwrap();
    assert!(message.contains("--frob") && message.contains("--host-mib") && message.contains("--library"));
}

#[test]
fn missing_and_malformed_flags_are_usage_errors_and_nothing_is_started() {
    for bad in [
        "--artifact a --text t",
        "--artifact a --text t --out o --context many",
        "--artifact a --text t --out o --chunks",
        "--artifact a --text t --out o --frob 1",
    ] {
        let outcome = run(&words(bad));
        assert_eq!(outcome.code, EXIT_USAGE, "{bad}");
    }
}
