use std::cell::Cell;
use std::io::Write;

use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::ModelSettings;

use euhedral_inference_edrl::{FOOTER_BYTES, TOKENIZER_ENTRIES, TokenizerFooter, TokenizerSection, TokenizerTexts};
use serde_json::{Value, json};
use tempfile::{NamedTempFile, TempPath};
use test_support::{QWEN_SPECIAL_TOKENS, qwen_tokenizer_files};

use super::*;

#[test]
fn the_engines_prefix_counters_all_reach_the_report() {
    let stats = PrefixCacheStats {
        lookups: 1,
        hits: 2,
        restored_tokens: 3,
        captures: 4,
        skipped: 5,
        failed: 6,
        evictions: 7,
        restores: 8,
        capture_nanos: 9,
        restore_nanos: 10,
        nodes: 11,
        used_bytes: 12,
        capacity_bytes: 13,
    };
    let report = prefix_report(stats);
    let fields = [
        report.lookups,
        report.hits,
        report.restored_tokens,
        report.captures,
        report.skipped,
        report.failed,
        report.evictions,
        report.restores,
        report.capture_nanos,
        report.restore_nanos,
        report.nodes,
        report.used_bytes,
        report.capacity_bytes,
    ];
    assert_eq!(fields, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]);
}

const CHECKPOINT_TEMPLATE: &str = include_str!("../../../../tokenizer/tests/data/qwen-chat-template.jinja");

/// A byte-level tokenizer with the given added tokens (ids from 256 up), the first being the EOS.
fn tokenizer_json(added: &[&str]) -> Value {
    let mut next = 256;
    let characters: Vec<char> = (0..=255u32)
        .map(|byte| {
            if matches!(byte, 33..=126 | 161..=172 | 174..=255) {
                char::from_u32(byte).expect("a character")
            } else {
                next += 1;
                char::from_u32(next - 1).expect("a character")
            }
        })
        .collect();
    let vocabulary: serde_json::Map<String, Value> = characters
        .iter()
        .enumerate()
        .map(|(byte, character)| (character.to_string(), json!(byte)))
        .collect();
    let added: Vec<Value> = added
        .iter()
        .enumerate()
        .map(|(index, content)| {
            json!({"id": 256 + index, "content": content, "single_word": false, "lstrip": false,
                   "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    json!({
        "version": "1.0",
        "added_tokens": added,
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r"\p{L}+|\p{N}|\s+|[^\s\p{L}\p{N}]+"},
             "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        ]},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                  "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
                  "ignore_merges": false, "vocab": vocabulary, "merges": []},
    })
}

/// A section whose added tokens are `added` (`<|im_end|>` first, as the EOS) and whose template is `template`.
fn section(added: &[&str], template: &str) -> TokenizerSection {
    let contents = [
        tokenizer_json(added).to_string(),
        json!({"eos_token": "<|im_end|>", "bos_token": null, "add_bos_token": false}).to_string(),
        template.to_owned(),
        json!({"bos_token_id": 256, "eos_token_id": [256]}).to_string(),
    ];
    let mut body = 4i32.to_be_bytes().to_vec();
    for (name, data) in TOKENIZER_ENTRIES.iter().zip(&contents) {
        body.extend(i32::try_from(name.len()).expect("short").to_be_bytes());
        body.extend(name.as_bytes());
        body.extend(i32::try_from(data.len()).expect("short").to_be_bytes());
        body.extend(data.as_bytes());
    }
    let mut footer = i64::try_from(body.len()).expect("short").to_be_bytes().to_vec();
    footer.extend(crc32fast::hash(&body).to_be_bytes());
    footer.extend(1i32.to_be_bytes());
    footer.extend(b"EDRLTOKN");
    let footer: [u8; FOOTER_BYTES] = footer.try_into().expect("the footer's size");
    let footer = TokenizerFooter::parse(&footer).expect("a footer").expect("the magic");
    TokenizerSection::parse(body, &footer).expect("a section")
}

fn control_tokens() -> Vec<&'static str> {
    let mut tokens = vec!["<|im_end|>"];
    tokens.extend(CONTROL_TOKENS.iter().filter(|token| **token != "<|im_end|>"));
    tokens
}

/// Qwen3.8-27B's tokenizer files, packaged as the artifact's tokenizer section is, pass the startup checks; skips on a
/// Cargo run of a machine without the files.
#[test]
fn the_real_tokenizer_passes_the_startup_checks() {
    let Some(files) = qwen_tokenizer_files().expect("the tokenizer files") else {
        return;
    };
    let section = TokenizerSection::from_texts(&TokenizerTexts {
        tokenizer: &files.tokenizer,
        tokenizer_config: &files.tokenizer_config,
        chat_template: &files.chat_template,
        special_tokens: QWEN_SPECIAL_TOKENS,
    })
    .expect("a section");
    if let Err(error) = checked_tokenizer(&section) {
        panic!("the real tokenizer is refused: {error}");
    }
}

#[test]
fn a_section_with_the_checkpoint_template_and_all_control_tokens_starts() {
    assert!(checked_tokenizer(&section(&control_tokens(), CHECKPOINT_TEMPLATE)).is_ok());
}

#[test]
fn a_template_that_fails_the_fragment_check_is_refused() {
    for template in ["{{ messages }}", ""] {
        let error = checked_tokenizer(&section(&control_tokens(), template)).expect_err("refused");
        assert!(matches!(error, StartError::Template(_)), "{error}");
    }
}

#[test]
fn a_control_token_that_is_missing_is_refused() {
    let tokens: Vec<&str> = control_tokens()
        .into_iter()
        .filter(|token| *token != "<think>")
        .collect();
    let error = checked_tokenizer(&section(&tokens, CHECKPOINT_TEMPLATE)).expect_err("refused");
    assert!(error.to_string().contains("<think>"), "{error}");
}

#[test]
fn an_error_that_is_not_nothing_loading_is_the_engines() {
    // The three load errors and another call failing are classified by the engine's `loads_nothing`, whose tests
    // build the CUDA errors; this crate may not.
    let error = StartError::from(EngineError::Runtime("no lattice".to_owned()));
    assert_eq!(error, StartError::Engine("no lattice".to_owned()));
}

#[test]
fn a_start_dropped_without_waiting_is_abandoned() {
    let ready = Handoff::new();
    drop(DensePending {
        owner: Some(RuntimeOwner::idle_for_tests()),
        ready: Arc::clone(&ready),
    });
    // An arrival after the drop finds the start abandoned and is released by its sender, once.
    let released = Cell::new(0);
    ready.deliver(Err(EngineError::Runtime("late".to_owned())), |_| {
        released.set(released.get() + 1)
    });
    assert_eq!(released.get(), 1);
}

#[test]
fn a_driver_problem_carries_the_install_hint() {
    let text = StartError::Driver("no library".to_owned()).to_string();
    assert!(text.starts_with("the NVIDIA driver is required, with an NVIDIA Blackwell GPU: no library; install"));
    assert!(text.ends_with("(nvidia-smi lists the GPU when it works)"));
}

/// A temporary file holding `bytes`, removed when dropped.
fn artifact_with(bytes: &[u8]) -> TempPath {
    let mut file = NamedTempFile::new().expect("a temporary file");
    file.write_all(bytes).expect("the file is written");
    file.into_temp_path()
}

/// The first bytes of an artifact: the magic, the container version, the architecture.
fn head(version: u32, architecture: u32) -> Vec<u8> {
    let mut bytes = 0x5157_454Eu32.to_be_bytes().to_vec();
    bytes.extend(version.to_be_bytes());
    bytes.extend(architecture.to_be_bytes());
    bytes
}

#[test]
fn the_start_dispatches_on_the_family_the_artifact_names() {
    let dense = artifact_with(&head(2, 0));
    let flash = artifact_with(&head(3, 1));
    let qwen4 = artifact_with(&head(3, 2));
    assert_eq!(held_family_at(dense.as_ref()).expect("dense"), ModelFamily::DenseV2);
    assert_eq!(held_family_at(flash.as_ref()).expect("flash"), ModelFamily::FlashNextV3);
    assert_eq!(held_family_at(qwen4.as_ref()).expect("Qwen4"), ModelFamily::Qwen4MoeV3);
}

#[test]
fn qwen4_moe_with_a_missing_tokenizer_is_refused_before_device_start() {
    let qwen4 = artifact_with(&head(3, 2));
    let settings = Settings::with_model(ModelSettings {
        artifact: qwen4.to_path_buf(),
        name: "qwen4".to_owned(),
    });
    let result = begin_start(&settings, Path::new("unused-native-library"), None);
    let Err(StartError::Tokenizer(message)) = result else {
        panic!("expected tokenizer setup to fail before loading the CUDA library");
    };
    assert!(!message.is_empty());
}

#[test]
fn an_artifact_of_a_family_this_engine_does_not_serve_is_refused_naming_it() {
    let unknown = artifact_with(&head(3, 9));
    let refused = held_family_at(unknown.as_ref())
        .expect_err("an unknown architecture")
        .to_string();
    assert!(refused.contains("architecture 9"), "{refused}");
    assert!(refused.contains("qwen4_exp (1) and qwen4_moe (2)"), "{refused}");
    assert!(refused.contains(ARTIFACT_KEY), "{refused}");
    let older = artifact_with(&head(1, 0));
    let refused = held_family_at(older.as_ref())
        .expect_err("an unknown version")
        .to_string();
    assert!(refused.contains("version 1"), "{refused}");
    assert!(refused.contains("3: qwen4_exp and qwen4_moe"), "{refused}");
}

#[test]
fn an_artifact_too_short_to_name_its_family_is_refused() {
    let short = artifact_with(&[0x51, 0x57]);
    let refused = held_family_at(short.as_ref()).expect_err("a short file").to_string();
    assert!(refused.contains("cannot be read"), "{refused}");
}

#[test]
fn a_flash_engine_whose_runtime_is_gone_refuses_requests_and_reports_nothing() {
    let engine = FlashServing {
        runtime: Weak::new(),
        prefix_scope: None,
        artifact: None,
        context_length: 8,
        vocabulary_size: 4,
    };
    assert_eq!(engine.sequences(), 1);
    assert_eq!(engine.speculation(), Speculation::Off);
    assert_eq!(engine.report(), EngineReport::default());
}

fn held_family_at(path: &Path) -> Result<ModelFamily, StartError> {
    let (_guard, mut file) = open_start_artifact(path)?;
    family_at(&mut file, path)
}

#[test]
fn startup_holds_the_artifact_across_family_and_tokenizer_reads() {
    use euhedral_inference_edrl::WriteClaim;

    let artifact = artifact_with(&head(3, 2));
    let (guard, mut file) = open_start_artifact(artifact.as_ref()).unwrap();
    assert_eq!(
        family_at(&mut file, artifact.as_ref()).unwrap(),
        ModelFamily::Qwen4MoeV3
    );
    assert!(WriteClaim::take(artifact.as_ref()).is_err());
    assert!(
        read_artifact_section_from(&mut file).is_err(),
        "the fixture intentionally has no footer"
    );
    assert!(WriteClaim::take(artifact.as_ref()).is_err());
    drop(file);
    drop(guard);
    assert!(WriteClaim::take(artifact.as_ref()).is_ok());
}

#[test]
fn the_server_refuses_a_compact_companion_for_a_dense_artifact_before_device_start() {
    let dense = artifact_with(&head(2, 0));
    let mut settings = Settings::with_model(ModelSettings {
        artifact: dense.to_path_buf(),
        name: "dense".to_owned(),
    });
    settings.qwen4_compact_expert_bank = Some("unused-companion.bank".into());
    let result = begin_start(&settings, Path::new("unused-native-library"), None);
    let Err(StartError::Setup(message)) = result else {
        panic!("expected artifact family refusal before device startup");
    };
    assert!(message.contains("compact expert companion requires the supported Qwen4 artifact"));
}

#[test]
fn flash_prefix_sharing_checks_the_model_family_and_capacity_before_startup() {
    use euhedral_inference_settings::ByteSize;

    let dense = artifact_with(&head(2, 0));
    let qwen4 = artifact_with(&head(3, 2));
    let mut settings = Settings::with_model(ModelSettings {
        artifact: dense.to_path_buf(),
        name: "prefix-capacity".to_owned(),
    });
    settings.flash_prefix_single_tenant = true;
    let start = |settings: &Settings| begin_start(settings, Path::new("unused-native-library"), None);
    for compact in [None, Some("unused-companion.bank".into())] {
        settings.qwen4_compact_expert_bank = compact;
        let Err(StartError::Setup(message)) = start(&settings) else {
            panic!("expected Flash prefix family refusal before device startup");
        };
        assert!(message.contains("prefix-cache.flash=single-tenant requires a Qwen4 MoE artifact"));
    }
    settings.model.artifact = qwen4.to_path_buf();
    for compact in [None, Some("unused-companion.bank".into())] {
        settings.qwen4_compact_expert_bank = compact;
        settings.prefix_cache.size = ByteSize(0);
        let Err(StartError::Setup(message)) = start(&settings) else {
            panic!("expected the explicit zero checkpoint cap to be refused");
        };
        assert!(message.contains("prefix-cache.size"));
        settings.prefix_cache.size = ByteSize::mib(256);
        assert!(matches!(start(&settings), Err(StartError::Tokenizer(_))));
    }
}

#[cfg(unix)]
#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "the test replaces the path after opening its guarded fixture"
)]
fn both_engine_starts_use_the_file_that_supplied_the_tokenizer() {
    use std::fs::rename;

    use euhedral_inference_edrl::GuardError;

    for (version, architecture) in [(2, 0), (3, 2)] {
        let artifact = artifact_with(&head(version, architecture));
        let replacement = artifact_with(&head(version, architecture));
        let (_guard, file) = open_start_artifact(artifact.as_ref()).unwrap();
        rename(&replacement, &artifact).unwrap();
        let settings = Settings::with_model(ModelSettings {
            artifact: artifact.to_path_buf(),
            name: "held-start".into(),
        });
        let library = Path::new("unused-native-library");
        if architecture == 0 {
            let (_, ready) = EngineRuntime::start_over_artifact(&settings, library, None, &file, None);
            assert!(matches!(
                ready.take(),
                Some(Err(EngineError::Guard(GuardError::Replaced { .. })))
            ));
        } else {
            let (_, ready) = start_flash(&settings, library, None, &file);
            assert!(matches!(
                ready.take(),
                Some(Err(EngineError::Guard(GuardError::Replaced { .. })))
            ));
        }
    }
}
