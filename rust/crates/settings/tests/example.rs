//! `config/euhedral.example.yaml` is the master example: it sets every key for the Qwen4 deployment profile.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use euhedral_inference_settings::{
    Auto, ByteSize, ContextSettings, KvFormat, MemorySettings, ModelSettings, Qwen4ExpertRouting, Settings,
    SpeculationMode, SpeculationSettings, WeightStreamingSettings, known_keys, load_file,
};

fn example() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../config/euhedral.example.yaml")
}

fn no_env(_: &str) -> Option<String> {
    None
}

/// The dotted key paths the file sets, read from its indentation (two spaces per level).
#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: reads a fixture file in a test"
)]
fn keys_in_file() -> BTreeSet<String> {
    let text = fs::read_to_string(example()).expect("example file");
    let mut stack: Vec<String> = Vec::new();
    let mut keys = BTreeSet::new();
    for line in text.lines() {
        let content = line.trim_start();
        if content.is_empty() || content.starts_with('#') {
            continue;
        }
        let depth = (line.len() - content.len()) / 2;
        stack.truncate(depth);
        stack.push(content.split(':').next().unwrap().to_owned());
        keys.insert(stack.join("."));
    }
    keys
}

#[test]
fn example_file_parses_every_key() {
    let settings = load_file(&example(), &no_env).expect("the example loads");
    assert_eq!(
        settings.model.artifact,
        PathBuf::from("/models/qwen4-35b-a3b-nvfp4.edrl")
    );
    assert_eq!(settings.model.name, "qwen4-35b-a3b");
    assert_eq!(settings.memory.weight_streaming.copy_streams, 4);

    let in_file = keys_in_file();
    for key in known_keys() {
        assert!(in_file.contains(key), "the example lacks {key}");
    }
}

#[test]
fn example_loads_the_qwen4_deployment_profile() {
    let settings = load_file(&example(), &no_env).expect("the example loads");
    let expected = Settings {
        model: settings.model.clone(),
        context: ContextSettings {
            kv_cache_format: Auto::Value(KvFormat::Fp8),
            ..ContextSettings::default()
        },
        speculation: SpeculationSettings {
            mode: SpeculationMode::None,
        },
        memory: MemorySettings {
            host_limit: Auto::Value(ByteSize::gib(12)),
            weight_streaming: WeightStreamingSettings {
                qwen4_expert_routing: Qwen4ExpertRouting::DeviceIfResident,
                ..WeightStreamingSettings::default()
            },
            ..MemorySettings::default()
        },
        ..Settings::with_model(ModelSettings::default())
    };
    assert_eq!(settings, expected);
    assert!(settings.memory.host_layers.compute.is_auto());
    assert_eq!(settings.memory.host_layers.gemv_rows, Auto::Auto);
    assert_eq!(settings.memory.host_layers.prefill_slots, Auto::Auto);
}
