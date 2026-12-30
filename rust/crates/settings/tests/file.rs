//! Reading the YAML file: values, `auto`, and every kind of mistake in it.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: writes fixture files in tests"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use euhedral_inference_settings::{
    Auto, ByteSize, CpuList, GdnPromptRecurrence, HostLayerCompute, KvFormat, ModelSettings, ProjectionKind,
    Qwen4ExpertRouting, Settings, SettingsErrors, SpeculationMode, load_file, load_for_tool,
};

const MODEL: &str = "model:\n  artifact: /m/a.edrl\n  name: q\n";

fn model() -> ModelSettings {
    ModelSettings {
        artifact: PathBuf::from("/m/a.edrl"),
        name: "q".to_owned(),
    }
}

fn no_env(_: &str) -> Option<String> {
    None
}

fn load(yaml: &str) -> Result<Settings, SettingsErrors> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("c.yaml");
    fs::write(&path, yaml).unwrap();
    load_file(&path, &no_env)
}

fn problems(yaml: &str) -> Vec<String> {
    load(yaml)
        .expect_err("the file is invalid")
        .0
        .iter()
        .map(|problem| problem.message().to_owned())
        .collect()
}

#[test]
fn minimal_file_gives_defaults() {
    assert_eq!(load(MODEL), Ok(Settings::with_model(model())));
}

#[test]
fn qwen4_int8_output_head_requires_an_explicit_companion_path() {
    assert_eq!(load(MODEL).unwrap().qwen4_int8_output_head, None);
    let yaml = |value: &str| format!("{MODEL}  qwen4-int8-output-head: {value}\n");
    assert_eq!(load(&yaml("off")).unwrap().qwen4_int8_output_head, None);
    assert_eq!(
        load(&yaml("/models/head.int8")).unwrap().qwen4_int8_output_head,
        Some(PathBuf::from("/models/head.int8"))
    );
    assert!(
        problems(&yaml("''"))
            .iter()
            .any(|message| message.contains("must be a path or off"))
    );
}

#[test]
fn qwen4_expert_routing_is_host_by_default_and_accepts_the_explicit_device_opt_in() {
    let yaml = |value| format!("{MODEL}memory:\n  weight-streaming:\n    qwen4-expert-routing: {value}\n");
    assert_eq!(
        load(MODEL).unwrap().memory.weight_streaming.qwen4_expert_routing,
        Qwen4ExpertRouting::Host
    );
    assert_eq!(
        load(&yaml("device-if-resident"))
            .unwrap()
            .memory
            .weight_streaming
            .qwen4_expert_routing,
        Qwen4ExpertRouting::DeviceIfResident
    );
    assert!(
        problems(&yaml("device"))
            .iter()
            .any(|message| message.contains("must be host or device-if-resident"))
    );
}

#[test]
fn missing_required_keys_are_named() {
    let message = problems("").join("|");
    assert!(
        message.contains("model.artifact is required (set it in the file or as EUHEDRAL_MODEL_ARTIFACT)"),
        "{message}"
    );
    assert!(message.contains("model.name"), "{message}");
    assert!(!message.contains("model.tokenizer"), "{message}");
}

#[test]
fn unknown_key_is_error() {
    assert_eq!(
        problems(&format!("{MODEL}memory:\n  gpu-limt: 1GiB\n")),
        ["unknown setting memory.gpu-limt"]
    );
    assert_eq!(problems(&format!("{MODEL}surprise: 1\n")), ["unknown setting surprise"]);
}

#[test]
fn retired_key_says_why() {
    let yaml = MODEL.replace("  name: q\n", "  tokenizer: /m/tok\n  name: q\n");
    assert_eq!(
        problems(&yaml),
        ["model.tokenizer is retired: removed: the artifact carries its tokenizer"]
    );
}

#[test]
fn duplicate_key_is_error() {
    let message = problems(&format!("{MODEL}server:\n  port: 1\n  port: 2\n")).join("|");
    assert!(message.contains("duplicate entry with key \"port\""), "{message}");
}

#[test]
fn value_in_place_of_a_section_and_back() {
    assert_eq!(
        problems(&format!("{MODEL}server: 1\n")),
        ["server is a section, not a value"]
    );
    assert_eq!(
        problems(&format!("{MODEL}server:\n  port: [1]\n")),
        ["server.port must be a single value"]
    );
    assert_eq!(
        problems(&format!("{MODEL}batching:\n  max-sequences:\n")),
        ["batching.max-sequences has no value"]
    );
}

#[test]
fn file_must_be_a_mapping_and_must_exist() {
    assert!(problems("- a\n- b\n")[0].contains("must hold a mapping"));
    assert!(problems("a: [")[0].contains("is not valid YAML"));
    let missing = load_file(Path::new("/nope/euhedral.yaml"), &no_env).unwrap_err();
    assert_eq!(
        missing.0[0].message(),
        "configuration file not found: /nope/euhedral.yaml"
    );
}

#[test]
fn values_parse() {
    let settings = load(&format!(
        "{MODEL}context:\n  kv-cache-format: bf16\nmemory:\n  gpu-limit: 1GiB\n  host-limit: 0\n  runtime-reserve: 900MiB\n  runtime-headroom: 256MiB\nhost:\n  cpus: 2-5,8\n  max-batch-size: 2\n\
         server:\n  requests:\n    timeout: 90s\n    max-body-size: 2MiB\n"
    ))
    .unwrap();
    assert_eq!(settings.context.kv_cache_format, Auto::Value(KvFormat::Bf16));
    assert_eq!(settings.memory.gpu_limit, Auto::Value(ByteSize::gib(1)));
    assert_eq!(settings.memory.host_limit, Auto::Value(ByteSize(0)));
    assert_eq!(settings.memory.runtime_reserve, Auto::Value(ByteSize::mib(900)));
    assert_eq!(settings.memory.runtime_headroom, Auto::Value(ByteSize::mib(256)));
    assert_eq!(
        settings.host.cpus.value().unwrap().ids().collect::<Vec<_>>(),
        [2, 3, 4, 5, 8]
    );
    assert_eq!(settings.host.max_batch_size, Auto::Value(2));
    assert_eq!(settings.server.requests.timeout, Duration::from_secs(90));
    assert_eq!(settings.server.requests.max_body_size, ByteSize::mib(2));
}

#[test]
fn the_idle_release_key_is_retired_as_settled() {
    assert_eq!(
        problems(&format!("{MODEL}host:\n  idle-release: 1s\n")),
        ["host.idle-release is retired: removed: the setting is fixed"]
    );
}

#[test]
fn sizes_and_durations_parse() {
    let settings = load(&format!(
        "{MODEL}memory:\n  gpu-reserve: 700MiB\nserver:\n  shutdown-timeout: 1s\n  requests:\n    timeout: 30m\n"
    ))
    .unwrap();
    assert_eq!(settings.memory.gpu_reserve, ByteSize(734_003_200));
    assert_eq!(settings.server.shutdown_timeout, Duration::from_secs(1));
    assert_eq!(settings.server.requests.timeout, Duration::from_secs(1800));
}

#[test]
fn sampling_is_checked() {
    assert_eq!(
        problems(&format!("{MODEL}sampling:\n  top-p: 1.5\n")),
        ["sampling.top-p: must be above 0 and at most 1: 1.5"]
    );
    assert_eq!(
        problems(&format!("{MODEL}sampling:\n  top-k: -2\n")),
        ["sampling.top-k: must be 0 to 2147483647: -2"]
    );
    assert!(problems(&format!("{MODEL}sampling:\n  top-p: NaN\n"))[0].contains("sampling.top-p"));
    let settings = load(&format!(
        "{MODEL}sampling:\n  temperature: 0.7\n  top-k: 0\n  top-p: 1\n"
    ))
    .unwrap();
    assert_eq!(
        (
            settings.sampling.temperature,
            settings.sampling.top_k,
            settings.sampling.top_p
        ),
        (0.7, 0, 1.0)
    );
}

#[test]
fn auto_only_on_optional_keys() {
    assert_eq!(
        problems(&format!("{MODEL}server:\n  port: auto\n")),
        ["server.port: auto is not accepted, give a value"]
    );
    assert!(problems("model:\n  artifact: auto\n  name: q\n")[0].contains("model.artifact"));
    let settings = load(&format!(
        "{MODEL}batching:\n  max-sequences-per-pass: auto\nmemory:\n  gpu-limit: AUTO\n  host-layers:\n    compute: auto\n"
    ))
    .unwrap();
    assert!(settings.batching.max_sequences_per_pass.is_auto());
    assert!(settings.memory.gpu_limit.is_auto());
}

#[test]
fn host_layers_keys() {
    let settings = load(&format!(
        "{MODEL}memory:\n  host-layers:\n    compute: stream\n    gemv-rows: 64\n    prefill-slots: 3\n"
    ))
    .unwrap();
    assert_eq!(
        settings.memory.host_layers.compute,
        Auto::Value(HostLayerCompute::Stream)
    );
    assert_eq!(settings.memory.host_layers.gemv_rows, Auto::Value(64));
    assert_eq!(settings.memory.host_layers.prefill_slots, Auto::Value(3));
    let cpu = load(&format!("{MODEL}memory:\n  host-layers:\n    compute: CPU\n")).unwrap();
    assert_eq!(cpu.memory.host_layers.compute, Auto::Value(HostLayerCompute::Cpu));

    assert_eq!(
        problems(&format!("{MODEL}memory:\n  host-layers:\n    compute: gpu\n")),
        ["memory.host-layers.compute: must be auto, cpu or stream: gpu"]
    );
    assert_eq!(
        problems(&format!(
            "{MODEL}memory:\n  host-layers:\n    gemv-rows: 0\n    prefill-slots: -1\n"
        )),
        [
            "memory.host-layers.gemv-rows: must be 1 to 2147483647: 0",
            "memory.host-layers.prefill-slots: must be 1 to 2147483647: -1"
        ]
    );
}

#[test]
fn limits_and_formats() {
    assert!(problems(&format!("{MODEL}memory:\n  gpu-limit: 0\n"))[0].contains("memory.gpu-limit"));
    assert!(problems(&format!("{MODEL}server:\n  shutdown-timeout: 0s\n"))[0].contains("server.shutdown-timeout"));
    assert!(problems(&format!("{MODEL}server:\n  shutdown-timeout: 1d\n"))[0].contains("server.shutdown-timeout"));
    assert!(problems(&format!("{MODEL}prefix-cache:\n  checkpoint-tokens: 1000\n"))[0].contains("multiple of 512"));
    assert!(
        problems(&format!("{MODEL}prefix-cache:\n  copy-piece-bytes: 0\n"))[0]
            .contains("prefix-cache.copy-piece-bytes")
    );
    assert_eq!(
        load(&format!("{MODEL}prefix-cache:\n  copy-piece-bytes: 4MiB\n"))
            .unwrap()
            .prefix_cache
            .copy_piece_bytes,
        ByteSize::mib(4)
    );
    assert_eq!(load(MODEL).unwrap().prefix_cache.copy_piece_bytes, ByteSize::mib(16));
    assert!(problems(&format!("{MODEL}host:\n  copy-chunk-bytes: 0\n"))[0].contains("host.copy-chunk-bytes"));
    assert_eq!(
        load(&format!("{MODEL}host:\n  copy-chunk-bytes: 4MiB\n"))
            .unwrap()
            .host
            .copy_chunk_bytes,
        ByteSize::mib(4)
    );
    assert!(problems(&format!("{MODEL}kernels:\n  trellis:\n    tensor-core-max-tokens: 7\n"))[0].contains("8 to"));
    let mask = load(&format!("{MODEL}kernels:\n  nvfp4-single-term: mlp@22-63\n"))
        .unwrap()
        .kernels
        .nvfp4_single_term;
    assert!(mask.selects(ProjectionKind::MlpDown, 22) && !mask.selects(ProjectionKind::MlpDown, 21));
    assert!(load(MODEL).unwrap().kernels.nvfp4_single_term.is_empty());
    let refused = problems(&format!("{MODEL}kernels:\n  nvfp4-single-term: dwon\n"));
    assert!(
        refused[0].contains("kernels.nvfp4-single-term") && refused[0].contains("`dwon`"),
        "{refused:?}"
    );
    let default = load(MODEL).unwrap().kernels;
    assert_eq!(
        (default.gdn_prompt_recurrence, default.gdn_chunked_warps.get()),
        (Auto::Auto, 4)
    );
    assert_eq!(default.prompt_recurrence(), GdnPromptRecurrence::Chunked);
    let chunked = load(&format!(
        "{MODEL}kernels:\n  gdn-prompt-recurrence: chunked\n  gdn-chunked-warps: 8\n"
    ))
    .unwrap()
    .kernels;
    assert_eq!(
        (chunked.gdn_prompt_recurrence, chunked.gdn_chunked_warps.get()),
        (Auto::Value(GdnPromptRecurrence::Chunked), 8)
    );
    for (key, bad) in [
        ("gdn-prompt-recurrence", "tiles"),
        ("gdn-chunked-warps", "0"),
        ("gdn-chunked-warps", "3"),
        ("gdn-chunked-warps", "16"),
    ] {
        let refused = problems(&format!("{MODEL}kernels:\n  {key}: {bad}\n"));
        assert!(
            refused[0].contains(&format!("kernels.{key}")) && refused[0].contains(bad),
            "{key} {bad}: {refused:?}"
        );
    }
    assert!(problems(&format!("{MODEL}context:\n  kv-cache-format: fp16\n"))[0].contains("nvfp4, fp8, bf16 or auto"));
    assert_eq!(
        load(&format!("{MODEL}context:\n  kv-cache-format: FP8\n"))
            .unwrap()
            .context
            .kv_cache_format,
        Auto::Value(KvFormat::Fp8)
    );
    assert_eq!(
        load(&format!("{MODEL}server:\n  requests:\n    max-queued: 0\n"))
            .unwrap()
            .server
            .requests
            .max_queued,
        0
    );
    assert_eq!(
        load(&format!("{MODEL}server:\n  requests:\n    max-stream-buffer: 64KiB\n"))
            .unwrap()
            .server
            .requests
            .max_stream_buffer,
        Auto::Value(ByteSize(64 * 1024))
    );
    assert_eq!(
        load(&format!("{MODEL}server:\n  requests:\n    max-stream-buffer: auto\n"))
            .unwrap()
            .server
            .requests
            .max_stream_buffer,
        Auto::Auto
    );
    assert_eq!(
        load(&format!("{MODEL}prefix-cache:\n  size: 0\n"))
            .unwrap()
            .prefix_cache
            .size,
        ByteSize(0)
    );
}

#[test]
fn cpu_lists() {
    let list = CpuList::parse("2-5,8").unwrap();
    assert_eq!(list.ranges(), [2..=5, 8..=8]);
    for text in ["5-2", "", "1,,2", "a", "1-", "-1", "1 - 2", "2-5-6"] {
        assert!(CpuList::parse(text).is_err(), "{text:?}");
    }
    assert!(problems(&format!("{MODEL}host:\n  cpus: 5-2\n"))[0].contains("host.cpus"));
}

#[test]
fn all_errors_reported_together() {
    let found = problems(&format!(
        "{MODEL}server:\n  port: abc\nbatching:\n  max-sequences: -1\nmemory:\n  nope: 1\n"
    ));
    assert_eq!(found.len(), 3, "{found:?}");
    assert_eq!(found[0], "unknown setting memory.nope");
    assert!(found[1].starts_with("server.port: "), "{found:?}");
    assert!(found[2].starts_with("batching.max-sequences: "), "{found:?}");
}

#[test]
fn host_margin_and_staging_slots_parse_and_refuse_bad_values() {
    let none = load(MODEL).unwrap();
    assert_eq!(none.memory.host_margin, Auto::Auto);
    assert_eq!(none.memory.staging_slots, Auto::Auto);
    let auto = load(&format!("{MODEL}memory:\n  host-margin: auto\n  staging-slots: auto\n")).unwrap();
    assert_eq!(auto.memory.host_margin, Auto::Auto);
    assert_eq!(auto.memory.staging_slots, Auto::Auto);
    let stated = load(&format!("{MODEL}memory:\n  host-margin: 6GiB\n  staging-slots: 8\n")).unwrap();
    assert_eq!(stated.memory.host_margin, Auto::Value(ByteSize::gib(6)));
    assert_eq!(stated.memory.staging_slots, Auto::Value(8));
    let zero = load(&format!("{MODEL}memory:\n  host-margin: 0\n")).unwrap();
    assert_eq!(zero.memory.host_margin, Auto::Value(ByteSize(0)));
    assert!(problems(&format!("{MODEL}memory:\n  host-margin: -1\n"))[0].contains("memory.host-margin"));
    assert!(problems(&format!("{MODEL}memory:\n  staging-slots: 0\n"))[0].contains("memory.staging-slots"));
}

#[test]
fn disk_window_slots_parse_and_refuse_zero() {
    let none = load(MODEL).unwrap();
    assert_eq!(none.memory.disk_window_slots, Auto::Auto);
    let auto = load(&format!("{MODEL}memory:\n  disk-window-slots: auto\n")).unwrap();
    assert_eq!(auto.memory.disk_window_slots, Auto::Auto);
    let stated = load(&format!("{MODEL}memory:\n  disk-window-slots: 6\n")).unwrap();
    assert_eq!(stated.memory.disk_window_slots, Auto::Value(6));
    assert!(problems(&format!("{MODEL}memory:\n  disk-window-slots: 0\n"))[0].contains("memory.disk-window-slots"));
}

#[test]
fn disk_read_piece_parses_and_refuses_zero() {
    assert_eq!(load(MODEL).unwrap().memory.disk_read_piece, Auto::Auto);
    let stated = load(&format!("{MODEL}memory:\n  disk-read-piece: 8MiB\n")).unwrap();
    assert_eq!(stated.memory.disk_read_piece, Auto::Value(ByteSize::mib(8)));
    assert!(problems(&format!("{MODEL}memory:\n  disk-read-piece: 0\n"))[0].contains("memory.disk-read-piece"));
}

#[test]
fn the_dispatch_kernel_settings_default_to_auto_and_parse() {
    use euhedral_inference_settings::{Auto, FusedVerifyFrom};
    let defaults = load(MODEL).unwrap().kernels;
    assert_eq!(defaults.rms_norm_decode_slices, Auto::Auto);
    assert_eq!(defaults.fused_verify_from, Auto::Auto);
    let set = load(&format!(
        "{MODEL}kernels:\n  rms-norm-decode-slices: 16\n  fused-verify-from: never,never,1,2,3,4,5,6,7\n"
    ))
    .unwrap()
    .kernels;
    assert_eq!(set.rms_norm_decode_slices, Auto::Value(16));
    assert_eq!(
        set.fused_verify_from,
        Auto::Value(FusedVerifyFrom([u32::MAX, u32::MAX, 1, 2, 3, 4, 5, 6, 7]))
    );
    assert!(problems(&format!("{MODEL}kernels:\n  rms-norm-decode-slices: 0\n"))[0].contains("rms-norm-decode-slices"));
    // The slices are a grid extent, which the device limits to 65535.
    assert!(
        problems(&format!("{MODEL}kernels:\n  rms-norm-decode-slices: 65536\n"))[0].contains("rms-norm-decode-slices")
    );
    let widest = load(&format!("{MODEL}kernels:\n  rms-norm-decode-slices: 65535\n"))
        .unwrap()
        .kernels;
    assert_eq!(widest.rms_norm_decode_slices, Auto::Value(65535));
    for bad in [
        "1,2,3",
        "1,2,3,4,5,6,7,8,9,10",
        "never,never,0,1,2,3,4,5,6",
        "a,b,c,d,e,f,g,h,i",
    ] {
        assert!(
            problems(&format!("{MODEL}kernels:\n  fused-verify-from: \"{bad}\"\n"))[0].contains("fused-verify-from"),
            "{bad}"
        );
    }
}

#[test]
fn a_tool_that_serves_no_model_loads_without_the_model_keys() {
    assert!(
        load("host:\n  copy-chunk-bytes: 1MiB\n").is_err(),
        "a server needs its model"
    );
    let settings = load_for_tool(&[], &no_env).unwrap();
    assert_eq!(settings.host.copy_chunk_bytes, ByteSize::mib(16));
}

#[test]
fn speculation_mode_reads_its_four_values_and_refuses_anything_else() {
    assert_eq!(load(MODEL).unwrap().speculation.mode, SpeculationMode::Artifact);
    assert_eq!(
        load(&format!("{MODEL}speculation:\n  mode: none\n"))
            .unwrap()
            .speculation
            .mode,
        SpeculationMode::None
    );
    for (text, mode) in [("mtp", SpeculationMode::Mtp), ("dflash2", SpeculationMode::Dflash2)] {
        assert_eq!(
            load(&format!("{MODEL}speculation:\n  mode: {text}\n"))
                .unwrap()
                .speculation
                .mode,
            mode
        );
    }
    assert!(problems(&format!("{MODEL}speculation:\n  mode: eagle\n"))[0].contains("artifact, mtp, dflash2 or none"));
}

#[test]
fn flash_prefix_sharing_requires_explicit_mode_and_nonzero_capacity() {
    let defaults = load(MODEL).unwrap();
    assert!(!defaults.flash_prefix_single_tenant);
    let on = load(&format!(
        "{MODEL}prefix-cache:\n  flash: single-tenant\n  size: 256MiB\n"
    ))
    .unwrap();
    assert!(on.flash_prefix_single_tenant);
    let off = load(&format!("{MODEL}prefix-cache:\n  flash: off\n  size: 0\n")).unwrap();
    assert!(!off.flash_prefix_single_tenant);
    let refused = problems(&format!("{MODEL}prefix-cache:\n  flash: single-tenant\n  size: 0\n"));
    assert!(refused[0].contains("prefix-cache.size"));
    assert!(refused[0].contains("prefix-cache.flash is single-tenant"));
    assert!(problems(&format!("{MODEL}prefix-cache:\n  flash: true\n"))[0].contains("off or single-tenant"));
}
