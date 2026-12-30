//! Reading the file, applying the environment, and validating every key.
//!
//! The file is flattened to dotted keys, a variable named `EUHEDRAL_` plus the upper-cased key path replaces or supplies
//! each key, and every key's text is parsed by its entry in [`leaves`]. Every problem found is reported together.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fmt;
use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_yaml_ng::{Mapping, Value};

use crate::model::{
    Auto, ChunkedWarps, CpuList, FusedVerifyFrom, GdnPromptRecurrence, HostLayerCompute, KvFormat,
    MIN_TENSOR_CORE_ROWS, ModelSettings, Qwen4ExpertRouting, Settings, SpeculationMode,
};
use crate::retired;
use crate::single_term::SingleTermMask;
use crate::sizes::{ByteSize, parse_duration};
use crate::variable::variable_name;

/// The largest count a key accepts: the largest signed 32-bit value.
const COUNT_MAX: i64 = i32::MAX as i64;
/// The most slices of a one-row RMS norm: they become a launch grid's y extent, which the device limits to 65535.
const MAX_RMS_NORM_SLICES: i64 = 65535;

/// One problem with the settings, naming the key and, when a variable supplied the value, the variable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsError {
    key: Option<String>,
    variable: Option<String>,
    message: String,
}

impl SettingsError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            key: None,
            variable: None,
            message: message.into(),
        }
    }

    fn for_key(key: &str, source: &HashMap<String, String>, detail: impl fmt::Display) -> Self {
        let variable = source.get(key).cloned();
        let named = variable
            .as_ref()
            .map_or_else(|| key.to_owned(), |variable| format!("{key} ({variable})"));
        Self {
            key: Some(key.to_owned()),
            variable,
            message: format!("{named}: {detail}"),
        }
    }

    /// The key at fault, such as `server.port`, when the problem belongs to one.
    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    /// The environment variable that supplied the bad value, when one did.
    pub fn variable(&self) -> Option<&str> {
        self.variable.as_deref()
    }

    /// The whole message, which names the key and the variable.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for SettingsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for SettingsError {}

/// Every problem found in the settings, never empty.
///
/// A duplicate key in the file is reported by the YAML parser, which names the key's last segment (`port`, not
/// `server.port`) with its line and column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SettingsErrors(pub Vec<SettingsError>);

impl fmt::Display for SettingsErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid settings")?;
        for (index, problem) in self.0.iter().enumerate() {
            write!(f, "{} {problem}", if index == 0 { ":" } else { ";" })?;
        }
        Ok(())
    }
}

impl Error for SettingsErrors {}

impl From<SettingsError> for SettingsErrors {
    fn from(problem: SettingsError) -> Self {
        Self(vec![problem])
    }
}

/// How a leaf key may be left out or written `auto`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Must be given.
    Required,
    /// Has a default; `auto` is not accepted.
    Fixed,
    /// Has a default of `auto`, which the engine resolves at run time.
    Optional,
}

type Apply = fn(&mut Settings, &str) -> Result<(), String>;

/// How one leaf key reads its text.
struct Leaf {
    key: &'static str,
    kind: Kind,
    apply: Apply,
}

/// Every leaf key path, such as `memory.weight-streaming.copy-streams`, in the order of the example file.
pub fn known_keys() -> Vec<&'static str> {
    leaves().iter().map(|leaf| leaf.key).collect()
}

/// Loads the file (if any), applies the environment, validates, and builds the settings.
///
/// `with_model` is whether `model.artifact` and `model.name` are required: a tool that serves no model leaves them
/// unset.
pub(crate) fn load_optional(
    file: Option<&Path>,
    env: &dyn Fn(&str) -> Option<String>,
    with_model: bool,
) -> Result<Settings, SettingsErrors> {
    let leaves = leaves();
    let mut problems = Vec::new();
    let mut raw = HashMap::new();
    let mut source = HashMap::new();
    if let Some(file) = file {
        read_file(file, &leaves, &mut raw, &mut problems);
    }
    let mut blank = HashSet::new();
    apply_environment(env, &leaves, &mut raw, &mut source, &mut blank, &mut problems);

    let mut settings = Settings::with_model(ModelSettings::default());
    for leaf in &leaves {
        let Some(text) = raw.get(leaf.key) else {
            if leaf.kind == Kind::Required && with_model && !blank.contains(leaf.key) {
                problems.push(SettingsError {
                    key: Some(leaf.key.to_owned()),
                    variable: Some(variable_name(leaf.key)),
                    message: format!(
                        "{} is required (set it in the file or as {})",
                        leaf.key,
                        variable_name(leaf.key)
                    ),
                });
            }
            continue;
        };
        let text = text.trim();
        if text.eq_ignore_ascii_case("auto") && leaf.kind != Kind::Optional {
            problems.push(SettingsError::for_key(
                leaf.key,
                &source,
                "auto is not accepted, give a value",
            ));
            continue;
        }
        if let Err(detail) = (leaf.apply)(&mut settings, text) {
            problems.push(SettingsError::for_key(leaf.key, &source, detail));
        }
    }
    if settings.flash_prefix_single_tenant && settings.prefix_cache.size.bytes() == 0 {
        problems.push(SettingsError::for_key(
            "prefix-cache.size",
            &source,
            "must be greater than 0 when prefix-cache.flash is single-tenant",
        ));
    }
    if problems.is_empty() {
        Ok(settings)
    } else {
        Err(SettingsErrors(problems))
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: the configuration file is read once at startup, before the lattice exists"
)]
fn read_file(file: &Path, leaves: &[Leaf], raw: &mut HashMap<String, String>, problems: &mut Vec<SettingsError>) {
    if !fs::metadata(file).is_ok_and(|meta| meta.is_file()) {
        problems.push(SettingsError::new(format!(
            "configuration file not found: {}",
            file.display()
        )));
        return;
    }
    let text = match fs::read_to_string(file) {
        Ok(text) => text,
        Err(error) => {
            problems.push(SettingsError::new(format!(
                "configuration file {} could not be read: {error}",
                file.display()
            )));
            return;
        }
    };
    // A duplicate key is a parse error of the mapping, so it is reported here with the key named.
    let root: Value = match serde_yaml_ng::from_str(&text) {
        Ok(root) => root,
        Err(error) => {
            problems.push(SettingsError::new(format!(
                "configuration file {} is not valid YAML: {error}",
                file.display()
            )));
            return;
        }
    };
    match root {
        Value::Null => {}
        Value::Mapping(mapping) => walk("", &mapping, leaves, raw, problems),
        _ => problems.push(SettingsError::new(format!(
            "configuration file {} must hold a mapping of settings",
            file.display()
        ))),
    }
}

fn walk(
    prefix: &str,
    mapping: &Mapping,
    leaves: &[Leaf],
    raw: &mut HashMap<String, String>,
    problems: &mut Vec<SettingsError>,
) {
    for (name, value) in mapping {
        let Some(name) = name.as_str() else {
            problems.push(SettingsError::new(format!(
                "a key under {prefix:?} is not text: {name:?}"
            )));
            continue;
        };
        let key = if prefix.is_empty() {
            name.to_owned()
        } else {
            format!("{prefix}.{name}")
        };
        let section_prefix = format!("{key}.");
        let is_leaf = leaves.iter().any(|leaf| leaf.key == key);
        let is_section = !is_leaf && leaves.iter().any(|leaf| leaf.key.starts_with(&section_prefix));
        let problem = |detail: &str| SettingsError {
            key: Some(key.clone()),
            variable: None,
            message: format!("{key} {detail}"),
        };
        if !is_leaf && !is_section {
            let message = match retired::key_message(&key) {
                Some(message) => format!("{key} is retired: {message}"),
                None => format!("unknown setting {key}"),
            };
            problems.push(SettingsError {
                key: Some(key),
                variable: None,
                message,
            });
        } else if value.is_null() {
            problems.push(problem("has no value"));
        } else if is_section {
            match value {
                Value::Mapping(inner) => walk(&key, inner, leaves, raw, problems),
                _ => problems.push(problem("is a section, not a value")),
            }
        } else {
            match value {
                Value::String(text) => drop(raw.insert(key, text.clone())),
                Value::Number(number) => drop(raw.insert(key, number.to_string())),
                Value::Bool(flag) => drop(raw.insert(key, flag.to_string())),
                _ => problems.push(problem("must be a single value")),
            }
        }
    }
}

fn apply_environment(
    env: &dyn Fn(&str) -> Option<String>,
    leaves: &[Leaf],
    raw: &mut HashMap<String, String>,
    source: &mut HashMap<String, String>,
    blank: &mut HashSet<&'static str>,
    problems: &mut Vec<SettingsError>,
) {
    for variable in retired::variables() {
        if env(variable).is_some() {
            let message = retired::message(variable).unwrap_or_default();
            problems.push(SettingsError {
                key: None,
                variable: Some(variable.to_owned()),
                message: format!("{variable} is retired: {message}"),
            });
        }
    }
    for leaf in leaves {
        let mut variable = variable_name(leaf.key);
        let mut value = env(&variable);
        if value.is_none() && leaf.key == "server.port" {
            value = env("PORT");
            variable = "PORT".to_owned();
        }
        let Some(value) = value else { continue };
        if value.trim().is_empty() {
            problems.push(SettingsError {
                key: Some(leaf.key.to_owned()),
                variable: Some(variable.clone()),
                message: format!("{variable} is empty"),
            });
            blank.insert(leaf.key);
            continue;
        }
        raw.insert(leaf.key.to_owned(), value);
        source.insert(leaf.key.to_owned(), variable);
    }
}

// Typed reads of a key's text.

fn int<T: TryFrom<i64>>(text: &str, min: i64, max: i64) -> Result<T, String> {
    let value: i64 = text.parse().map_err(|_| format!("not a whole number: {text}"))?;
    let range = || format!("must be {min} to {max}: {text}");
    if value < min || value > max {
        return Err(range());
    }
    T::try_from(value).map_err(|_| range())
}

/// The IP address `text` names; an IPv4-mapped IPv6 address (`::ffff:a.b.c.d`) is the IPv4 address it maps, so that
/// every platform binds the same family.
fn address(text: &str) -> Result<IpAddr, String> {
    let host: IpAddr = text.parse().map_err(|_| format!("not an IP address: {text}"))?;
    Ok(host.to_canonical())
}

fn decimal(text: &str) -> Result<f32, String> {
    let value: f32 = text.parse().map_err(|_| format!("not a number: {text}"))?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("not a finite number: {text}"))
    }
}

fn temperature(text: &str) -> Result<f32, String> {
    let value = decimal(text)?;
    if value < 0.0 {
        Err(format!("must be 0 or more: {text}"))
    } else {
        Ok(value)
    }
}

fn top_p(text: &str) -> Result<f32, String> {
    let value = decimal(text)?;
    if value > 0.0 && value <= 1.0 {
        Ok(value)
    } else {
        Err(format!("must be above 0 and at most 1: {text}"))
    }
}

fn size(text: &str, min: u64) -> Result<ByteSize, String> {
    let value = ByteSize::parse(text)?;
    if value.bytes() < min {
        Err(format!("must be at least {min} bytes: {text}"))
    } else {
        Ok(value)
    }
}

fn duration(text: &str, positive: bool) -> Result<Duration, String> {
    let value = parse_duration(text)?;
    if positive && value.is_zero() {
        Err(format!("must be positive: {text}"))
    } else {
        Ok(value)
    }
}

fn name(text: &str) -> Result<String, String> {
    if text.is_empty() {
        Err("must not be blank".to_owned())
    } else {
        Ok(text.to_owned())
    }
}

fn kv_format(text: &str) -> Result<KvFormat, String> {
    match text.to_ascii_lowercase().as_str() {
        "nvfp4" => Ok(KvFormat::Nvfp4),
        "fp8" => Ok(KvFormat::Fp8),
        "bf16" => Ok(KvFormat::Bf16),
        _ => Err(format!("must be nvfp4, fp8, bf16 or auto: {text}")),
    }
}

fn gdn_prompt_recurrence(text: &str) -> Result<GdnPromptRecurrence, String> {
    match text.to_ascii_lowercase().as_str() {
        "rows" => Ok(GdnPromptRecurrence::Rows),
        "chunked" => Ok(GdnPromptRecurrence::Chunked),
        _ => Err(format!("must be rows, chunked or auto: {text}")),
    }
}

fn gdn_chunked_warps(text: &str) -> Result<ChunkedWarps, String> {
    ChunkedWarps::new(int::<u32>(text, 1, 8)?).ok_or_else(|| format!("must be 1, 2, 4 or 8: {text}"))
}

fn speculation_mode(text: &str) -> Result<SpeculationMode, String> {
    match text.to_ascii_lowercase().as_str() {
        "artifact" => Ok(SpeculationMode::Artifact),
        "mtp" => Ok(SpeculationMode::Mtp),
        "dflash2" => Ok(SpeculationMode::Dflash2),
        "none" => Ok(SpeculationMode::None),
        _ => Err(format!("must be artifact, mtp, dflash2 or none: {text}")),
    }
}

fn qwen4_expert_routing(text: &str) -> Result<Qwen4ExpertRouting, String> {
    match text.to_ascii_lowercase().as_str() {
        "host" => Ok(Qwen4ExpertRouting::Host),
        "device-if-resident" => Ok(Qwen4ExpertRouting::DeviceIfResident),
        _ => Err(format!("must be host or device-if-resident: {text}")),
    }
}

fn host_layer_compute(text: &str) -> Result<HostLayerCompute, String> {
    match text.to_ascii_lowercase().as_str() {
        "cpu" => Ok(HostLayerCompute::Cpu),
        "stream" => Ok(HostLayerCompute::Stream),
        _ => Err(format!("must be auto, cpu or stream: {text}")),
    }
}

fn checkpoint(text: &str) -> Result<u32, String> {
    let value: u32 = int(text, 1, COUNT_MAX)?;
    if value.is_multiple_of(512) {
        Ok(value)
    } else {
        Err(format!("must be a positive multiple of 512: {text}"))
    }
}

/// The value of an optional key: `auto`, or the text parsed by `parse`.
fn auto_or<T>(text: &str, parse: impl FnOnce(&str) -> Result<T, String>) -> Result<Auto<T>, String> {
    if text.eq_ignore_ascii_case("auto") {
        Ok(Auto::Auto)
    } else {
        parse(text).map(Auto::Value)
    }
}

/// Stores the parsed value of a key.
macro_rules! assign {
    ($place:expr, $value:expr) => {{
        $place = $value?;
        Ok(())
    }};
}

fn required(key: &'static str, apply: Apply) -> Leaf {
    Leaf {
        key,
        kind: Kind::Required,
        apply,
    }
}

fn fixed(key: &'static str, apply: Apply) -> Leaf {
    Leaf {
        key,
        kind: Kind::Fixed,
        apply,
    }
}

fn optional(key: &'static str, apply: Apply) -> Leaf {
    Leaf {
        key,
        kind: Kind::Optional,
        apply,
    }
}

/// Every leaf key, in the order of the example file.
fn leaves() -> Vec<Leaf> {
    vec![
        required("model.artifact", |s, t| {
            assign!(s.model.artifact, Ok::<PathBuf, String>(PathBuf::from(t)))
        }),
        required("model.name", |s, t| assign!(s.model.name, name(t))),
        fixed("model.qwen4-int8-output-head", |s, t| {
            if t.is_empty() {
                return Err("must be a path or off".into());
            }
            s.qwen4_int8_output_head = (t != "off").then(|| PathBuf::from(t));
            Ok(())
        }),
        fixed("model.qwen4-compact-expert-bank", |s, t| {
            if t.is_empty() {
                return Err("must be a path or off".into());
            }
            s.qwen4_compact_expert_bank = (t != "off").then(|| PathBuf::from(t));
            Ok(())
        }),
        fixed("sampling.temperature", |s, t| {
            assign!(s.sampling.temperature, temperature(t))
        }),
        fixed("sampling.top-k", |s, t| assign!(s.sampling.top_k, int(t, 0, COUNT_MAX))),
        fixed("sampling.top-p", |s, t| assign!(s.sampling.top_p, top_p(t))),
        fixed("server.host", |s, t| assign!(s.server.host, address(t))),
        fixed("server.port", |s, t| assign!(s.server.port, int(t, 1, 65535))),
        fixed("server.shutdown-timeout", |s, t| {
            assign!(s.server.shutdown_timeout, duration(t, true))
        }),
        fixed("server.requests.default-max-tokens", |s, t| {
            assign!(s.server.requests.default_max_tokens, int(t, 1, COUNT_MAX))
        }),
        fixed("server.requests.max-queued", |s, t| {
            assign!(s.server.requests.max_queued, int(t, 0, COUNT_MAX))
        }),
        fixed("server.requests.max-body-size", |s, t| {
            assign!(s.server.requests.max_body_size, size(t, 1))
        }),
        fixed("server.requests.timeout", |s, t| {
            assign!(s.server.requests.timeout, duration(t, true))
        }),
        optional("server.requests.max-stream-buffer", |s, t| {
            assign!(s.server.requests.max_stream_buffer, auto_or(t, |t| size(t, 1)))
        }),
        fixed("context.max-tokens", |s, t| {
            assign!(s.context.max_tokens, int(t, 1, COUNT_MAX))
        }),
        optional("context.kv-cache-format", |s, t| {
            assign!(s.context.kv_cache_format, auto_or(t, kv_format))
        }),
        fixed("context.kv-cache-on-gpu-tokens", |s, t| {
            assign!(s.context.kv_cache_on_gpu_tokens, int(t, 0, COUNT_MAX))
        }),
        fixed("speculation.mode", |s, t| {
            assign!(s.speculation.mode, speculation_mode(t))
        }),
        fixed("prefix-cache.flash", |s, t| {
            s.flash_prefix_single_tenant = match t {
                "off" => false,
                "single-tenant" => true,
                other => return Err(format!("must be off or single-tenant, got {other:?}")),
            };
            Ok(())
        }),
        fixed("prefix-cache.size", |s, t| assign!(s.prefix_cache.size, size(t, 0))),
        fixed("prefix-cache.checkpoint-tokens", |s, t| {
            assign!(s.prefix_cache.checkpoint_tokens, checkpoint(t))
        }),
        fixed("prefix-cache.copy-piece-bytes", |s, t| {
            assign!(s.prefix_cache.copy_piece_bytes, size(t, 1))
        }),
        fixed("batching.max-sequences", |s, t| {
            assign!(s.batching.max_sequences, int(t, 0, COUNT_MAX))
        }),
        optional("batching.max-sequences-per-pass", |s, t| {
            assign!(s.batching.max_sequences_per_pass, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        optional("batching.max-tokens-per-pass", |s, t| {
            assign!(s.batching.max_tokens_per_pass, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        optional("batching.prefill-chunk-tokens", |s, t| {
            assign!(s.batching.prefill_chunk_tokens, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        fixed("batching.forced-rows", |s, t| {
            assign!(s.batching.forced_rows, int(t, 0, COUNT_MAX))
        }),
        optional("memory.host-limit", |s, t| {
            assign!(s.memory.host_limit, auto_or(t, |t| size(t, 0)))
        }),
        optional("memory.host-weights-limit", |s, t| {
            assign!(s.memory.host_weights_limit, auto_or(t, |t| size(t, 1)))
        }),
        optional("memory.host-margin", |s, t| {
            assign!(s.memory.host_margin, auto_or(t, |t| size(t, 0)))
        }),
        optional("memory.staging-slots", |s, t| {
            assign!(s.memory.staging_slots, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        optional("memory.disk-window-slots", |s, t| {
            assign!(s.memory.disk_window_slots, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        optional("memory.disk-read-piece", |s, t| {
            assign!(s.memory.disk_read_piece, auto_or(t, |t| size(t, 1)))
        }),
        optional("memory.gpu-limit", |s, t| {
            assign!(s.memory.gpu_limit, auto_or(t, |t| size(t, 1)))
        }),
        fixed("memory.gpu-reserve", |s, t| assign!(s.memory.gpu_reserve, size(t, 0))),
        optional("memory.runtime-reserve", |s, t| {
            assign!(s.memory.runtime_reserve, auto_or(t, |t| size(t, 0)))
        }),
        optional("memory.runtime-headroom", |s, t| {
            assign!(s.memory.runtime_headroom, auto_or(t, |t| size(t, 0)))
        }),
        optional("memory.pinned-buffer-pool", |s, t| {
            assign!(s.memory.pinned_buffer_pool, auto_or(t, |t| size(t, 0)))
        }),
        fixed("memory.weight-streaming.concurrent-reads", |s, t| {
            assign!(s.memory.weight_streaming.concurrent_reads, int(t, 1, COUNT_MAX))
        }),
        fixed("memory.weight-streaming.read-split", |s, t| {
            assign!(s.memory.weight_streaming.read_split, int(t, 1, COUNT_MAX))
        }),
        fixed("memory.weight-streaming.copy-streams", |s, t| {
            assign!(s.memory.weight_streaming.copy_streams, int(t, 1, COUNT_MAX))
        }),
        fixed("memory.weight-streaming.gpu-streams", |s, t| {
            assign!(s.memory.weight_streaming.gpu_streams, int(t, 1, COUNT_MAX))
        }),
        fixed("memory.weight-streaming.qwen4-expert-routing", |s, t| {
            assign!(s.memory.weight_streaming.qwen4_expert_routing, qwen4_expert_routing(t))
        }),
        optional("memory.host-layers.compute", |s, t| {
            assign!(s.memory.host_layers.compute, auto_or(t, host_layer_compute))
        }),
        optional("memory.host-layers.gemv-rows", |s, t| {
            assign!(s.memory.host_layers.gemv_rows, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        optional("memory.host-layers.prefill-slots", |s, t| {
            assign!(s.memory.host_layers.prefill_slots, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        optional("host.cpus", |s, t| assign!(s.host.cpus, auto_or(t, CpuList::parse))),
        fixed("host.task-parallelism", |s, t| {
            assign!(s.host.task_parallelism, int(t, 1, COUNT_MAX))
        }),
        optional("host.max-batch-size", |s, t| {
            assign!(s.host.max_batch_size, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        optional("host.native-cache", |s, t| {
            assign!(s.host.native_cache, auto_or(t, |t| Ok(PathBuf::from(t))))
        }),
        fixed("host.copy-chunk-bytes", |s, t| {
            assign!(s.host.copy_chunk_bytes, size(t, 1))
        }),
        optional("kernels.rms-norm-decode-slices", |s, t| {
            assign!(
                s.kernels.rms_norm_decode_slices,
                auto_or(t, |t| int(t, 1, MAX_RMS_NORM_SLICES))
            )
        }),
        optional("kernels.fused-verify-from", |s, t| {
            assign!(s.kernels.fused_verify_from, auto_or(t, FusedVerifyFrom::parse))
        }),
        fixed("kernels.nvfp4-single-term", |s, t| {
            assign!(s.kernels.nvfp4_single_term, SingleTermMask::parse(t))
        }),
        optional("kernels.gdn-prompt-recurrence", |s, t| {
            assign!(s.kernels.gdn_prompt_recurrence, auto_or(t, gdn_prompt_recurrence))
        }),
        fixed("kernels.gdn-chunked-warps", |s, t| {
            assign!(s.kernels.gdn_chunked_warps, gdn_chunked_warps(t))
        }),
        fixed("kernels.trellis.tensor-core-max-tokens", |s, t| {
            assign!(
                s.kernels.trellis.tensor_core_max_tokens,
                int(t, i64::from(MIN_TENSOR_CORE_ROWS), COUNT_MAX)
            )
        }),
        optional("kernels.trellis.target-blocks", |s, t| {
            assign!(s.kernels.trellis.target_blocks, auto_or(t, |t| int(t, 1, COUNT_MAX)))
        }),
        fixed("kernels.trellis.whole-k-min-tokens", |s, t| {
            assign!(s.kernels.trellis.whole_k_min_tokens, int(t, 1, COUNT_MAX))
        }),
        fixed("kernels.trellis.wide-block-min-tokens", |s, t| {
            assign!(s.kernels.trellis.wide_block_min_tokens, int(t, 1, COUNT_MAX))
        }),
        fixed("kernels.compile.stack", |s, t| {
            assign!(s.kernels.compile.stack, size(t, 1 << 20))
        }),
        fixed("kernels.graphs.captures-per-view", |s, t| {
            assign!(s.kernels.graphs.captures_per_view, int(t, 0, COUNT_MAX))
        }),
    ]
}
