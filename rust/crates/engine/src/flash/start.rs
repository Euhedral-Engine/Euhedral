//! What a Flash-Next start decides before it touches the device: the artifact's model family, how many sequences it
//! holds and the host budget its plan is made against. Each is a pure function over what the startup read, so a
//! refusal is a returned value that names the setting and its value.

use std::fs::File;
use std::io::Read;
use std::path::Path;

pub use euhedral_inference_edrl::ModelFamily;
use euhedral_inference_edrl::{DETECT_BYTES, EdrlError};
use euhedral_inference_model::flash_config::LARGEST_PREFILL_CHUNK_TOKENS;
use euhedral_inference_model::residency::layout::PAGE_TOKENS;
use euhedral_inference_settings::{
    Auto, BatchingSettings, ContextSettings, GdnPromptRecurrence, KernelSettings, KvFormat, MemorySettings, Settings,
    SpeculationMode,
};

use super::step::MAX_INDEXED_PREFILL_CHUNK_TOKENS;
use crate::error::EngineError;

/// The sequences a Flash-Next engine holds: one, its state being a single sequence's. `batching.max-sequences` 0
/// (automatic) gives 1; 1 is accepted; a larger value is refused with the value (never clamped).
pub fn one_sequence(batching: &BatchingSettings) -> Result<usize, EngineError> {
    match batching.max_sequences {
        0 | 1 => Ok(1),
        stated => Err(EngineError::Runtime(format!(
            "batching.max-sequences is {stated}, but a Flash-Next engine serves one sequence at a time; set it to 1 \
             (or leave it automatic)"
        ))),
    }
}

/// The compute streams a Flash-Next engine opens: `memory.weight-streaming.gpu-streams`, at least 1. Zero is refused,
/// not raised.
pub fn compute_streams(memory: &MemorySettings) -> Result<usize, EngineError> {
    match memory.weight_streaming.gpu_streams {
        0 => Err(EngineError::Runtime(
            "memory.weight-streaming.gpu-streams is 0: a step needs at least 1 stream".to_string(),
        )),
        streams => Ok(streams as usize),
    }
}

/// Refuses a single-term mask: a Flash-Next engine has no single-term kernel, so the setting would change nothing.
pub fn no_single_term(kernels: &KernelSettings) -> Result<(), EngineError> {
    if kernels.nvfp4_single_term.is_empty() {
        return Ok(());
    }
    Err(EngineError::Runtime(format!(
        "kernels.nvfp4-single-term is `{}`, but a Flash-Next engine has no single-term kernels; set it to `none`",
        kernels.nvfp4_single_term.text()
    )))
}

/// Refuses a stated `chunked` prompt recurrence (`auto` is `rows` here): a Flash-Next engine submits its recurrence with the row kernels, so the
/// setting would change nothing.
pub fn no_chunked_recurrence(kernels: &KernelSettings) -> Result<(), EngineError> {
    if kernels.gdn_prompt_recurrence != Auto::Value(GdnPromptRecurrence::Chunked) {
        return Ok(());
    }
    Err(EngineError::Runtime(
        "kernels.gdn-prompt-recurrence is `chunked`, but a Flash-Next engine runs only the row recurrence; set it to \
         `rows`"
            .to_owned(),
    ))
}

/// Resolves the Flash-Next cache format before the runtime opens.
pub fn cache_format(context: &ContextSettings) -> Result<KvFormat, EngineError> {
    match context.kv_cache_format {
        Auto::Auto | Auto::Value(KvFormat::Nvfp4) => Ok(KvFormat::Nvfp4),
        Auto::Value(KvFormat::Fp8) => Ok(KvFormat::Fp8),
        Auto::Value(KvFormat::Bf16) => Err(EngineError::Runtime(
            "context.kv-cache-format is `bf16`; Flash-Next accepts `auto`, `nvfp4` or `fp8`".to_owned(),
        )),
    }
}

fn check_prefill_chunk(batching: &BatchingSettings) -> Result<(), EngineError> {
    let Some(rows) = batching.prefill_chunk_tokens.into_value().map(u64::from) else {
        return Ok(());
    };
    if rows == 0 || rows > MAX_INDEXED_PREFILL_CHUNK_TOKENS {
        return Err(EngineError::Runtime(format!(
            "batching.prefill-chunk-tokens is {rows}; Flash-Next accepts 1 through {MAX_INDEXED_PREFILL_CHUNK_TOKENS}"
        )));
    }
    if rows > LARGEST_PREFILL_CHUNK_TOKENS && !rows.is_multiple_of(PAGE_TOKENS) {
        return Err(EngineError::Runtime(format!(
            "batching.prefill-chunk-tokens is {rows}; above {LARGEST_PREFILL_CHUNK_TOKENS} it must be a multiple of \
             {PAGE_TOKENS}"
        )));
    }
    Ok(())
}

/// Validates the settings before opening the artifact and returns the stream count and resolved cache format.
pub fn check_settings(settings: &Settings) -> Result<(usize, KvFormat), EngineError> {
    if settings.flash_prefix_single_tenant && settings.prefix_cache.size.bytes() == 0 {
        return Err(EngineError::Runtime(
            "prefix-cache.size must be greater than 0 when prefix-cache.flash is single-tenant".into(),
        ));
    }
    if settings.qwen4_int8_output_head.is_some() && settings.speculation.mode != SpeculationMode::None {
        return Err(EngineError::Runtime(
            "model.qwen4-int8-output-head requires speculation.mode=none".into(),
        ));
    }
    if settings.qwen4_compact_expert_bank.is_some() && settings.speculation.mode != SpeculationMode::None {
        return Err(EngineError::Runtime(
            "model.qwen4-compact-expert-bank requires speculation.mode=none".into(),
        ));
    }
    one_sequence(&settings.batching)?;
    no_single_term(&settings.kernels)?;
    no_chunked_recurrence(&settings.kernels)?;
    check_prefill_chunk(&settings.batching)?;
    Ok((compute_streams(&settings.memory)?, cache_format(&settings.context)?))
}

/// The family's name as the server reports it (the `family` label of `euhedral_engine_info` and the startup summary).
pub fn family_name(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::DenseV2 => "dense",
        ModelFamily::FlashNextV3 => "flash-next",
        ModelFamily::Qwen4MoeV3 => "qwen4-moe",
    }
}

/// The family of the artifact at `path`, from its first bytes, or the refusal that names what the file is or why it
/// cannot be read.
#[allow(
    clippy::disallowed_methods,
    reason = "startup: the artifact's first bytes are read once, before the engine starts"
)]
pub fn family_at(path: &Path) -> Result<ModelFamily, EngineError> {
    let mut head = [0u8; DETECT_BYTES];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut head))
        .map_err(|error| EngineError::Runtime(format!("{} cannot be read ({error})", path.display())))?;
    family_of(&head)
}

/// The family of the artifact whose first bytes are `head`, or the refusal that names what the file is: a magic, a
/// container version or an architecture this engine does not serve.
pub fn family_of(head: &[u8; DETECT_BYTES]) -> Result<ModelFamily, EngineError> {
    ModelFamily::detect(head).map_err(|error| {
        EngineError::Runtime(match error {
            EdrlError::BadMagic { found } => format!("the artifact is not an EDRL file: its magic is {found:#010x}"),
            EdrlError::UnsupportedVersion { found } => {
                format!(
                    "the artifact's container version {found} is not one this engine serves (2: dense, 3: qwen4_exp and qwen4_moe)"
                )
            }
            EdrlError::UnsupportedArchitecture { found } => {
                format!("the artifact's model family (architecture {found}) is not served: version 3 supports qwen4_exp (1) and qwen4_moe (2)")
            }
            other => other.to_string(),
        })
    })
}

#[cfg(test)]
#[path = "../../tests/unit/flash/start.rs"]
mod tests;
