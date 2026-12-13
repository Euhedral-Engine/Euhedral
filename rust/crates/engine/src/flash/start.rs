//! What a Flash-Next start decides before it touches the device: the artifact's model family, how many sequences it
//! holds and the host budget its plan is made against. Each is a pure function over what the startup read, so a
//! refusal is a returned value that names the setting and its value.

use std::fs::File;
use std::io::Read;
use std::path::Path;

pub use euhedral_inference_edrl::ModelFamily;
use euhedral_inference_edrl::{DETECT_BYTES, EdrlError};
use euhedral_inference_settings::{
    Auto, BatchingSettings, ContextSettings, GdnPromptRecurrence, KernelSettings, KvFormat, MemorySettings, Settings,
};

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

/// Refuses an explicit FP8 attention cache: the Flash-Next sequence stores NVFP4 whatever the setting says, so FP8
/// would be planned but never used.
pub fn no_fp8_cache(context: &ContextSettings) -> Result<(), EngineError> {
    if context.kv_cache_format != Auto::Value(KvFormat::Fp8) {
        return Ok(());
    }
    Err(EngineError::Runtime(
        "context.kv-cache-format is `fp8`, but a Flash-Next engine's attention stages read only the NVFP4 cache; set it \
         to `nvfp4` or `auto`"
            .to_owned(),
    ))
}

/// Refuses the settings a Flash-Next engine cannot serve, before anything is opened or allocated: the sequences
/// ([`one_sequence`]), the single-term mask ([`no_single_term`]), the chunked recurrence ([`no_chunked_recurrence`]), the cache format ([`no_fp8_cache`]) and the streams
/// ([`compute_streams`], returned).
pub fn check_settings(settings: &Settings) -> Result<usize, EngineError> {
    one_sequence(&settings.batching)?;
    no_single_term(&settings.kernels)?;
    no_chunked_recurrence(&settings.kernels)?;
    no_fp8_cache(&settings.context)?;
    compute_streams(&settings.memory)
}

/// The family's name as the server reports it (the `family` label of `euhedral_engine_info` and the startup summary).
pub fn family_name(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::DenseV2 => "dense",
        ModelFamily::FlashNextV3 => "flash-next",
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
                    "the artifact's container version {found} is not one this engine serves (2: dense, 3: Flash-Next)"
                )
            }
            EdrlError::UnsupportedArchitecture { found } => {
                format!("the artifact's model family (architecture {found}) is not served: only qwen4_exp (1) is")
            }
            other => other.to_string(),
        })
    })
}

#[cfg(test)]
#[path = "../../tests/unit/flash/start.rs"]
mod tests;
