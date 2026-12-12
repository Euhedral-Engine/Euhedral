//! What the command-line subcommands share: the flag splitting, the default CUDA library, the longest wait and the
//! engine settings a scoring run starts from.

use std::env::consts;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use euhedral_inference_quantization::kld::Reference;
use euhedral_inference_settings::{Auto, ByteSize, ModelSettings, Settings, SpeculationMode, load_file, process_env};

/// The longest a command's run takes: a bound on the wait, not a rate.
pub(crate) const LONGEST_RUN: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// The library the build puts the CUDA layer in, where this platform has one; other platforms name it.
pub(crate) fn default_library() -> Option<PathBuf> {
    (consts::OS == "linux" && consts::ARCH == "x86_64")
        .then(|| PathBuf::from("build/native/linux-x64/lib/libeuhedral_cuda.so"))
}

/// How many chunks the engine holds at once and how many rows each verifies in a pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pass {
    pub batch: usize,
    pub rows: usize,
}

/// The host's share of a run: memory for host-backed weights and the workers taking host work; unset keeps the
/// engine's defaults.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Memory {
    pub host_mib: Option<u64>,
    pub workers: Option<u32>,
}

/// The engine's settings for scoring `artifact` in chunks of up to `context` tokens.
pub(crate) fn engine_settings(
    artifact: &Path,
    config: Option<&Path>,
    context: usize,
    pass: Pass,
    memory: Memory,
) -> Result<Settings, String> {
    let model = ModelSettings {
        artifact: artifact.to_path_buf(),
        name: artifact
            .file_stem()
            .map_or_else(|| "model".to_owned(), |stem| stem.to_string_lossy().into_owned()),
    };
    let mut settings = match config {
        None => Settings::with_model(model.clone()),
        Some(path) => load_file(path, &process_env).map_err(|errors| format!("{}: {errors}", path.display()))?,
    };
    settings.model = model;
    settings.context.max_tokens = u32::try_from(context.next_multiple_of(512))
        .map_err(|_| format!("a context of {context} tokens is too long"))?;
    settings.prefix_cache.size = ByteSize::mib(0);
    // Teacher-forced rows never draft: take no draft layer or draft state.
    settings.speculation.mode = SpeculationMode::None;
    // The engine holds a sequence for each chunk in flight, each sized to verify `rows` forced tokens in a pass.
    settings.batching.max_sequences = u32::try_from(pass.batch).map_err(|_| "--batch is too large".to_owned())?;
    settings.batching.forced_rows = u32::try_from(pass.rows).map_err(|_| "--rows is too large".to_owned())?;
    if let Some(mib) = memory.host_mib {
        settings.memory.host_weights_limit = Auto::Value(ByteSize::mib(mib));
    }
    if let Some(workers) = memory.workers {
        settings.host.task_parallelism = workers;
    }
    Ok(settings)
}

/// The context and the chunks in the header of a reference file, read before the engine starts so the engine's
/// context can hold a chunk.
#[allow(
    clippy::disallowed_methods,
    reason = "a binary: its main thread reads a header before the engine starts"
)]
pub(crate) fn dimensions(path: &Path) -> Result<(usize, usize), String> {
    let mut header = [0u8; 20];
    File::open(path)
        .and_then(|mut file| file.read_exact(&mut header))
        .map_err(|error| format!("{}: {error}", path.display()))?;
    let (context, _, chunks) =
        Reference::parse_header(&header).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok((context, chunks))
}

/// Splits `--config FILE` (the settings') from the flags the library parses.
pub(crate) fn split_config(args: &[String]) -> Result<(Option<PathBuf>, Vec<String>), String> {
    let (mut config, mut rest) = (None, Vec::new());
    let mut words = args.iter();
    while let Some(word) = words.next() {
        if word == "--config" {
            let value = words.next().ok_or("--config needs a value")?;
            config = Some(PathBuf::from(value));
        } else {
            rest.push(word.clone());
        }
    }
    Ok((config, rest))
}
