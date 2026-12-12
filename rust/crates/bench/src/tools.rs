//! What the quality commands share: the engine settings of a tool run, and the few blocking file calls of the
//! binary's main thread.

use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use euhedral_inference_quantization::kld::{KldError, Reference, open_records};
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{ByteSize, ModelSettings, Settings, load_file, process_env};
use euhedral_io::{AsyncIo, AsyncIoOptions, OwnedFile};

use crate::await_value;
use crate::error::ConfigError;

fn invalid<T>(message: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError::Invalid(message.into()))
}

/// The engine settings of a quality run: the settings file `config` names (or the defaults), with the artifact, a
/// context that holds `context_tokens` tokens and no prefix cache, which a fresh sequence per run does not use.
pub fn tool_settings(artifact: &Path, config: Option<&Path>, context_tokens: usize) -> Result<Settings, ConfigError> {
    let model = ModelSettings {
        artifact: artifact.to_path_buf(),
        name: artifact
            .file_stem()
            .map_or_else(|| "model".to_string(), |stem| stem.to_string_lossy().into_owned()),
    };
    let mut settings = match config {
        None => Settings::with_model(model.clone()),
        Some(path) => {
            load_file(path, &process_env).or_else(|errors| invalid(format!("{}: {errors}", path.display())))?
        }
    };
    settings.model = model;
    settings.context.max_tokens = u32::try_from(context_tokens.next_multiple_of(512))
        .or_else(|_| invalid(format!("a context of {context_tokens} tokens is too long")))?;
    settings.prefix_cache.size = ByteSize::mib(0);
    Ok(settings)
}

/// Appends `text` to the file at `path`, creating it.
#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: the summary is appended once per reference, on the main thread, between runs"
)]
pub fn append_text(path: &Path, text: &str) -> Result<(), ConfigError> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .or_else(|error| invalid(format!("{}: {error}", path.display())))?;
    file.write_all(text.as_bytes())
        .or_else(|error| invalid(format!("{}: {error}", path.display())))
}

/// The host runtime of a tool run: its asynchronous file I/O reads the references and the records, and its pool runs
/// the scoring of the rows. Dropping it closes the runtime gracefully, for up to the settings' shutdown timeout, and
/// forces the close past that, so drop it after the engine has shut down.
pub struct Host {
    runtime: Arc<HostRuntime>,
    timeout: Duration,
    closed: Arc<Handoff<()>>,
}

impl fmt::Debug for Host {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Host").finish_non_exhaustive()
    }
}

impl Host {
    /// Starts the host runtime `settings` describe.
    pub fn start(settings: &Settings) -> Result<Host, ConfigError> {
        let runtime = HostRuntime::start(settings, AsyncIoOptions::default(), |frame, _| drop(frame))
            .map_err(|error| ConfigError::Invalid(format!("the host runtime would not start: {error}")))?;
        let closed = Handoff::new();
        let sender = Arc::clone(&closed);
        runtime
            .on_complete(Box::new(move || sender.send(())))
            .map_err(|_| ConfigError::Invalid("the host runtime's close was already claimed".to_owned()))?;
        Ok(Host {
            runtime: Arc::new(runtime),
            timeout: settings.server.shutdown_timeout,
            closed,
        })
    }

    /// The runtime, to start runs on and to read files through.
    pub fn runtime(&self) -> &Arc<HostRuntime> {
        &self.runtime
    }
}

impl Drop for Host {
    #[allow(
        clippy::disallowed_methods,
        reason = "the binary's main thread, after the engine has shut down: it waits for the close it started"
    )]
    fn drop(&mut self) {
        self.runtime.close_gracefully(Instant::now() + self.timeout);
        if self.closed.wait(self.timeout).is_err() {
            self.runtime.close();
            let _ = self.closed.wait(self.timeout);
        }
    }
}

/// Reads the references at `paths` (the headers and tokens, not the records) through `io`: a run's context, which its
/// engine's settings need, is known only once the headers are read. Waits for the reads: called by the binary's main
/// thread only.
pub fn read_references(io: &Arc<AsyncIo>, paths: &[PathBuf]) -> Result<Vec<Reference>, KldError> {
    let pending: Vec<_> = paths.iter().map(|path| Reference::read(io, path)).collect();
    pending.iter().map(|handoff| await_value(handoff)).collect()
}

/// Opens the record files at `paths` through `io`, the `AsyncIo` that will read them (a file belongs to the one that
/// opened it). Waits for the opens: called by the binary's main thread only.
pub fn open_record_files(io: &Arc<AsyncIo>, paths: &[PathBuf]) -> Result<Vec<Arc<OwnedFile>>, KldError> {
    let pending: Vec<_> = paths.iter().map(|path| open_records(io, path)).collect();
    pending
        .iter()
        .map(|handoff| await_value(handoff).map(Arc::new))
        .collect()
}
