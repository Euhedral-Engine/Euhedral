//! The engine as the server's backend: where its CUDA library is, how long its start may take, and how its start
//! errors read.

use std::env::current_exe;
use std::path::{Path, PathBuf};
use std::time::Duration;

use euhedral_inference_api_server::engine_backend::{KernelImages, start_with_images};
use euhedral_inference_api_server::{EngineHost, StartError as EngineStartError};
use euhedral_inference_settings::{Auto, Settings};

use crate::{Close, StartError, Started};

/// What the engine's start waits for the engine to load: no limit in practice (the
/// operator stops a start that hangs). A bounded value because the wait takes a duration.
pub const START_LIMIT: Duration = Duration::from_secs(u32::MAX as u64);

/// The file name of the CUDA library on this platform.
fn library_name() -> &'static str {
    if cfg!(windows) {
        "euhedral_cuda.dll"
    } else {
        "libeuhedral_cuda.so"
    }
}

/// The places the CUDA library may be, in order: `lib/` under `host.native-cache` when that is set; else `lib/` beside
/// the executable and, when the executable's directory is named `bin` and `share/euhedral_cuda` is a directory beside
/// it (the bundle: `bin/euhedral-server` with `lib/` beside `bin/`), `lib/` beside that directory. The layout is `lib/`, `share/` and `cuda/` under one root.
pub fn library_candidates(settings: &Settings, executable: Option<&Path>) -> Vec<PathBuf> {
    let library = |root: &Path| root.join("lib").join(library_name());
    if let Auto::Value(root) = &settings.host.native_cache {
        return vec![library(root)];
    }
    let directory = executable
        .and_then(Path::parent)
        .map_or_else(PathBuf::new, Path::to_path_buf);
    let mut candidates = vec![library(&directory)];
    if directory.file_name().is_some_and(|name| name == "bin")
        && let Some(root) = directory.parent()
        && root.join("share").join("euhedral_cuda").is_dir()
    {
        candidates.push(library(root));
    }
    candidates
}

/// The CUDA library: the first of [`library_candidates`] that is a file, else the first of them.
pub fn library_path(settings: &Settings, executable: Option<&Path>) -> PathBuf {
    let candidates = library_candidates(settings, executable);
    candidates
        .iter()
        .find(|candidate| candidate.is_file())
        .or_else(|| candidates.first())
        .cloned()
        .unwrap_or_default()
}

/// The server's start error for an engine start error: the messages are the engine's.
fn start_error(error: &EngineStartError) -> StartError {
    let mut mapped = StartError::new("Starting the engine", [error.to_string()]);
    mapped.device = matches!(error, EngineStartError::Driver(_) | EngineStartError::Engine(_));
    mapped
}

/// Starts the engine of `settings` and waits for it. The CUDA library is checked first, so a missing library reports
/// the driver message before the artifact is read.
pub fn start_engine(settings: &Settings) -> Result<Started, StartError> {
    start_engine_with_images(settings, None)
}

/// [`start_engine`] with prebuilt kernel `images` for a dense engine, which loads them instead of compiling its
/// kernels. Only the test build of the binary passes some (the `test-kernel-images` feature).
pub fn start_engine_with_images(settings: &Settings, images: Option<KernelImages>) -> Result<Started, StartError> {
    let executable = current_exe().ok();
    let library = library_path(settings, executable.as_deref());
    if !library.is_file() {
        let tried: Vec<String> = library_candidates(settings, executable.as_deref())
            .iter()
            .map(|candidate| candidate.display().to_string())
            .collect();
        let missing = EngineStartError::Driver(format!("{} is not there", tried.join(" or ")));
        return Err(start_error(&missing));
    }
    let host = start_with_images(
        settings,
        &library,
        START_LIMIT,
        Some(settings.server.shutdown_timeout),
        images,
    )
    .map_err(|error| start_error(&error))?;
    Ok(started(host, settings.server.shutdown_timeout))
}

fn started(host: EngineHost, window: Duration) -> Started {
    Started {
        lattice: host.lattice().clone(),
        backend: host.backend(),
        io: host.runtime().map(|runtime| runtime.io().clone()),
        // The engine's shutdown closes the backend, then the lattice, and returns when the device memory is freed or
        // the engine says why it was kept.
        shutdown: Box::new(move |close| {
            match close {
                Close::Graceful(deadline) => host.shutdown_by(deadline, window),
                Close::Forced => host.shutdown_forced(),
            }
            .map_err(|error| error.to_string())
        }),
    }
}

#[cfg(test)]
#[path = "../tests/unit/engine.rs"]
mod tests;
