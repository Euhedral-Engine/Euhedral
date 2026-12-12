//! The errors of the engine: what stopped a startup, and why a plan was refused.

use std::io;
use std::path::Path;
use std::time::Duration;

use euhedral_inference_cuda::CudaError;
use euhedral_inference_edrl::{EdrlError, GuardError};
use euhedral_inference_model::error::PlanError;
use euhedral_inference_model::residency::accounting::AccountError;
use thiserror::Error;

/// Why the engine did not start, or stopped.
#[derive(Debug, Error)]
pub enum EngineError {
    /// The model or its artifact was refused before anything was allocated on the device.
    #[error(transparent)]
    Plan(#[from] PlanError),

    /// The device memory account refused a reservation or a release.
    #[error(transparent)]
    Account(#[from] AccountError),

    /// The artifact's bytes are malformed.
    #[error("artifact {path}: {source}")]
    Artifact {
        path: String,
        #[source]
        source: EdrlError,
    },

    /// A tensor's payload failed the format's own checks.
    #[error("tensor {name}: {reason}")]
    Payload { name: String, reason: String },

    /// The CUDA library refused a call.
    #[error(transparent)]
    Cuda(#[from] CudaError),

    /// A file could not be opened or read.
    #[error("{what}: {source}")]
    Io {
        what: String,
        #[source]
        source: io::Error,
    },

    /// The artifact could not be held against change (another engine or writer has it, or its file system takes no
    /// locks).
    #[error(transparent)]
    Guard(GuardError),

    /// The runtime could not start the lattice or one of its sources.
    #[error("{0}")]
    Runtime(String),

    /// The engine did not finish stopping within the window it was given; `left` says what was not done.
    #[error("the engine did not finish stopping within {} ms: {left}", .window.as_millis())]
    Unfinished { window: Duration, left: String },
}

/// A file the hold could not open is an I/O error naming the path, as the engine's own open of it would be; a refusal
/// of the lock or of the file's identity stays a guard error.
impl From<GuardError> for EngineError {
    fn from(error: GuardError) -> Self {
        match error {
            GuardError::Open { path, source } => Self::io(format!("opening {}", path.display()), source),
            other => Self::Guard(other),
        }
    }
}

impl EngineError {
    /// Whether nothing could be loaded: the CUDA library, its runtime libraries or the driver is missing. A start
    /// that fails this way never reached the device.
    pub fn loads_nothing(&self) -> bool {
        matches!(self, Self::Cuda(error) if error.loads_nothing())
    }

    pub(crate) fn io(what: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            what: what.into(),
            source,
        }
    }

    pub(crate) fn artifact(path: &Path, source: EdrlError) -> Self {
        Self::Artifact {
            path: path.display().to_string(),
            source,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    #[test]
    fn a_missing_library_or_driver_loads_nothing_and_another_call_failing_does_not() {
        let library = EngineError::Cuda(CudaError::LibraryMissing(PathBuf::from("x.so")));
        let runtime = EngineError::Cuda(CudaError::RuntimeMissing {
            library: PathBuf::from("x.so"),
            missing: vec![PathBuf::from("libcudart.so")],
        });
        let call = EngineError::Cuda(CudaError::Call {
            call: "cudaMalloc",
            status: 2,
        });
        assert!(library.loads_nothing());
        assert!(runtime.loads_nothing());
        assert!(!call.loads_nothing());
        assert!(!EngineError::Runtime("x".to_owned()).loads_nothing());
    }

    #[test]
    fn a_file_the_hold_could_not_open_is_an_io_error_naming_it_and_a_lock_refusal_is_not() {
        let open = GuardError::Open {
            path: PathBuf::from("gone.edrl"),
            source: io::Error::from(io::ErrorKind::NotFound),
        };
        let error = EngineError::from(open);
        assert!(matches!(&error, EngineError::Io { source, .. } if source.kind() == io::ErrorKind::NotFound));
        assert!(error.to_string().contains("gone.edrl"), "{error}");
        let held = EngineError::from(GuardError::Held {
            path: PathBuf::from("a.edrl"),
        });
        assert!(matches!(held, EngineError::Guard(GuardError::Held { .. })));
    }
}
