//! Why a configuration, a command line or a run was refused.

use euhedral_inference_eval::rows::RowsError;
use thiserror::Error;

/// Why a configuration or a command line was refused.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ConfigError {
    #[error("{0}")]
    Invalid(String),
}

impl From<RowsError> for ConfigError {
    fn from(error: RowsError) -> Self {
        ConfigError::Invalid(error.to_string())
    }
}
