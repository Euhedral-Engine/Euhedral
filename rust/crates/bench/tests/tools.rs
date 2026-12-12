//! The host runtime that reads a score run's references: it takes the run's settings file.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "a test file: it writes its settings file before anything runs"
)]

use std::fs;
use std::path::Path;
use std::time::Duration;

use euhedral_inference_bench::tools::reading_host;

/// The host that reads the references is configured by `--config`: its graceful close waits the file's shutdown
/// timeout, not the default's. A run without a file takes the defaults.
#[test]
fn the_reading_host_takes_the_configured_shutdown_timeout() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("settings.yaml");
    fs::write(
        &config,
        "model:\n  artifact: model.edrl\n  name: model\nserver:\n  shutdown-timeout: 7s\n",
    )
    .unwrap();
    let configured = reading_host(Path::new("model.edrl"), Some(&config)).unwrap();
    assert_eq!(configured.timeout(), Duration::from_secs(7));
    let default = reading_host(Path::new("model.edrl"), None).unwrap();
    assert_ne!(default.timeout(), Duration::from_secs(7));
}
