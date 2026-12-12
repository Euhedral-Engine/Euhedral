//! The exit codes of the server process.

/// The exit code when the settings cannot be used.
pub const EXIT_INVALID_SETTINGS: u8 = 2;
/// The exit code when the backend or the server did not start.
pub const EXIT_START_FAILED: u8 = 1;
/// The exit code of a stop by SIGTERM (128 plus the signal's number).
pub const EXIT_SIGTERM: u8 = 143;
/// The exit code of a stop by SIGINT (128 plus the signal's number).
pub const EXIT_SIGINT: u8 = 130;

/// The name of the signal a stop exit code stands for (128 plus its number), for the log.
pub fn signal_name(code: u8) -> String {
    match code {
        EXIT_SIGTERM => "SIGTERM".to_owned(),
        EXIT_SIGINT => "SIGINT".to_owned(),
        other => format!("signal {}", other.saturating_sub(128)),
    }
}
