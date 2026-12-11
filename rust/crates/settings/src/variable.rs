//! The name of the environment variable that overrides a settings key.

const PREFIX: &str = "EUHEDRAL_";

/// The variable that overrides a key: `EUHEDRAL_` plus the key path upper-cased, with `.` and `-` written as `_`.
pub fn variable_name(key: &str) -> String {
    let path: String = key
        .chars()
        .map(|c| {
            if c == '.' || c == '-' {
                '_'
            } else {
                c.to_ascii_uppercase()
            }
        })
        .collect();
    format!("{PREFIX}{path}")
}
