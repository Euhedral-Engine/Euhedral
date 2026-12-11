//! The retired list: every message tells the reader what to do, and a key of the file reads through its variable.

use super::*;
use crate::loader::known_keys;

#[test]
fn every_retired_message_is_removed_or_names_a_key() {
    let keys = known_keys();
    for variable in variables() {
        let message = message(variable).expect("listed variable has a message");
        let names_key = keys
            .iter()
            .any(|key| message.starts_with(&format!("renamed to {key} (")));
        assert!(message.starts_with("removed") || names_key, "{variable}: {message}");
    }
    assert!(message("EUHEDRAL_MODEL_ARTIFACT").is_none());
    assert!(message("EUHEDRAL_HOST_MEMORY_MIB").unwrap().contains("with a unit"));
}

#[test]
fn a_retired_key_reads_through_its_variable() {
    assert_eq!(
        key_message("model.tokenizer").as_deref(),
        Some("removed: the artifact carries its tokenizer")
    );
    assert_eq!(key_message("model.name"), None);
}

#[test]
fn the_idle_release_key_and_variable_are_settled() {
    let settled = Some("removed: the setting is fixed".to_owned());
    assert_eq!(key_message("host.idle-release"), settled);
    assert_eq!(message("EUHEDRAL_HOST_IDLE_RELEASE"), settled);
}
