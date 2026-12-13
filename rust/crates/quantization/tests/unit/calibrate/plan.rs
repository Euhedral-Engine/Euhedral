use super::*;
use tempfile::{TempDir, tempdir};

fn model(files: &[(&str, &str)]) -> TempDir {
    let directory = tempdir().unwrap();
    for (name, text) in files {
        fs::write(directory.path().join(name), text).unwrap();
    }
    directory
}

fn identity(directory: &TempDir) -> String {
    model_identity(directory.path()).unwrap()
}

const FILES: [(&str, &str); 3] = [
    ("config.json", "{\"layers\": 64}"),
    ("model.safetensors.index.json", "{}"),
    ("model-00001.safetensors", "0123456789"),
];

#[test]
fn the_same_files_give_the_same_identity_wherever_they_are() {
    assert_eq!(identity(&model(&FILES)), identity(&model(&FILES)));
}

#[test]
fn a_changed_config_byte_a_changed_shard_size_and_an_added_or_removed_file_change_it() {
    let base = identity(&model(&FILES));
    let mut config = FILES;
    config[0].1 = "{\"layers\": 65}";
    assert_ne!(base, identity(&model(&config)), "a config byte");
    let mut shard = FILES;
    shard[2].1 = "01234567890";
    assert_ne!(base, identity(&model(&shard)), "a shard's size");
    assert_ne!(base, identity(&model(&FILES[..2])), "a removed shard");
    let mut more = FILES.to_vec();
    more.push(("model-00002.safetensors", ""));
    assert_ne!(base, identity(&model(&more)), "an added shard");
}

#[test]
fn a_shard_is_told_by_its_size_not_its_bytes() {
    let base = model(&FILES);
    let other = model(&FILES);
    fs::write(other.path().join("model-00001.safetensors"), "abcdefghij").unwrap();
    assert_eq!(identity(&base), identity(&other));
}

#[cfg(unix)]
#[test]
fn a_shard_that_cannot_be_read_still_has_an_identity() {
    use std::os::unix::fs::PermissionsExt;
    let directory = model(&FILES);
    let base = identity(&directory);
    let shard = directory.path().join("model-00001.safetensors");
    fs::set_permissions(&shard, fs::Permissions::from_mode(0o0)).unwrap();
    assert_eq!(identity(&directory), base);
}

#[test]
fn a_missing_directory_is_an_error() {
    let directory = tempdir().unwrap();
    assert!(model_identity(&directory.path().join("absent")).is_err());
}
