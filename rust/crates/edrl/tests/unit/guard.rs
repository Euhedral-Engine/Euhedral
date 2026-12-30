//! The guard holds an artifact for an engine and refuses a writer while it does; a claim refuses an engine in turn.

use std::fs;

use super::*;

fn artifact() -> (tempfile::TempDir, PathBuf) {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("model.edrl");
    fs::write(&path, b"bytes").unwrap();
    (directory, path)
}

#[test]
fn a_held_file_refuses_a_writer_and_names_the_path() {
    let (_directory, path) = artifact();
    let _guard = ArtifactGuard::hold(&path).unwrap();
    let refusal = WriteClaim::take(&path).unwrap_err();
    assert!(matches!(refusal, GuardError::Held { .. }));
    assert!(refusal.to_string().contains(&path.display().to_string()));
}

#[test]
fn a_released_file_admits_a_writer() {
    let (_directory, path) = artifact();
    drop(ArtifactGuard::hold(&path).unwrap());
    WriteClaim::take(&path).unwrap();
}

#[test]
fn two_engines_hold_one_file_together() {
    let (_directory, path) = artifact();
    let first = ArtifactGuard::hold(&path).unwrap();
    let second = ArtifactGuard::hold(&path).unwrap();
    drop(first);
    assert!(WriteClaim::take(&path).is_err(), "the second still holds the file");
    drop(second);
    WriteClaim::take(&path).unwrap();
}

#[cfg(unix)]
#[test]
fn a_file_a_writer_has_claimed_is_not_held_by_an_engine() {
    let (_directory, path) = artifact();
    let _claim = WriteClaim::take(&path).unwrap();
    let refusal = ArtifactGuard::hold(&path).unwrap_err();
    assert!(matches!(refusal, GuardError::Held { .. }));
    assert!(refusal.to_string().contains(&path.display().to_string()));
}

#[test]
fn a_missing_file_is_not_held_and_is_claimed_trivially() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("absent.edrl");
    let refusal = ArtifactGuard::hold(&path).unwrap_err();
    assert!(
        matches!(&refusal, GuardError::Open { source, .. } if source.kind() == io::ErrorKind::NotFound),
        "{refusal}"
    );
    assert!(refusal.to_string().contains(&path.display().to_string()));
    WriteClaim::take(&path).unwrap();
}

#[cfg(unix)]
#[test]
fn a_name_renamed_over_between_the_open_and_the_lock_is_refused_by_path() {
    let (directory, path) = artifact();
    let opened = File::open(&path).unwrap();
    let original = File::open(&path).unwrap();
    // A writer replaces the file and releases its claim: the open above is of the old file.
    let replacement = directory.path().join("replacement.edrl");
    fs::write(&replacement, b"other").unwrap();
    fs::rename(&replacement, &path).unwrap();
    let refusal = ArtifactGuard::lock_opened(&path, opened).unwrap_err();
    assert!(matches!(refusal, GuardError::Replaced { .. }));
    assert!(refusal.to_string().contains(&path.display().to_string()));
    // The lock on the original file, not on the replacement, was released.
    original.try_lock().unwrap();
}

#[cfg(unix)]
#[test]
fn an_open_of_a_name_replaced_after_the_hold_is_refused_by_path() {
    let (directory, path) = artifact();
    let guard = ArtifactGuard::hold(&path).unwrap();
    let replacement = directory.path().join("replacement.edrl");
    fs::write(&replacement, b"other").unwrap();
    fs::rename(&replacement, &path).unwrap();
    let refusal = guard.admit(&File::open(&path).unwrap()).unwrap_err();
    assert!(matches!(refusal, GuardError::Replaced { .. }));
    assert!(refusal.to_string().contains(&path.display().to_string()));
}

#[test]
fn an_open_of_the_held_file_by_any_name_is_admitted() {
    let (directory, path) = artifact();
    let guard = ArtifactGuard::hold(&path).unwrap();
    guard.admit(&File::open(&path).unwrap()).unwrap();
    // Another name of the same file (a hard link) is the same file.
    let link = directory.path().join("link.edrl");
    fs::hard_link(&path, &link).unwrap();
    guard.admit(&File::open(&link).unwrap()).unwrap();
}

#[cfg(unix)]
#[test]
fn a_claim_is_a_lock_on_a_handle_open_for_writing() {
    let (_directory, path) = artifact();
    let claim = WriteClaim::take(&path).unwrap();
    let file = claim._file.as_ref().unwrap();
    // The same length: nothing changes, and a handle open for reading only refuses it.
    file.set_len(5).unwrap();
    assert_eq!(fs::read(&path).unwrap(), b"bytes");
}

#[cfg(unix)]
#[test]
fn a_file_the_writer_cannot_write_is_still_claimed() {
    use std::os::unix::fs::PermissionsExt;

    let (_directory, path) = artifact();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).unwrap();
    // A user who may write it anyway (root) never takes the fallback.
    if OpenOptions::new().write(true).open(&path).is_ok() {
        return;
    }
    let _claim = WriteClaim::take(&path).unwrap();
    assert!(matches!(ArtifactGuard::hold(&path), Err(GuardError::Held { .. })));
}

#[test]
fn a_directory_output_is_left_unclaimed_on_every_platform() {
    let directory = tempfile::tempdir().unwrap();
    let claim = WriteClaim::take(directory.path()).unwrap();
    assert!(claim._file.is_none());
}

#[test]
fn an_open_of_a_path_no_guard_holds_is_refused_by_path() {
    let (directory, path) = artifact();
    let other = directory.path().join("other.edrl");
    fs::write(&other, b"bytes").unwrap();
    let guards = [ArtifactGuard::hold(&path).unwrap()];
    admit_held(&guards, &path, &File::open(&path).unwrap()).unwrap();
    let refusal = admit_held(&guards, &other, &File::open(&other).unwrap()).unwrap_err();
    assert!(matches!(refusal, GuardError::NotHeld { .. }));
    assert!(refusal.to_string().contains(&other.display().to_string()));
}

#[cfg(windows)]
#[test]
fn a_guard_reports_a_file_open_for_writing_as_held() {
    let (_directory, path) = artifact();
    let _writer = OpenOptions::new().write(true).open(&path).unwrap();
    assert!(matches!(ArtifactGuard::hold(&path), Err(GuardError::Held { path: held }) if held == path));
}

#[cfg(windows)]
#[test]
fn a_held_file_refuses_a_delete_a_rename_and_a_write() {
    let (directory, path) = artifact();
    let _guard = ArtifactGuard::hold(&path).unwrap();
    assert!(fs::remove_file(&path).is_err(), "delete");
    assert!(
        fs::rename(&path, directory.path().join("moved.edrl")).is_err(),
        "rename"
    );
    assert!(OpenOptions::new().write(true).open(&path).is_err(), "write");
    assert_eq!(fs::read(&path).unwrap(), b"bytes", "reads stay open");
}

#[cfg(unix)]
#[test]
fn a_writer_can_revalidate_an_alias_of_the_claimed_inode_but_not_a_replacement() {
    let (directory, path) = artifact();
    let alias = directory.path().join("alias.edrl");
    fs::hard_link(&path, &alias).unwrap();
    let claim = WriteClaim::take(&path).unwrap();
    claim.revalidate(&alias).unwrap();

    let replacement = directory.path().join("replacement.edrl");
    fs::write(&replacement, b"bytes").unwrap();
    fs::rename(replacement, &path).unwrap();
    assert!(
        claim
            .revalidate(&path)
            .unwrap_err()
            .to_string()
            .contains("output changed")
    );
    claim.revalidate(&alias).unwrap();
}

#[cfg(unix)]
#[test]
fn a_claim_reports_an_unopenable_destination_by_name_when_revalidated() {
    use std::os::unix::fs::symlink;

    let (directory, path) = artifact();
    let claim = WriteClaim::take(&path).unwrap();
    fs::rename(&path, directory.path().join("original")).unwrap();
    symlink(&path, &path).unwrap();
    assert!(matches!(claim.revalidate(&path), Err(GuardError::Open { path: refused, .. }) if refused == path));
}
