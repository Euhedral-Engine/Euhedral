use super::*;

#[test]
fn a_missing_directory_names_every_library() {
    if LIBRARIES.is_empty() {
        return;
    }
    let Err(CudaError::MathLibrariesMissing { missing, .. }) = MathLibraries::load(Path::new("no-such-directory"))
    else {
        panic!("an empty directory must be refused as missing libraries");
    };
    assert_eq!(missing.len(), LIBRARIES.len());
}
