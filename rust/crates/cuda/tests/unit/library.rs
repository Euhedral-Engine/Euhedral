use std::fs::{self, File};

use super::*;

#[test]
fn missing_library_reports_path() {
    let path = Path::new("no-such-product").join("lib").join("libeuhedral_cuda.so");
    let error = CudaLibrary::load(&path).unwrap_err();
    assert!(matches!(error, CudaError::LibraryMissing(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("no-such-product"), "{message}");
    assert!(message.contains("libeuhedral_cuda.so"), "{message}");
}

#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: the test writes a fixture file"
)]
fn a_library_without_its_runtime_beside_it_names_what_is_missing() {
    let product = tempfile::tempdir().unwrap();
    let lib = product.path().join("lib");
    fs::create_dir(&lib).unwrap();
    let library = lib.join("libeuhedral_cuda.so");
    File::create(&library).unwrap();
    let error = CudaLibrary::load(&library).unwrap_err();
    let message = error.to_string();
    if RUNTIME.is_empty() {
        assert!(matches!(error, CudaError::Load { .. }), "{message}");
    } else {
        assert!(matches!(error, CudaError::RuntimeMissing { .. }), "{message}");
        assert!(message.contains(RUNTIME[0]), "{message}");
    }
}
