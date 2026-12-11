use super::*;

#[test]
fn only_a_library_that_does_not_load_loads_nothing() {
    assert!(CudaError::LibraryMissing(PathBuf::from("x.so")).loads_nothing());
    let missing = CudaError::RuntimeMissing {
        library: PathBuf::from("x.so"),
        missing: Vec::new(),
    };
    assert!(missing.loads_nothing());
    let refused = libloading::Error::DlOpenUnknown;
    let load = CudaError::Load {
        path: PathBuf::from("x.so"),
        source: refused,
    };
    assert!(load.loads_nothing());
    assert!(!check("cudaMalloc", 2).unwrap_err().loads_nothing());
    assert!(!CudaError::IncludeDirectory(PathBuf::from("i")).loads_nothing());
    assert!(!CudaError::Argument("a".to_owned()).loads_nothing());
}

#[test]
fn a_failed_call_names_the_call_and_the_status() {
    let message = check("euhedral_cuda_free", -1).unwrap_err().to_string();
    assert!(message.contains("euhedral_cuda_free"), "{message}");
    assert!(message.contains("invalid argument"), "{message}");
    assert!(
        check("euhedral_cuda_free", 2)
            .unwrap_err()
            .to_string()
            .contains("CUDA error 2")
    );
    assert!(check("euhedral_cuda_free", 0).is_ok());
}
