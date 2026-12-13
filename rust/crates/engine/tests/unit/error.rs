use std::path::PathBuf;

use super::*;

#[test]
fn a_missing_library_or_driver_loads_nothing_and_another_call_failing_does_not() {
    let library = EngineError::Cuda(CudaError::LibraryMissing(PathBuf::from("x.so")));
    let runtime = EngineError::Cuda(CudaError::RuntimeMissing {
        library: PathBuf::from("x.so"),
        missing: vec![PathBuf::from("libcudart.so")],
    });
    let call = EngineError::Cuda(CudaError::Call {
        call: "cudaMalloc",
        status: 2,
    });
    assert!(library.loads_nothing());
    assert!(runtime.loads_nothing());
    assert!(!call.loads_nothing());
    assert!(!EngineError::Runtime("x".to_owned()).loads_nothing());
}

#[test]
fn a_file_the_hold_could_not_open_is_an_io_error_naming_it_and_a_lock_refusal_is_not() {
    let open = GuardError::Open {
        path: PathBuf::from("gone.edrl"),
        source: io::Error::from(io::ErrorKind::NotFound),
    };
    let error = EngineError::from(open);
    assert!(matches!(&error, EngineError::Io { source, .. } if source.kind() == io::ErrorKind::NotFound));
    assert!(error.to_string().contains("gone.edrl"), "{error}");
    let held = EngineError::from(GuardError::Held {
        path: PathBuf::from("a.edrl"),
    });
    assert!(matches!(held, EngineError::Guard(GuardError::Held { .. })));
}
