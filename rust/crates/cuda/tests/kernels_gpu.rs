//! Device test of the kernel loader. `#[ignore]`d like the crate's other device tests:
//! `cargo test -p euhedral-inference-cuda --test kernels_gpu -- --ignored --test-threads=1 --nocapture`.
//!
//! The library comes from the `euhedral.cuda.library` property (`EUHEDRAL_TEST_CUDA_LIBRARY`); a test skips with a
//! message when it is absent, or when the bundled NVRTC is not beside it (the compiler `load`
//! requires; its directory is on `LD_LIBRARY_PATH` for the builtins library).
#![cfg(target_os = "linux")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(clippy::print_stdout, reason = "the measurements are the test's output")]

use std::fs::{read_dir, read_to_string};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use euhedral_gpu::cuda::{CudaGpu, Nvrtc};
use euhedral_graph::{LaneId, LanePool, Timeline};
use euhedral_inference_cuda::CudaLibrary;
use euhedral_inference_cuda::lanes::{LaneTable, LaneTableError, open_device, open_lane_set};
use euhedral_inference_cuda::launch::catalog::{KERNELS, MAX_ARGUMENTS, MAX_TENSOR_MAPS};
use euhedral_inference_cuda::launch::images::{KernelImages, modules};
use euhedral_inference_cuda::launch::load::{
    DEFAULT_COMPILE_STACK_BYTES, KernelSources, Slot, Unavailable, load, on_compile_stack,
};

fn library() -> Option<Arc<CudaLibrary>> {
    let path = test_support::require_property("euhedral.cuda.library")?;
    Some(CudaLibrary::load(&PathBuf::from(path)).expect("the CUDA library loads"))
}

/// The sources beside the library, with the prebuilt kernel images the build provides (`euhedral.kernel.images`) when
/// it does: a test that is not about compiling loads them instead.
fn sources(library: &CudaLibrary) -> KernelSources {
    let sources = KernelSources::beside(library).expect("the product directory");
    match test_support::test_setting("euhedral.kernel.images") {
        Some(manifest) => sources.with_images(KernelImages::read(Path::new(&manifest)).expect("the kernel images")),
        None => sources,
    }
}

/// Whether the bundled compiler `load` requires is beside the library; a test that compiles skips without it.
fn compiler_available(library: &CudaLibrary) -> bool {
    KernelSources::beside(library)
        .expect("the product directory")
        .compiler()
        .is_some()
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

#[test]
#[ignore = "needs a GPU, the native library and NVRTC"]
fn every_catalog_kernel_resolves_with_the_parameters_a_plan_passes() {
    let Some(library) = library() else { return };
    if !compiler_available(&library) {
        println!("skipped: no bundled NVRTC beside the library");
        return;
    }
    let gpu = CudaGpu::open(0).expect("the device opens through RustEE");
    let sources = sources(&library);
    let total = Instant::now();
    let table = load(&gpu, &sources).expect("every module loads");
    println!(
        "modules loaded {}: {:.0} ms in total",
        if sources.images().is_some() {
            "from prebuilt images"
        } else {
            "compiled"
        },
        millis(total.elapsed())
    );
    for timing in table.timings() {
        println!("  {:<28} {:>8.1} ms", timing.module.root(), millis(timing.elapsed));
    }

    // Every catalog kernel resolves (the architecture-specific modules on a compute capability 12.x device only, as in
    // the native loader), opted in to the dynamic shared memory its plans need, and its declared parameters are what a
    // plan can pass.
    let mut unavailable = Vec::new();
    let mut unexpected = Vec::new();
    let mut ready = 0;
    let mut failures = Vec::new();
    for (id, slot) in table.iter() {
        match slot {
            Slot::Unavailable(reason @ Unavailable::Compile { .. }) => {
                failures.push(format!("{}: {reason}", id.name()));
            }
            Slot::Unavailable(reason) => {
                unavailable.push(format!("{}: {reason}", id.name()));
                if !(matches!(reason, Unavailable::ArchitectureSpecificTarget)
                    && id.spec().architecture_specific()
                    && gpu.arch().0 != 12)
                {
                    unexpected.push(format!("{}: {reason}", id.name()));
                }
            }
            Slot::Ready(resolved) => {
                ready += 1;
                let needed = id.spec().shared_opt_in_bytes;
                match resolved.kernel().max_dynamic_shared_bytes() {
                    Some(limit) if limit >= needed => {}
                    other => failures.push(format!(
                        "{}: the plans need {needed} bytes of dynamic shared memory, the kernel's limit is {other:?}",
                        id.name()
                    )),
                }
                let Some(sizes) = resolved.parameter_sizes() else {
                    failures.push(format!("{}: the driver reports no parameter sizes", id.name()));
                    continue;
                };
                // A plan's arguments are its tensor maps (128 bytes, in front), then words of 4 or 8 bytes, at most
                // MAX_ARGUMENTS of them.
                let maps = if id.spec().tensor_map_arguments() {
                    MAX_TENSOR_MAPS
                } else {
                    0
                };
                if sizes.len() > maps + MAX_ARGUMENTS {
                    failures.push(format!(
                        "{}: {} parameters, a plan passes at most {}",
                        id.name(),
                        sizes.len(),
                        maps + MAX_ARGUMENTS
                    ));
                }
                if sizes.len() < maps || sizes[..maps].iter().any(|&size| size != 128) {
                    failures.push(format!(
                        "{}: the leading {maps} parameters are not tensor maps: {sizes:?}",
                        id.name()
                    ));
                    continue;
                }
                if let Some(size) = sizes[maps..].iter().find(|&&size| size != 4 && size != 8) {
                    failures.push(format!(
                        "{}: a parameter of {size} bytes, a plan passes 4 or 8",
                        id.name()
                    ));
                }
            }
        }
    }
    println!("{ready} of {} catalog kernels resolved", KERNELS.len());
    println!("unavailable ({}):", unavailable.len());
    for line in &unavailable {
        println!("  {line}");
    }
    assert!(failures.is_empty(), "parameter mismatches:\n{}", failures.join("\n"));
    assert!(
        unexpected.is_empty(),
        "kernels that should resolve and do not:\n{}",
        unexpected.join("\n")
    );
    assert_eq!(ready + unavailable.len(), KERNELS.len());
    // On this machine's class of device (compute capability 12.x) nothing is unavailable.
    if gpu.arch().0 == 12 {
        assert_eq!(ready, KERNELS.len());
    }
}

#[test]
#[ignore = "needs a GPU, the native library and NVRTC"]
fn a_lane_table_refuses_one_queue_held_as_two_lanes() {
    let Some(library) = library() else { return };
    if !compiler_available(&library) {
        println!("skipped: no bundled NVRTC beside the library");
        return;
    }
    let gpu = open_device(&library).expect("the device opens through RustEE");
    let sources = sources(&library);
    let kernels = Arc::new(load(&gpu, &sources).expect("every module compiles and loads"));
    let queue = Arc::clone(
        open_lane_set(&gpu, 1, 8, 1, 4)
            .expect("the lanes open")
            .lanes
            .pool
            .lane(LaneId(0))
            .expect("lane 0"),
    );
    let doubled = Arc::new(LanePool::typed(vec![Arc::clone(&queue), Arc::clone(&queue)]).expect("two lanes"));

    let refusal = LaneTable::new(doubled, kernels, library).expect_err("one queue is two lanes");

    assert_eq!(
        refusal,
        LaneTableError::DuplicateQueue {
            first: LaneId(0),
            second: LaneId(1),
            queue: Timeline::id(&*queue),
        }
    );
}

#[test]
#[ignore = "needs a GPU, the native library and NVRTC"]
#[allow(
    clippy::disallowed_methods,
    reason = "the test reads its own temporary cache directory"
)]
fn the_module_cache_holds_what_one_module_compiles_and_gives_it_back() {
    let Some(library) = library() else { return };
    if !compiler_available(&library) {
        println!("skipped: no bundled NVRTC beside the library");
        return;
    }
    let gpu = open_device(&library).expect("the device opens through RustEE");
    let directory = tempfile::tempdir().expect("a temporary cache directory");
    let sources = KernelSources::beside(&library)
        .expect("the product directory")
        .with_cache_dir(directory.path().to_path_buf());
    let cache = sources
        .cache_path()
        .expect("the product has a manifest that names the cache");
    // One small module, never the catalog.
    let module = modules()
        .into_iter()
        .find(|module| module.root() == "norm/kernels.cu")
        .expect("the catalog has the norm module");
    let nvrtc = Nvrtc::shared(sources.compiler()).expect("the bundled compiler loads");
    let target = nvrtc.target_for(gpu.arch()).expect("the compiler targets the device");
    let options = sources.options(module);
    let text = read_to_string(sources.share().join(module.root())).expect("the module's source");
    let compile = || {
        on_compile_stack(DEFAULT_COMPILE_STACK_BYTES, || {
            nvrtc.compile(&text, &options, target)
        })
        .expect("the compile thread starts")
        .expect("the module compiles")
    };
    let entries = || read_dir(&cache).map_or(0, Iterator::count);

    let first = compile();
    let filled = entries();
    let second = compile();

    assert!(filled > 0, "the first compile left nothing in the cache directory");
    assert_eq!(
        entries(),
        filled,
        "the second compile added entries instead of reading the cache"
    );
    assert_eq!(second, first, "the cache gave other bytes than the compile");
}
