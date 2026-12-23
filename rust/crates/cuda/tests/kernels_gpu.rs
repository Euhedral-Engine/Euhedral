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

use std::fs::create_dir_all;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use euhedral_gpu::Kernel;
use euhedral_gpu::cuda::CudaGpu;
use euhedral_graph::{LaneId, LanePool, Timeline};
use euhedral_inference_cuda::CudaLibrary;
use euhedral_inference_cuda::lanes::{LaneTable, LaneTableError, open_device, open_lane_set};
use euhedral_inference_cuda::launch::catalog::{KERNELS, MAX_ARGUMENTS, MAX_TENSOR_MAPS};
use euhedral_inference_cuda::launch::images::KernelImages;
use euhedral_inference_cuda::launch::load::{KernelSources, KernelTable, Slot, Unavailable, load};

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
    let cache = test_support::test_setting("euhedral.kernel.cache").map(|directory| {
        let cache = PathBuf::from(directory).join("kernel-module-cache");
        create_dir_all(&cache).expect("the cache directory");
        cache
    });

    // Cold: no cache.
    let sources = KernelSources::beside(&library).expect("the product directory");
    let total = Instant::now();
    let table = load(&gpu, &sources).expect("every module compiles and loads");
    let cold = total.elapsed();
    println!(
        "modules compiled and loaded without a cache: {:.0} ms in total, on the compile thread (the largest module included)",
        millis(cold)
    );
    for timing in table.timings() {
        println!("  {:<28} {:>8.1} ms", timing.module.root(), millis(timing.elapsed));
    }

    // With the module cache RustEE provides: a first load fills it, the second reads it.
    if let Some(cache) = cache {
        let cached = sources.clone().with_cache_dir(cache);
        let fill = Instant::now();
        load(&gpu, &cached).expect("the cache fills");
        let fill = fill.elapsed();
        let warm = Instant::now();
        load(&gpu, &cached).expect("the cache is read");
        println!(
            "with the module cache: first {:.0} ms (fills it), second {:.0} ms",
            millis(fill),
            millis(warm.elapsed())
        );
    } else {
        println!("with the module cache: skipped, set euhedral.kernel.cache to a directory for it");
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

/// Every kernel of the catalog as a comparison sees it: availability, name, local memory, parameters and shared limit.
fn description(table: &KernelTable) -> Vec<String> {
    table
        .iter()
        .map(|(id, slot)| match slot {
            Slot::Ready(resolved) => {
                let kernel = resolved.kernel();
                format!(
                    "{id:?} {} local {} parameters {:?} shared {:?}",
                    kernel.name(),
                    kernel.local_bytes_per_thread(),
                    kernel.parameter_sizes(),
                    kernel.max_dynamic_shared_bytes()
                )
            }
            Slot::Unavailable(reason) => format!("{id:?} unavailable: {reason}"),
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU, the native library, NVRTC and the prebuilt kernel images"]
fn the_prebuilt_images_hold_the_kernels_the_product_compiles() {
    let Some(library) = library() else { return };
    let Some(manifest) = test_support::require_property("euhedral.kernel.images") else {
        return;
    };
    let gpu = CudaGpu::open(0).expect("the device opens through RustEE");
    // The product's own path: the sources beside the library, compiled by the bundled NVRTC.
    let compiled = load(&gpu, &KernelSources::beside(&library).expect("the product directory"))
        .expect("every module compiles and loads");
    let images = KernelImages::read(Path::new(&manifest)).expect("the kernel images");
    let prebuilt = load(
        &gpu,
        &KernelSources::beside(&library)
            .expect("the product directory")
            .with_images(images),
    )
    .expect("every image loads");
    assert!(
        compiled.iter().any(|(_, slot)| matches!(slot, Slot::Ready(_))),
        "some kernel is ready"
    );
    assert_eq!(description(&prebuilt), description(&compiled));
}
