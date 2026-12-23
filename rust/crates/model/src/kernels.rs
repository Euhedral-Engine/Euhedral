//! Where the engine's kernels come from when they run on RustEE: the sources beside the native library, compiled with
//! the settings' compile stack. The shipped engine always compiles; a test names prebuilt images with the setting
//! [`TEST_KERNEL_IMAGES`] (or the build does, for the card tests) and the engine then loads those.

use std::env;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use euhedral_inference_cuda::CudaLibrary;
use euhedral_inference_cuda::launch::images::KernelImages;
use euhedral_inference_cuda::launch::load::{KernelSources, LoadError};
use euhedral_inference_cuda::types::{Dispatch, GdnPromptRecurrence};
use euhedral_inference_settings::{Auto, KernelSettings, Settings};

/// The kernel sources installed beside `library`, to be compiled on a thread with `kernels.compile.stack` bytes of
/// stack. The caller passes them to [`load`](euhedral_inference_cuda::launch::load::load) once, at startup.
///
/// A stack the platform's address space cannot hold is asked for as the largest `usize`, and the thread that compiles
/// reports it cannot start ([`LoadError::CompileThread`]).
pub fn kernel_sources(library: &CudaLibrary, settings: &Settings) -> Result<KernelSources, LoadError> {
    let stack = usize::try_from(settings.kernels.compile.stack.bytes()).unwrap_or(usize::MAX);
    let dispatch = dispatch(library.device().sm_count, &settings.kernels);
    let sources = KernelSources::beside(library)?
        .with_compile_stack(stack)
        .with_dispatch(dispatch);
    test_images(sources)
}

/// The environment variable that names the manifest of prebuilt kernel images: a test seam. A set the loader refuses
/// fails the start with the loader's error; the shipped engine never sets it.
pub const TEST_KERNEL_IMAGES: &str = "EUHEDRAL_TEST_KERNEL_IMAGES";

/// Whether starts in this process compile even when [`TEST_KERNEL_IMAGES`] names images.
static COMPILE_ONLY: AtomicBool = AtomicBool::new(false);

/// A test seam: while `only` holds, every start in this process compiles its kernels whatever [`TEST_KERNEL_IMAGES`]
/// says, so one test can start an engine each way.
pub fn compile_kernels_only(only: bool) {
    COMPILE_ONLY.store(only, Ordering::SeqCst);
}

/// `sources` with the prebuilt images [`TEST_KERNEL_IMAGES`] names, when it names some.
fn test_images(sources: KernelSources) -> Result<KernelSources, LoadError> {
    if COMPILE_ONLY.load(Ordering::SeqCst) {
        return Ok(sources);
    }
    #[allow(
        clippy::disallowed_methods,
        reason = "a test seam read once at startup: the build names the images of a card test through the environment"
    )]
    let manifest = env::var_os(TEST_KERNEL_IMAGES).filter(|path| !path.is_empty());
    match manifest {
        Some(path) => Ok(sources.with_images(KernelImages::read(Path::new(&path))?)),
        None => Ok(sources),
    }
}

/// The launch choices of a device of `sm_count` streaming multiprocessors under `settings`: what `auto` stands for is
/// the value measured on the reference card, and the skinny NVFP4 grid follows the device.
pub fn dispatch(sm_count: u32, settings: &KernelSettings) -> Dispatch {
    let mut dispatch = Dispatch::measured(sm_count);
    if let Auto::Value(slices) = settings.rms_norm_decode_slices {
        dispatch.rms_norm_decode_slices = slices;
    }
    if let Auto::Value(table) = settings.fused_verify_from {
        dispatch.fused_verify_from = table.0;
    }
    dispatch.gdn_prompt_recurrence = match settings.prompt_recurrence() {
        euhedral_inference_settings::GdnPromptRecurrence::Rows => GdnPromptRecurrence::Rows,
        euhedral_inference_settings::GdnPromptRecurrence::Chunked => GdnPromptRecurrence::Chunked {
            warps: settings.gdn_chunked_warps.get(),
        },
    };
    dispatch
}

#[cfg(test)]
#[path = "../tests/unit/kernels.rs"]
mod tests;
