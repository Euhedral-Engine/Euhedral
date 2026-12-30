//! Compiling and loading the kernel modules through RustEE, and resolving every catalog kernel to a kernel handle.
//!
//! The kernel sources are the ones the native library installs unchanged beside itself, `<product>/share/euhedral_cuda`
//! (`<domain>/kernels.cu` and their headers), so the native library and this loader compile the identical files with
//! the identical compiler and options: the bundled NVRTC (`<product>/lib`), `--std=c++14`, the device's own
//! architecture as machine code (the architecture-specific variant for the modules that need it), and the include paths `<product>/cuda/include`, the source's directory and the kernel
//! root, in the native loader's order. A module is compiled once, at startup, by [`load`]; the result is a
//! [`KernelTable`] indexed like the catalog.
//!
//! RustEE opens the primary context of the device the native library bound (one driver library, one context), so a
//! handle resolved here launches in the context the native library's buffers live in.
//!

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::fs::{read, read_dir, read_to_string};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{Builder, scope};
use std::time::{Duration, Instant};

use euhedral_gpu::cuda::{CudaGpu, CudaKernel, CudaModule, Nvrtc, Target};
use euhedral_gpu::{CompileOptions, GpuError, Kernel, KernelOptions, Module as _, TensorMap, TiledMap};
use thiserror::Error;

use crate::CudaLibrary;
use crate::launch::catalog::{KERNELS, KernelId, Module, TensorMapPlan, ids};
use crate::launch::images::{
    Digests, Expected, ImageError, KernelImages, file_digest, fnv, include_digest, modules, source_digest, target_name,
};
use crate::types::Dispatch;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod cache;

/// The stack of the thread that compiles a module, in bytes unless the caller sets another: the native loader's own
/// (256 MiB), because NVRTC recurses deeply on the largest modules. The engine is to pass `kernels.compile.stack` when it loads its kernels through
/// RustEE, which it does not do yet.
pub const DEFAULT_COMPILE_STACK_BYTES: usize = 256 << 20;

/// Why a kernel cannot be launched at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Unavailable {
    /// The selected catalog excludes the module.
    ExcludedModule,
    /// The module compiles only for the architecture-specific target, which this device or the bundled compiler does not have.
    ArchitectureSpecificTarget,
    /// The device refused the dynamic shared memory the kernel's launches need; the reason.
    SharedOptInRefused(String),
    /// The module does not compile; the module's name and the compiler's log.
    Compile { module: &'static str, log: String },
    /// The module compiled and does not contain the kernel's symbol.
    SymbolMissing,
}

impl fmt::Display for Unavailable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Unavailable::ExcludedModule => "excluded by the selected kernel catalog",
            Unavailable::ArchitectureSpecificTarget => "needs the architecture-specific compile target (sm_XYa)",
            Unavailable::Compile { module, log } => {
                return write!(formatter, "module {module} does not compile: {log}");
            }
            Unavailable::SharedOptInRefused(reason) => {
                return write!(
                    formatter,
                    "the device refused the dynamic shared memory opt-in: {reason}"
                );
            }
            Unavailable::SymbolMissing => "the compiled module has no such symbol",
        })
    }
}

/// A kernel handle and what launches of it may use.
#[derive(Clone, Debug)]
pub struct Resolved {
    kernel: CudaKernel,
    gpu: Arc<CudaGpu>,
}

impl Resolved {
    pub fn kernel(&self) -> &CudaKernel {
        &self.kernel
    }

    /// Whether the kernel is loaded on the device the shared-input projection was tuned for.
    pub(super) fn is_sm120(&self) -> bool {
        self.gpu.arch() == (12, 0)
    }

    /// The size in bytes of each parameter the compiled kernel declares; `None` when the driver does not report them.
    pub fn parameter_sizes(&self) -> Option<&[u32]> {
        self.kernel.parameter_sizes()
    }

    /// Encodes a tensor map of the kernel's device.
    pub fn tensor_map(&self, description: &TiledMap) -> Result<TensorMap, GpuError> {
        TensorMap::tiled(&self.gpu, description)
    }
}

/// One catalog kernel: ready, or unavailable for a reason.
#[derive(Clone, Debug)]
pub enum Slot {
    Ready(Resolved),
    Unavailable(Unavailable),
}

/// How long one module took to compile (or fetch from the cache) and load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModuleTiming {
    pub module: Module,
    pub elapsed: Duration,
}

/// The most distinct tensor maps a thread keeps, derived from what a table can be asked for: two weight maps (codes and
/// scales) for each of up to 1024 NVFP4 linears a model holds, and one activation map for each of up to 4096 shapes
/// (row counts and scratch addresses). A slot holds the 128-byte map at the 64-byte alignment `TensorMap` has (256
/// bytes) and its key (about 130 bytes), so a thread keeps at most about 2.3 MiB.
const TENSOR_MAP_CACHE_LIMIT: usize = 2 * 1024 + 4096;

thread_local! {
    /// The maps this thread has encoded, by table and plan. Only the thread itself touches them: no lock, and a thread
    /// that has seen a map before never encodes it again.
    static ENCODED: RefCell<HashMap<(u64, TensorMapPlan), TensorMap>> = RefCell::new(HashMap::new());
}

/// Counters of the maps launches asked for and the maps encoded, by every table in the process. They exist only where
/// they are read: tests and debug builds.
#[cfg(any(test, debug_assertions))]
mod counts {
    use std::sync::atomic::{AtomicUsize, Ordering};

    pub(super) static REQUESTED: AtomicUsize = AtomicUsize::new(0);
    pub(super) static ENCODED: AtomicUsize = AtomicUsize::new(0);

    /// How many tensor maps launches have asked for and how many of those were encoded (the rest came from a thread's
    /// cache), over the process's life.
    pub fn tensor_map_counts() -> (usize, usize) {
        (REQUESTED.load(Ordering::Relaxed), ENCODED.load(Ordering::Relaxed))
    }
}

#[cfg(any(test, debug_assertions))]
pub use counts::tensor_map_counts;

/// Tables made so far, to give each its own identity in the threads' caches.
static TABLES: AtomicU64 = AtomicU64::new(0);

/// Encoded tensor maps by their plan, kept by each calling thread.
///
/// A map's bytes are a function of its description alone (the driver encodes the address without reading it), so a
/// plan that comes again to the same thread has the same bytes and is not encoded again. The key is the whole plan: a
/// different address, extent, stride, box or swizzle is a different entry.
#[derive(Debug)]
pub(crate) struct TensorMapCache {
    table: u64,
}

impl Default for TensorMapCache {
    fn default() -> Self {
        Self {
            table: TABLES.fetch_add(1, Ordering::Relaxed),
        }
    }
}

impl TensorMapCache {
    /// The map for `plan`: the thread's cached one, or the one `encode` makes (which is then kept).
    pub(crate) fn get_or_encode(
        &self,
        plan: &TensorMapPlan,
        encode: impl FnOnce(&TensorMapPlan) -> Result<TensorMap, GpuError>,
    ) -> Result<TensorMap, GpuError> {
        #[cfg(any(test, debug_assertions))]
        counts::REQUESTED.fetch_add(1, Ordering::Relaxed);
        let key = (self.table, *plan);
        if let Some(map) = ENCODED.with_borrow(|encoded| encoded.get(&key).copied()) {
            return Ok(map);
        }
        let map = encode(plan)?;
        #[cfg(any(test, debug_assertions))]
        counts::ENCODED.fetch_add(1, Ordering::Relaxed);
        ENCODED.with_borrow_mut(|encoded| {
            if encoded.len() >= TENSOR_MAP_CACHE_LIMIT {
                // A fresh map, so the memory the full one held is released.
                *encoded = HashMap::new();
            }
            encoded.insert(key, map);
        });
        Ok(map)
    }
}

/// The resolved kernels, indexed like the catalog ([`KernelId::index`]).
#[derive(Debug)]
pub struct KernelTable {
    slots: Vec<Slot>,
    pub(super) single_row_bf16: [Option<CudaKernel>; 3],
    timings: Vec<ModuleTiming>,
    architecture_target: bool,
    maps: TensorMapCache,
    dispatch: Dispatch,
}

impl KernelTable {
    /// The table's cache of encoded tensor maps.
    pub(crate) fn tensor_maps(&self) -> &TensorMapCache {
        &self.maps
    }

    /// The launch choices the planners work with.
    pub fn dispatch(&self) -> &Dispatch {
        &self.dispatch
    }

    pub fn get(&self, kernel: KernelId) -> &Slot {
        &self.slots[kernel.index()]
    }

    /// A table in which no kernel is available: a lane table that needs no compiled kernel takes it.
    #[cfg(any(test, feature = "test-oracles"))]
    pub fn all_unavailable(architecture_target: bool) -> Self {
        Self::all_unavailable_with(architecture_target, Dispatch::measured(70))
    }

    /// A table in which no kernel is available, planning with `dispatch`.
    #[cfg(any(test, feature = "test-oracles"))]
    pub(crate) fn all_unavailable_with(architecture_target: bool, dispatch: Dispatch) -> Self {
        Self {
            slots: KERNELS
                .iter()
                .map(|_| Slot::Unavailable(Unavailable::SymbolMissing))
                .collect(),
            single_row_bf16: [None, None, None],
            timings: Vec::new(),
            architecture_target,
            maps: TensorMapCache::default(),
            dispatch,
        }
    }

    /// Whether the device compiled the architecture-specific modules (the `architecture_target` the table planners take).
    pub fn architecture_target(&self) -> bool {
        self.architecture_target
    }

    /// The kernel's handle, when it is ready.
    pub fn resolved(&self, kernel: KernelId) -> Option<&Resolved> {
        match self.get(kernel) {
            Slot::Ready(resolved) => Some(resolved),
            Slot::Unavailable(_) => None,
        }
    }

    /// Every catalog kernel with its slot, in catalog order.
    pub fn iter(&self) -> impl Iterator<Item = (KernelId, &Slot)> {
        ids().zip(&self.slots)
    }

    /// The compile and load time of each module that was compiled, in the order they were compiled.
    pub fn timings(&self) -> &[ModuleTiming] {
        &self.timings
    }
}

/// Why the modules could not be loaded.
#[derive(Debug, Error)]
pub enum LoadError {
    #[error("the kernel source {path} cannot be read: {source}")]
    Source {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("the library has no product directory around it")]
    Product,
    #[error("no bundled NVRTC was found beside the library")]
    CompilerMissing,
    #[error("the NVRTC of this process is not the bundled one: {cause}")]
    CompilerNotBundled { cause: String },
    #[error("the NVRTC loaded is version {}.{} and the bundled one is {}.{}", loaded.0, loaded.1, bundled.0, bundled.1)]
    CompilerVersion { loaded: (i32, i32), bundled: (i32, i32) },
    #[error(transparent)]
    Images(#[from] ImageError),
    #[error("the compile thread failed: {0}")]
    CompileThread(String),
    #[error("the compiler targets PTX for this device, not its machine code")]
    NoMachineCode,
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// CUDA modules required by a startup path.
#[derive(Clone, Copy, Debug)]
pub enum ModuleSet {
    /// The complete catalog, subject to device architecture support.
    Complete,
    /// The dense engine skips compact Qwen4 expert modules.
    Dense,
    /// The Flash engine skips Trellis, grouped Q3/Q4/Q5, and drafter modules.
    Flash,
    /// Flash with the architecture-specific compact expert modules.
    FlashCompact,
}

/// Where the kernel sources and the compiler are.
#[derive(Clone, Debug)]
pub struct KernelSources {
    share: PathBuf,
    include: PathBuf,
    compiler: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    compile_stack: usize,
    dispatch: Dispatch,
    modules: ModuleSet,
    /// The digest of the installed tree's manifest (every source and header), which names the cache directory.
    manifest: Option<u64>,
    /// Prebuilt images that [`load`] uses in place of compiling, once it has checked them.
    images: Option<KernelImages>,
}

impl KernelSources {
    /// The sources installed beside `library`: `share/euhedral_cuda`, `cuda/include` and the bundled NVRTC in `lib` (the
    /// search order of RustEE when there is none), with no cache.
    pub fn beside(library: &CudaLibrary) -> Result<Self, LoadError> {
        let lib = library.path().parent().ok_or(LoadError::Product)?;
        let product = lib.parent().ok_or(LoadError::Product)?;
        Ok(Self::in_product(product, Dispatch::measured(library.device().sm_count)))
    }

    /// The sources of the product directory `product`: what [`KernelSources::beside`] finds from the library in it.
    pub fn in_product(product: &Path, dispatch: Dispatch) -> Self {
        Self {
            share: product.join("share").join("euhedral_cuda"),
            include: product.join("cuda").join("include"),
            compiler: bundled_compiler(&product.join("lib")),
            cache_dir: None,
            compile_stack: DEFAULT_COMPILE_STACK_BYTES,
            dispatch,
            modules: ModuleSet::Complete,
            manifest: manifest_digest(product),
            images: None,
        }
    }

    /// Sources at explicit places.
    pub fn new(share: PathBuf, include: PathBuf, compiler: Option<PathBuf>, dispatch: Dispatch) -> Self {
        let manifest = share.parent().and_then(Path::parent).and_then(manifest_digest);
        Self {
            share,
            include,
            compiler,
            cache_dir: None,
            compile_stack: DEFAULT_COMPILE_STACK_BYTES,
            dispatch,
            modules: ModuleSet::Complete,
            manifest,
            images: None,
        }
    }

    /// Selects the source modules required by the calling engine. Prebuilt images use the complete catalog.
    #[must_use]
    pub fn with_modules(mut self, modules: ModuleSet) -> Self {
        self.modules = modules;
        self
    }

    /// Loads `images` in place of compiling the sources: [`load`] refuses them unless they were compiled from these
    /// sources, by the compiler bundled here, for the device's target, and hold every module the device can run. A test
    /// seam; the engine compiles its sources at start.
    #[must_use]
    pub fn with_images(mut self, images: KernelImages) -> Self {
        self.images = Some(images);
        self
    }

    /// The prebuilt images that will be loaded, when there are some.
    pub fn images(&self) -> Option<&KernelImages> {
        self.images.as_ref()
    }

    /// The `(major, minor)` version of the bundled compiler, which its builtins library's file name carries.
    pub fn compiler_version(&self) -> Option<(i32, i32)> {
        bundled_version(self.compiler()?)
    }

    /// The directory of the kernel sources (`share/euhedral_cuda`).
    pub fn share(&self) -> &Path {
        &self.share
    }

    /// The stack of the compile thread, in bytes (the engine's `kernels.compile.stack`).
    #[must_use]
    pub fn with_compile_stack(mut self, bytes: usize) -> Self {
        self.compile_stack = bytes;
        self
    }

    /// The launch choices the table plans with (the engine's `kernels.rms-norm-decode-slices` and
    /// `kernels.fused-verify-from`, and the device's multiprocessors).
    #[must_use]
    pub fn with_dispatch(mut self, dispatch: Dispatch) -> Self {
        self.dispatch = dispatch;
        self
    }

    /// Caches compiled modules under `directory`. RustEE keys an entry by the source text, options, target and
    /// compiler but not by the headers the source includes, so the entries live in a subdirectory named by the digest of
    /// the installed tree's manifest (`files.sha256`, which lists every source and header): another tree never reads
    /// them. Without a manifest there is no cache.
    #[must_use]
    pub fn with_cache_dir(mut self, directory: PathBuf) -> Self {
        self.cache_dir = Some(directory);
        self
    }

    /// The directory the cache entries live in, when there is a cache and a manifest to name it.
    pub fn cache_path(&self) -> Option<PathBuf> {
        let directory = self.cache_dir.as_ref()?;
        Some(directory.join(format!("tree-{:016x}", self.manifest?)))
    }

    #[cfg(test)]
    fn with_manifest(mut self, manifest: &[u8]) -> Self {
        self.manifest = Some(digest(manifest));
        self
    }

    /// The CUDA header directory the modules compile against.
    pub fn include(&self) -> &Path {
        &self.include
    }

    /// The stack, in bytes, of the thread that compiles.
    pub fn compile_stack(&self) -> usize {
        self.compile_stack
    }

    /// The compiler library that will be used, when one was found beside the library.
    pub fn compiler(&self) -> Option<&Path> {
        self.compiler.as_deref()
    }

    /// The digests an image is a function of, as these sources, this header directory, these options and the bundled
    /// compiler library have them: what a set of prebuilt images states and the loader checks.
    pub fn digests(&self) -> Result<Digests, ImageError> {
        let compiler = self.compiler.as_deref().ok_or(ImageError::CompilerUnknown)?;
        Ok(Digests {
            sources: source_digest(&self.share)?,
            options: self.options_digest(),
            headers: include_digest(&self.include)?,
            nvrtc: file_digest(compiler)?,
        })
    }

    /// The digest of the options of every module of the catalog: the flags, the names of the headers, whether the
    /// target is architecture-specific, and the include directories as places in the tree (the header directory, the
    /// module's own directory, the root), not as paths, so that two copies of one product agree.
    pub fn options_digest(&self) -> u64 {
        let place = |path: &Path| match path.strip_prefix(&self.share) {
            Ok(inside) => format!("share/{}", inside.display()),
            Err(_) if path == self.include => "include".to_owned(),
            Err(_) => path.display().to_string(),
        };
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut feed = |text: &str| {
            hash = fnv(fnv(hash, text.as_bytes()), &[0]);
        };
        for module in modules() {
            let options = self.options(module);
            feed(&options.name);
            feed(if options.arch_specific { "arch" } else { "generic" });
            for flag in &options.options {
                feed(flag);
            }
            feed("|");
            for header in &options.headers {
                feed(&format!("{header:?}"));
            }
            feed("|");
            for path in &options.include_paths {
                feed(&place(path));
            }
            feed("||");
        }
        hash
    }

    /// The options a module is compiled with: the one definition the loader and the tool that builds the images share.
    pub fn options(&self, module: Module) -> CompileOptions {
        let root = module.root();
        // The order of the native loader: the CUDA headers, the source's directory, the kernel root.
        let domain = root.rsplit_once('/').map_or("", |(directory, _)| directory);
        CompileOptions {
            name: root.to_owned(),
            options: vec!["--std=c++14".to_owned()],
            include_paths: vec![self.include.clone(), self.share.join(domain), self.share.clone()],
            headers: Vec::new(),
            cache_dir: self.cache_path(),
            compiler: self.compiler.clone(),
            arch_specific: module.architecture_specific(),
        }
    }
}

/// FNV-1a over `bytes`: stable across runs and toolchains, which a cache directory name needs.
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
    })
}

#[allow(
    clippy::disallowed_methods,
    reason = "startup: the manifest of the installed tree is read once, before any frame runs"
)]
fn manifest_digest(product: &Path) -> Option<u64> {
    read(product.join("files.sha256")).ok().map(|bytes| digest(&bytes))
}

/// The NVRTC library file in `lib` (not its builtins library), if there is one.
#[allow(
    clippy::disallowed_methods,
    reason = "startup: finding the bundled compiler lists a directory once, before any frame runs"
)]
fn bundled_compiler(lib: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = read_dir(lib)
        .ok()?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(platform::is_compiler_file)
        })
        .collect();
    found.sort();
    found.pop()
}

/// What compiling one module gave.
enum Compiled {
    Module(CudaModule),
    Unavailable(Unavailable),
}

/// The `major.minor` the bundled builtins library's file name carries.
#[allow(
    clippy::disallowed_methods,
    reason = "startup: the bundled compiler's version is read from a directory listing once, before any frame runs"
)]
fn bundled_version(compiler: &Path) -> Option<(i32, i32)> {
    read_dir(compiler.parent()?).ok()?.find_map(|entry| {
        let name = entry.ok()?.file_name().into_string().ok()?;
        platform::builtins_version(&name)
    })
}

/// The names of the bundled NVRTC files: the one place that knows a platform's library file names.
mod platform {
    /// Whether `name` is the NVRTC library (not its builtins library): `libnvrtc.so.13.1`.
    #[cfg(not(windows))]
    pub(super) fn is_compiler_file(name: &str) -> bool {
        name.starts_with("libnvrtc.so")
    }

    /// The `major.minor` of a builtins library file name: `libnvrtc-builtins.so.13.1`.
    #[cfg(not(windows))]
    pub(super) fn builtins_version(name: &str) -> Option<(i32, i32)> {
        let version = name.strip_prefix("libnvrtc-builtins.so.")?;
        let mut parts = version.split('.');
        Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
    }

    /// Whether `name` is the NVRTC library (not its builtins library): `nvrtc64_130_0.dll`.
    #[cfg(windows)]
    pub(super) fn is_compiler_file(name: &str) -> bool {
        name.starts_with("nvrtc64_") && name.ends_with(".dll")
    }

    /// The `major.minor` of a builtins library file name, digits of `major * 10 + minor`: `nvrtc-builtins64_131.dll`.
    #[cfg(windows)]
    pub(super) fn builtins_version(name: &str) -> Option<(i32, i32)> {
        let digits = name.strip_prefix("nvrtc-builtins64_")?.strip_suffix(".dll")?;
        let number: i32 = digits.parse().ok()?;
        Some((number / 10, number % 10))
    }
}

/// Compiles every module the catalog names, loads it, and resolves every catalog
/// kernel. A module that does not compile makes only its own kernels unavailable. Blocking: it is a startup call
/// (compiling reads files and runs NVRTC), and the compiling runs on a thread of its own with the stack
/// [`KernelSources::with_compile_stack`] gives it.
pub fn load(gpu: &Arc<CudaGpu>, sources: &KernelSources) -> Result<KernelTable, LoadError> {
    // The bundled compiler, and no other: the native library compiles with it, and the two must agree.
    let bundled = sources.compiler().ok_or(LoadError::CompilerMissing)?;
    if let Some(images) = &sources.images {
        return load_images(gpu, sources, images, bundled);
    }
    let nvrtc = Nvrtc::shared(Some(bundled)).map_err(|error| match error {
        GpuError::Invalid(cause) => LoadError::CompilerNotBundled { cause },
        other => LoadError::Gpu(other),
    })?;
    if let Some(version) = bundled_version(bundled)
        && version != nvrtc.version()
    {
        return Err(LoadError::CompilerVersion {
            loaded: nvrtc.version(),
            bundled: version,
        });
    }
    // The compiler must produce machine code for this device; PTX would be compiled again by the driver, and the
    // native library never uses it.
    if !matches!(nvrtc.target_for(gpu.arch())?, Target::Cubin(_)) {
        return Err(LoadError::NoMachineCode);
    }
    // The architecture-specific modules need a compute capability 12.x device (block-scaled FP4 `mma.sync`) and a compiler
    // that lists its `sm_XYa` target; without either only those modules are unavailable, as in the native loader.
    let architecture_target = gpu.arch().0 == 12 && nvrtc.arch_specific_target_for(gpu.arch()).is_ok();
    let (modules, timings) = compile_all(gpu, sources, architecture_target, sources.modules, None)?;
    resolve(gpu, sources, modules, timings, architecture_target)
}

/// [`load`] with prebuilt images: the compiler is not run, and it need not load; the bundled one names the version the
/// images must have been compiled by.
fn load_images(
    gpu: &Arc<CudaGpu>,
    sources: &KernelSources,
    images: &KernelImages,
    bundled: &Path,
) -> Result<KernelTable, LoadError> {
    let architecture_target = gpu.arch().0 == 12;
    let expected = Expected {
        digests: sources.digests()?,
        compiler: bundled_version(bundled).ok_or(ImageError::CompilerUnknown)?,
        target: target_name(gpu.arch()),
    };
    let selection = verify_image_modules(images, &expected, architecture_target)?;
    let (modules, timings) = compile_all(gpu, sources, architecture_target, selection, Some(images))?;
    resolve(gpu, sources, modules, timings, architecture_target)
}

fn verify_image_modules(
    images: &KernelImages,
    expected: &Expected,
    architecture_target: bool,
) -> Result<ModuleSet, ImageError> {
    let selection = ModuleSet::Complete;
    let needed = modules()
        .into_iter()
        .filter(|module| module_gate(*module, selection, architecture_target).is_none());
    images.verify(expected, needed.map(Module::root))?;
    Ok(selection)
}

/// The table of the catalog's kernels in `modules`.
fn resolve(
    gpu: &Arc<CudaGpu>,
    sources: &KernelSources,
    modules: Vec<(Module, Compiled)>,
    timings: Vec<ModuleTiming>,
    architecture_target: bool,
) -> Result<KernelTable, LoadError> {
    let mut single_row_bf16 = [None, None, None];
    if gpu.arch() == (12, 0)
        && architecture_target
        && matches!(sources.modules, ModuleSet::Flash | ModuleSet::FlashCompact)
        && let Some((_, Compiled::Module(module))) = modules.iter().find(|(id, _)| *id == Module::Qwen4)
    {
        for (slot, symbol) in single_row_bf16
            .iter_mut()
            .zip(super::flash_ops::SINGLE_ROW_BF16_SYMBOLS)
        {
            match module.kernel_with(
                symbol,
                KernelOptions {
                    max_dynamic_shared_bytes: 0,
                },
            ) {
                Ok(kernel) => *slot = Some(kernel),
                Err(GpuError::NotFound(_)) => {}
                Err(error) => return Err(LoadError::Gpu(error)),
            }
        }
    }
    let mut slots = Vec::with_capacity(KERNELS.len());
    for spec in &KERNELS {
        let compiled = modules
            .iter()
            .find(|(module, _)| *module == spec.module)
            .map(|(_, compiled)| compiled);
        let slot = match compiled {
            // RustEE raises the driver's dynamic shared maximum to the catalog's figure, which the plans' launches need
            // (0 leaves the default).
            Some(Compiled::Module(module)) => match module.kernel_with(
                spec.name,
                KernelOptions {
                    max_dynamic_shared_bytes: spec.shared_opt_in_bytes,
                },
            ) {
                Ok(kernel) => {
                    debug_assert_eq!(kernel.name(), spec.name);
                    Slot::Ready(Resolved {
                        kernel,
                        gpu: Arc::clone(gpu),
                    })
                }
                Err(error) => Slot::Unavailable(lookup_failure(error)?),
            },
            Some(Compiled::Unavailable(reason)) => Slot::Unavailable(reason.clone()),
            None => Slot::Unavailable(Unavailable::SymbolMissing),
        };
        slots.push(slot);
    }
    Ok(KernelTable {
        slots,
        single_row_bf16,
        timings,
        architecture_target,
        maps: TensorMapCache::default(),
        dispatch: sources.dispatch,
    })
}

/// What a failed kernel lookup means: a missing symbol or a refused shared-memory opt-in make that kernel unavailable (the
/// native library makes only that family unavailable); anything else, a device fault included, fails the load.
fn lookup_failure(error: GpuError) -> Result<Unavailable, LoadError> {
    match error {
        GpuError::NotFound(_) => Ok(Unavailable::SymbolMissing),
        GpuError::Invalid(reason) => Ok(Unavailable::SharedOptInRefused(reason)),
        other => Err(LoadError::Gpu(other)),
    }
}

/// Why this engine cannot use the module on this device.
fn module_gate(module: Module, modules: ModuleSet, architecture_target: bool) -> Option<Unavailable> {
    if matches!(modules, ModuleSet::Flash | ModuleSet::FlashCompact)
        && matches!(
            module,
            Module::Trellis | Module::TrellisFp8 | Module::Q3 | Module::Q45 | Module::Q3Mx | Module::Dflash
        )
    {
        return Some(Unavailable::ExcludedModule);
    }
    if matches!(modules, ModuleSet::Dense | ModuleSet::Flash)
        && matches!(module, Module::Qwen4CompactPrefill | Module::Qwen4CompactDecode)
    {
        return Some(Unavailable::ExcludedModule);
    }
    (module.architecture_specific() && !architecture_target).then_some(Unavailable::ArchitectureSpecificTarget)
}

type Compilations = (Vec<(Module, Compiled)>, Vec<ModuleTiming>);

/// Compiles each distinct module, in first-appearance order, on a thread with the configured stack.
fn compile_all(
    gpu: &Arc<CudaGpu>,
    sources: &KernelSources,
    architecture_target: bool,
    selection: ModuleSet,
    images: Option<&KernelImages>,
) -> Result<Compilations, LoadError> {
    on_compile_stack(sources.compile_stack, || -> Result<Compilations, LoadError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let cache = cache::FlashCache::open(sources, selection);
        let load_source = |text: &str, options: &CompileOptions| {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if let Some(cache) = &cache {
                return cache.load(gpu, text, options);
            }
            CudaModule::from_source(gpu, text, options)
        };
        let mut modules: Vec<(Module, Compiled)> = Vec::new();
        let mut timings = Vec::new();
        for spec in &KERNELS {
            if modules.iter().any(|(module, _)| *module == spec.module) {
                continue;
            }
            let started = Instant::now();
            let compiled = compile(
                gpu,
                sources,
                spec.module,
                selection,
                architecture_target,
                images,
                load_source,
            )?;
            if matches!(compiled, Compiled::Module(_)) {
                timings.push(ModuleTiming {
                    module: spec.module,
                    elapsed: started.elapsed(),
                });
            }
            modules.push((spec.module, compiled));
        }
        Ok((modules, timings))
    })?
}

/// Runs `work` on a thread of its own with a stack of `stack` bytes and waits for it: NVRTC recurses deeply on the
/// largest sources, which the caller's thread may not have the stack for. Blocking: it is a startup call, made
/// before any frame runs.
#[allow(
    clippy::disallowed_methods,
    reason = "startup: NVRTC needs a deep stack the caller's thread may not have, and loading waits for the compile by nature"
)]
pub fn on_compile_stack<T: Send>(stack: usize, work: impl FnOnce() -> T + Send) -> Result<T, LoadError> {
    scope(|scope| {
        let worker = Builder::new()
            .name("kernel-compile".to_owned())
            .stack_size(stack)
            .spawn_scoped(scope, work)
            .map_err(|error| LoadError::CompileThread(error.to_string()))?;
        worker.join().map_err(|payload| {
            let what = payload
                .downcast_ref::<&str>()
                .map(ToString::to_string)
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic".to_owned());
            LoadError::CompileThread(what)
        })
    })
}

/// The module compiled and loaded, or why it is unavailable. Only a source that does not compile is unavailable; every
/// other failure (an unreadable file, a driver error) fails the load.
#[allow(
    clippy::disallowed_methods,
    reason = "startup: the kernel source is read once, before any frame runs"
)]
fn compile(
    gpu: &Arc<CudaGpu>,
    sources: &KernelSources,
    module: Module,
    selection: ModuleSet,
    architecture_target: bool,
    images: Option<&KernelImages>,
    load_source: impl FnOnce(&str, &CompileOptions) -> Result<CudaModule, GpuError>,
) -> Result<Compiled, LoadError> {
    if let Some(reason) = module_gate(module, selection, architecture_target) {
        return Ok(Compiled::Unavailable(reason));
    }
    if let Some(images) = images {
        let image = images.image(module.root())?;
        return Ok(Compiled::Module(CudaModule::from_image(gpu, &image)?));
    }
    let path = sources.share.join(module.root());
    let text = read_to_string(&path).map_err(|source| LoadError::Source { path, source })?;
    match load_source(&text, &sources.options(module)) {
        Ok(compiled) => Ok(Compiled::Module(compiled)),
        Err(GpuError::Compile { log }) => Ok(Compiled::Unavailable(Unavailable::Compile {
            module: module.root(),
            log,
        })),
        Err(other) => Err(LoadError::Gpu(other)),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/launch/load.rs"]
mod tests;
