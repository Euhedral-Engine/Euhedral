//! Per-user Flash machine code. RustEE owns the compilation key and atomic entry publication.
//! The installed headers and libraries complete that key. Check the envelope before the driver reads the image.

use std::env::var_os;
use std::fs::{DirBuilder, File, OpenOptions, canonicalize, read_to_string, symlink_metadata};
use std::io::ErrorKind;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use euhedral_gpu::cuda::{CudaGpu, CudaModule, Nvrtc};
use euhedral_gpu::{CacheKey, CompileOptions, GpuError, KeyMaterial, Module as _, ModuleCache, cache_key};

use super::{KernelSources, ModuleSet, file_digest, fnv};
use crate::library::BUILTINS;

const EXTENSION: &str = "module";
// V1 bounds the image length to 24 bits before reading the file. Larger images still run uncached.
const MAX_IMAGE: usize = (1 << 24) - 1;

pub(super) struct FlashCache {
    entries: ModuleCache,
    // Pin the checked directory even if an ancestor is renamed during a compile.
    _root: File,
    uid: u32,
}

impl FlashCache {
    pub(super) fn open(sources: &KernelSources, selection: ModuleSet) -> Option<Self> {
        let identity = namespace(sources, selection)?;
        Self::at(&user_directory()?, &identity)
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "startup: validate the user directory before reading executable code"
    )]
    fn at(base: &Path, identity: &str) -> Option<Self> {
        if !base.is_absolute() || base.components().any(|part| part == Component::ParentDir) {
            return None;
        }
        let uid = effective_uid()?;
        let parent = base.parent()?;
        if canonicalize(parent).ok()? != parent {
            return None;
        }
        // A trailing slash or "/." makes Linux follow the last symlink despite O_NOFOLLOW.
        let base = parent.join(base.file_name()?);
        create(&base)?;
        // Linux x86-64 open flags. Never follow a link or block on a substituted pipe.
        const O_DIRECTORY: i32 = 0o200000;
        const O_NOFOLLOW: i32 = 0o400000;
        let root = OpenOptions::new()
            .read(true)
            .custom_flags(O_DIRECTORY | O_NOFOLLOW)
            .open(base)
            .ok()?;
        let metadata = root.metadata().ok()?;
        if metadata.uid() != uid || metadata.mode() & 0o722 != 0o700 {
            return None;
        }
        let mut directory = PathBuf::from(format!("/proc/self/fd/{}", root.as_raw_fd()));
        for child in ["euhedral", "flash-kernels", "v1", identity] {
            directory.push(child);
            create(&directory)?;
            let metadata = symlink_metadata(&directory).ok()?;
            if !metadata.is_dir() || metadata.uid() != uid || metadata.mode() & 0o777 != 0o700 {
                return None;
            }
        }
        Some(Self {
            entries: ModuleCache::new(directory),
            _root: root,
            uid,
        })
    }

    pub(super) fn load(
        &self,
        gpu: &Arc<CudaGpu>,
        source: &str,
        options: &CompileOptions,
    ) -> Result<CudaModule, GpuError> {
        let nvrtc = Nvrtc::shared(options.compiler.as_deref())?;
        let target = if options.arch_specific {
            nvrtc.arch_specific_target_for(gpu.arch())?
        } else {
            nvrtc.target_for(gpu.arch())?
        };
        let key = cache_key(&KeyMaterial {
            source,
            options,
            target: &target.name(),
            compiler_version: nvrtc.version(),
            compiler_build: nvrtc.build(),
        });
        self.load_or_compile(
            key,
            || nvrtc.compile(source, options, target),
            |image| CudaModule::from_image(gpu, image),
        )
    }

    fn load_or_compile<T>(
        &self,
        key: CacheKey,
        compile: impl FnOnce() -> Result<Vec<u8>, GpuError>,
        mut load: impl FnMut(&[u8]) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        if let Some(entry) = self.read(key)
            && let Some((stored, image)) = entry.split_at_checked(8)
            && stored == checksum(key, image)
        {
            match load(image) {
                Err(GpuError::Load(_)) => {}
                result => return result,
            }
        }
        let image = compile()?;
        let module = load(&image)?;
        if (1..=MAX_IMAGE).contains(&image.len()) {
            let mut entry = Vec::with_capacity(8 + image.len());
            entry.extend_from_slice(&checksum(key, &image));
            entry.extend_from_slice(&image);
            let _ = self.entries.store(key, EXTENSION, &entry);
        }
        Ok(module)
    }

    fn read(&self, key: CacheKey) -> Option<Vec<u8>> {
        // The private parent protects entries even when the process umask allows group writes.
        let metadata = symlink_metadata(self.entries.path(key, EXTENSION)).ok()?;
        if !metadata.is_file()
            || metadata.uid() != self.uid
            || metadata.nlink() != 1
            || !(9..=8 + MAX_IMAGE as u64).contains(&metadata.len())
        {
            return None;
        }
        self.entries.load(key, EXTENSION)
    }
}

// Detect corruption and entries moved between keys. The private directory supplies the trust boundary.
fn checksum(key: CacheKey, image: &[u8]) -> [u8; 8] {
    fnv(fnv(key.0, &key.1.to_le_bytes()), image).to_le_bytes()
}

fn create(directory: &Path) -> Option<()> {
    match DirBuilder::new().mode(0o700).create(directory) {
        Ok(()) => Some(()),
        Err(error) if error.kind() == ErrorKind::AlreadyExists => Some(()),
        Err(_) => None,
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "startup: locate the OS user cache, independent of model settings"
)]
fn user_directory() -> Option<PathBuf> {
    var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from(var_os("HOME")?).join(".cache")))
}

#[allow(
    clippy::disallowed_methods,
    reason = "startup: check directory ownership against the effective user"
)]
fn effective_uid() -> Option<u32> {
    let status = read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("Uid:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

fn namespace(sources: &KernelSources, selection: ModuleSet) -> Option<String> {
    if !matches!(selection, ModuleSet::Flash | ModuleSet::FlashCompact)
        || sources.images.is_some()
        || sources.cache_dir.is_some()
    {
        return None;
    }
    let manifest = sources.manifest?;
    let digest = sources.digests().ok()?;
    let builtins = file_digest(&sources.compiler()?.parent()?.join(BUILTINS)).ok()?;
    Some(format!(
        "{manifest:016x}-{:016x}-{:016x}-{:016x}-{:016x}-{builtins:016x}",
        digest.sources, digest.options, digest.headers, digest.nvrtc,
    ))
}

#[cfg(test)]
#[path = "../../../tests/unit/launch/load/cache.rs"]
mod tests;
