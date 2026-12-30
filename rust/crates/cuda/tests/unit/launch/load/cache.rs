#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures: isolated installed files and private cache directories"
)]

use std::fs::{Permissions, create_dir, create_dir_all, read, remove_file, set_permissions, write};
use std::os::unix::fs::{PermissionsExt, symlink};

use tempfile::tempdir;

use super::*;
use crate::launch::images::{ImageManifest, KernelImages};
use crate::types::Dispatch;

fn product(root: &Path) -> KernelSources {
    let share = root.join("share");
    let include = root.join("include");
    let compiler = root.join("nvrtc");
    create_dir(&share).unwrap();
    create_dir(&include).unwrap();
    create_dir_all(share.join("qwen4/compact")).unwrap();
    for file in [
        share.join("kernels.cu"),
        share.join("kernel.cuh"),
        share.join("qwen4/compact/prefill.cu"),
        share.join("qwen4/compact/decode.cu"),
        include.join("cuda.h"),
        compiler.clone(),
        root.join(BUILTINS),
    ] {
        write(file, b"original").unwrap();
    }
    KernelSources::new(share, include, Some(compiler), Dispatch::measured(70))
        .with_manifest(b"installed")
        .with_modules(ModuleSet::Flash)
}

#[test]
fn a_stale_manifest_cannot_hide_changes_to_installed_inputs() {
    let root = tempdir().unwrap();
    let sources = product(root.path());
    let original = namespace(&sources, ModuleSet::Flash).unwrap();
    assert_eq!(
        namespace(&sources, ModuleSet::FlashCompact).as_deref(),
        Some(original.as_str())
    );
    for file in [
        "share/kernels.cu",
        "share/qwen4/compact/prefill.cu",
        "share/qwen4/compact/decode.cu",
        "share/kernel.cuh",
        "include/cuda.h",
        "nvrtc",
        BUILTINS,
    ] {
        let path = root.path().join(file);
        write(&path, b"modified").unwrap();
        assert_ne!(namespace(&sources, ModuleSet::Flash).unwrap(), original, "{file}");
        assert_ne!(
            namespace(&sources, ModuleSet::FlashCompact).unwrap(),
            original,
            "{file}"
        );
        write(&path, b"original").unwrap();
        assert_eq!(namespace(&sources, ModuleSet::Flash).unwrap(), original);
    }
    remove_file(root.path().join(BUILTINS)).unwrap();
    assert!(namespace(&sources, ModuleSet::Flash).is_none());
}

#[test]
fn only_manifested_flash_compilation_without_an_explicit_cache_selects_automatic_storage() {
    let root = tempdir().unwrap();
    let mut sources = product(root.path());
    let images = KernelImages::new(
        root.path().to_owned(),
        ImageManifest {
            digests: sources.digests().unwrap(),
            compiler: (13, 1),
            target: "sm_120".to_owned(),
            modules: Default::default(),
        },
    );
    assert!(namespace(&sources, ModuleSet::Flash).is_some());
    assert_eq!(
        namespace(&sources, ModuleSet::Flash),
        namespace(&sources, ModuleSet::FlashCompact)
    );
    assert!(namespace(&sources, ModuleSet::Complete).is_none());
    assert!(namespace(&sources.clone().with_images(images), ModuleSet::Flash).is_none());
    assert!(
        namespace(
            &sources.clone().with_cache_dir(root.path().to_owned()),
            ModuleSet::Flash
        )
        .is_none()
    );
    sources.manifest = None;
    assert!(namespace(&sources, ModuleSet::Flash).is_none());
}

#[test]
fn automatic_storage_requires_a_private_tree_under_an_absolute_trusted_directory() {
    let root = tempdir().unwrap();
    let path = canonicalize(root.path()).unwrap();
    let base = path.join("cache");
    let open = |base: &Path| FlashCache::at(base, "test");
    assert!(open(Path::new("relative")).is_none());
    assert!(open(&path.join("../cache")).is_none());
    assert!(open(&base).is_some());
    let link = path.join("link");
    symlink(&base, &link).unwrap();
    assert!(open(&link).is_none());
    assert!(open(&link.join("")).is_none());
    assert!(open(&link.join(".")).is_none());
    assert!(open(&link.join("child")).is_none());
    set_permissions(&base, Permissions::from_mode(0o777)).unwrap();
    assert!(open(&base).is_none());
    set_permissions(&base, Permissions::from_mode(0o700)).unwrap();
    let child = base.join("euhedral");
    for mode in [0o755, 0o500, 0o770] {
        set_permissions(&child, Permissions::from_mode(mode)).unwrap();
        assert!(open(&base).is_none());
    }
    set_permissions(&child, Permissions::from_mode(0o700)).unwrap();
    let alternate = path.join("alternate");
    create(&alternate).unwrap();
    symlink(&child, alternate.join("euhedral")).unwrap();
    assert!(open(&alternate).is_none());
}

fn cache(root: &Path) -> FlashCache {
    FlashCache::at(&canonicalize(root).unwrap().join("cache"), "test").unwrap()
}

const KEY: CacheKey = CacheKey(17, 23);

fn build(cache: &FlashCache) {
    let loaded = cache
        .load_or_compile(
            KEY,
            || Ok(b"compiled".to_vec()),
            |image| {
                assert_eq!(image, b"compiled");
                Ok(image.len())
            },
        )
        .unwrap();
    assert_eq!(loaded, 8);
}

#[test]
fn a_second_start_reuses_only_a_whole_image_for_the_requested_key() {
    let root = tempdir().unwrap();
    build(&cache(root.path()));
    let cache = cache(root.path());
    let image = cache
        .load_or_compile(KEY, || unreachable!(), |image| Ok(image.to_vec()))
        .unwrap();
    assert_eq!(image, b"compiled");
    let path = cache.entries.path(KEY, EXTENSION);
    let good = read(&path).unwrap();
    let mut altered = good.clone();
    altered[8] ^= 1;
    let mut misplaced = good.clone();
    misplaced[..8].copy_from_slice(&checksum(CacheKey(17, 24), &image));
    for damaged in [good[..3].to_vec(), good[..10].to_vec(), altered, misplaced] {
        write(&path, damaged).unwrap();
        build(&cache);
        assert_eq!(read(&path).unwrap(), good);
    }
}

#[test]
fn an_unwritable_entry_still_returns_the_fresh_module() {
    let root = tempdir().unwrap();
    let cache = cache(root.path());
    let path = cache.entries.path(KEY, EXTENSION);
    create_dir(&path).unwrap();
    build(&cache);
    assert!(path.is_dir());
}

#[test]
fn only_a_rejected_cached_image_retries_and_a_gpu_fault_stops_startup() {
    let root = tempdir().unwrap();
    let cache = cache(root.path());
    build(&cache);
    let result = cache
        .load_or_compile(
            KEY,
            || Ok(b"fresh".to_vec()),
            |image| match image {
                b"compiled" => Err(GpuError::Load("rejected image".into())),
                b"fresh" => Ok(42),
                _ => unreachable!(),
            },
        )
        .unwrap();
    assert_eq!(result, 42);
    let result: Result<(), _> = cache.load_or_compile(
        KEY,
        || unreachable!(),
        |image| {
            assert_eq!(image, b"fresh");
            Err(GpuError::Fault {
                call: "cuModuleLoadDataEx",
                code: 700,
                name: "fault".into(),
            })
        },
    );
    assert!(matches!(result, Err(GpuError::Fault { code: 700, .. })));
}

#[test]
fn failed_compiles_and_rejected_fresh_images_publish_nothing() {
    let root = tempdir().unwrap();
    let cache = cache(root.path());
    let failed: Result<(), _> = cache.load_or_compile(
        KEY,
        || {
            Err(GpuError::Compile {
                log: "compile error".into(),
            })
        },
        |_| unreachable!(),
    );
    assert!(matches!(failed, Err(GpuError::Compile { .. })));
    let rejected: Result<(), _> =
        cache.load_or_compile(KEY, || Ok(vec![1]), |_| Err(GpuError::Load("rejected image".into())));
    assert!(matches!(rejected, Err(GpuError::Load(_))));
    assert!(!cache.entries.path(KEY, EXTENSION).exists());
}
