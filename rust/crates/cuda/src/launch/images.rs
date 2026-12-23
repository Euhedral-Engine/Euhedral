//! Prebuilt kernel images: a set of machine-code modules compiled ahead of time, which the loader accepts in place of
//! compiling the sources.
//!
//! A set is a manifest and the images it names, in one directory. The manifest states what the images were compiled
//! from and for: the digest of the kernel sources ([`source_digest`]), the version of the compiler and the target
//! (`sm_120`). [`KernelImages::verify`] refuses a set whose values differ from the loader's, with both values in the
//! error, and a set that lacks a module the device needs. The set is a test seam: the shipped engine compiles its
//! sources at start.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::{read, read_dir, read_to_string};
use std::io;
use std::path::{Path, PathBuf};

use thiserror::Error;

use crate::launch::catalog::{KERNELS, Module};

/// The first line of a manifest.
const HEADER: &str = "euhedral-kernel-images 1";

/// Why a set of images is not used.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ImageError {
    #[error("{path} cannot be read: {reason}")]
    Unreadable { path: PathBuf, reason: String },
    #[error("the manifest {path} is malformed: {reason}")]
    Malformed { path: PathBuf, reason: String },
    #[error(
        "the images were compiled from kernel sources with digest {set:016x}, and these sources have {sources:016x}"
    )]
    Digest { set: u64, sources: u64 },
    #[error("the images were compiled by NVRTC {}.{}, and the compiler here is {}.{}", set.0, set.1, bundled.0, bundled.1)]
    Compiler { set: (i32, i32), bundled: (i32, i32) },
    #[error("the images are for {set}, and the device is {device}")]
    Target { set: String, device: String },
    #[error("the images lack the module {module}")]
    MissingModule { module: String },
    #[error("the compiler beside the library names no version, so the images cannot be checked against it")]
    CompilerUnknown,
}

/// What a set states about its images.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageManifest {
    /// The digest of the kernel sources ([`source_digest`]).
    pub digest: u64,
    /// The version of the compiler, `(major, minor)`.
    pub compiler: (i32, i32),
    /// The target the modules were compiled for, `sm_<major><minor>`: the architecture-specific modules are compiled
    /// for the architecture-specific variant of it.
    pub target: String,
    /// The module roots (`<domain>/kernels.cu`) with the image file's name beside the manifest.
    pub modules: BTreeMap<String, String>,
}

impl ImageManifest {
    /// The text of the manifest.
    pub fn render(&self) -> String {
        let mut text = format!(
            "{HEADER}\ndigest {:016x}\ncompiler {}.{}\ntarget {}\n",
            self.digest, self.compiler.0, self.compiler.1, self.target
        );
        for (root, file) in &self.modules {
            let _ = writeln!(text, "module {root} {file}");
        }
        text
    }

    /// Parses the text of the manifest at `path`.
    pub fn parse(path: &Path, text: &str) -> Result<Self, ImageError> {
        let malformed = |reason: String| ImageError::Malformed {
            path: path.to_path_buf(),
            reason,
        };
        let mut lines = text.lines();
        if lines.next() != Some(HEADER) {
            return Err(malformed(format!("the first line is not {HEADER:?}")));
        }
        let (mut digest, mut compiler, mut target) = (None, None, None);
        let mut modules = BTreeMap::new();
        for line in lines {
            let words: Vec<&str> = line.split_whitespace().collect();
            match words.as_slice() {
                ["digest", value] => digest = u64::from_str_radix(value, 16).ok(),
                ["compiler", value] => {
                    compiler = value
                        .split_once('.')
                        .and_then(|(major, minor)| Some((major.parse().ok()?, minor.parse().ok()?)));
                }
                ["target", value] => target = Some((*value).to_owned()),
                ["module", root, file] => {
                    modules.insert((*root).to_owned(), (*file).to_owned());
                }
                _ => return Err(malformed(format!("the line {line:?} is not understood"))),
            }
        }
        Ok(Self {
            digest: digest.ok_or_else(|| malformed("no digest".to_owned()))?,
            compiler: compiler.ok_or_else(|| malformed("no compiler version".to_owned()))?,
            target: target.ok_or_else(|| malformed("no target".to_owned()))?,
            modules,
        })
    }
}

/// What the loader expects of a set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expected {
    /// The digest of the installed kernel sources.
    pub digest: u64,
    /// The version of the compiler bundled beside the library.
    pub compiler: (i32, i32),
    /// The device's target, `sm_<major><minor>`.
    pub target: String,
}

/// A set of prebuilt images.
#[derive(Clone, Debug)]
pub struct KernelImages {
    directory: PathBuf,
    manifest: ImageManifest,
}

impl KernelImages {
    /// The set whose manifest is the file `manifest`; the images are in its directory.
    #[allow(
        clippy::disallowed_methods,
        reason = "startup: the manifest of the images is read once, before any frame runs"
    )]
    pub fn read(manifest: &Path) -> Result<Self, ImageError> {
        let text = read_to_string(manifest).map_err(|error| ImageError::Unreadable {
            path: manifest.to_path_buf(),
            reason: error.to_string(),
        })?;
        Ok(Self::new(
            manifest.parent().unwrap_or_else(|| Path::new("")).to_path_buf(),
            ImageManifest::parse(manifest, &text)?,
        ))
    }

    /// The set of `manifest`, whose images are in `directory`.
    pub fn new(directory: PathBuf, manifest: ImageManifest) -> Self {
        Self { directory, manifest }
    }

    pub fn manifest(&self) -> &ImageManifest {
        &self.manifest
    }

    /// Fails unless the set was compiled from `expected`'s sources, by its compiler, for its target, and holds an image
    /// of every module in `needed`.
    pub fn verify<'a>(&self, expected: &Expected, needed: impl IntoIterator<Item = &'a str>) -> Result<(), ImageError> {
        let manifest = &self.manifest;
        if manifest.digest != expected.digest {
            return Err(ImageError::Digest {
                set: manifest.digest,
                sources: expected.digest,
            });
        }
        if manifest.compiler != expected.compiler {
            return Err(ImageError::Compiler {
                set: manifest.compiler,
                bundled: expected.compiler,
            });
        }
        if manifest.target != expected.target {
            return Err(ImageError::Target {
                set: manifest.target.clone(),
                device: expected.target.clone(),
            });
        }
        for root in needed {
            if !manifest.modules.contains_key(root) {
                return Err(ImageError::MissingModule {
                    module: root.to_owned(),
                });
            }
        }
        Ok(())
    }

    /// The bytes of the image of the module `root`.
    #[allow(
        clippy::disallowed_methods,
        reason = "startup: an image is read once, before any frame runs"
    )]
    pub fn image(&self, root: &str) -> Result<Vec<u8>, ImageError> {
        let file = self
            .manifest
            .modules
            .get(root)
            .ok_or_else(|| ImageError::MissingModule {
                module: root.to_owned(),
            })?;
        let path = self.directory.join(file);
        read(&path).map_err(|error| ImageError::Unreadable {
            path,
            reason: error.to_string(),
        })
    }
}

/// The modules of the catalog, each once, in catalog order.
pub fn modules() -> Vec<Module> {
    let mut found: Vec<Module> = Vec::new();
    for spec in &KERNELS {
        if !found.contains(&spec.module) {
            found.push(spec.module);
        }
    }
    found
}

/// `target` for the device or build of compute capability `arch`.
pub fn target_name(arch: (i32, i32)) -> String {
    format!("sm_{}", arch.0 * 10 + arch.1)
}

/// The digest of the kernel sources under `share`: FNV-1a over each `.cu` and `.cuh` file in the order of its relative
/// path (with `/`), the path and the contents each ending in a zero byte and the length. The installed tree and the
/// sources it was installed from have the same digest.
#[allow(
    clippy::disallowed_methods,
    reason = "startup: the sources are read once, before any frame runs"
)]
pub fn source_digest(share: &Path) -> Result<u64, ImageError> {
    fn walk(directory: &Path, prefix: &str, found: &mut Vec<(String, PathBuf)>) -> Result<(), ImageError> {
        let unreadable = |path: &Path, error: io::Error| ImageError::Unreadable {
            path: path.to_path_buf(),
            reason: error.to_string(),
        };
        for entry in read_dir(directory).map_err(|error| unreadable(directory, error))? {
            let path = entry.map_err(|error| unreadable(directory, error))?.path();
            let name = format!("{prefix}{}", path.file_name().unwrap_or_default().to_string_lossy());
            if path.is_dir() {
                walk(&path, &format!("{name}/"), found)?;
            } else if name.ends_with(".cu") || name.ends_with(".cuh") {
                found.push((name, path));
            }
        }
        Ok(())
    }
    let mut files = Vec::new();
    walk(share, "", &mut files)?;
    files.sort();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            hash = (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3);
        }
    };
    for (name, path) in files {
        let bytes = read(&path).map_err(|error| ImageError::Unreadable {
            path: path.clone(),
            reason: error.to_string(),
        })?;
        feed(name.as_bytes());
        feed(&[0]);
        feed(&bytes);
        feed(&[0]);
        feed(&u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_le_bytes());
    }
    Ok(hash)
}

#[cfg(test)]
#[path = "../../tests/unit/launch/images.rs"]
mod tests;
