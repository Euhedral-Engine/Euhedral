//! Compiles the kernel modules ahead of time, without a device, with the options and the compiler the loader uses.
//!
//! `kernel_images compile --product <dir> --arch <major.minor> --module <root> --out <file>` writes the machine code of
//! one module of the product directory `<dir>` (an empty file for an architecture-specific module when the architecture
//! is not 12.x, which the loader does not load either). `kernel_images manifest --product <dir> --arch <major.minor>
//! --out <file> --image <root>=<file>...` writes the manifest of the images the `--image` arguments name, beside which
//! they must lie, and refuses a list that is not the catalog's modules. The loader accepts the set through
//! [`KernelSources::with_images`](euhedral_inference_cuda::launch::load::KernelSources::with_images).

#![allow(
    clippy::print_stderr,
    clippy::disallowed_methods,
    reason = "a build tool: it reports on the terminal, and reads and writes files before anything else runs"
)]

use std::collections::BTreeMap;
use std::env;
use std::fs::{create_dir_all, metadata, read_to_string, write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use euhedral_gpu::cuda::{Nvrtc, Target};
use euhedral_inference_cuda::launch::catalog::Module;
use euhedral_inference_cuda::launch::images::{ImageManifest, modules, source_digest, target_name};
use euhedral_inference_cuda::launch::load::{DEFAULT_COMPILE_STACK_BYTES, KernelSources, on_compile_stack};
use euhedral_inference_cuda::types::Dispatch;

fn main() -> ExitCode {
    let arguments: Vec<String> = env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("kernel_images: {message}");
            ExitCode::FAILURE
        }
    }
}

/// The values of the flags of `arguments`, in order, by flag.
fn flags(arguments: &[String]) -> Result<Vec<(&str, &str)>, String> {
    arguments
        .chunks(2)
        .map(|pair| match pair {
            [flag, value] if flag.starts_with("--") => Ok((flag.as_str(), value.as_str())),
            _ => Err(format!("expected a flag and its value at {pair:?}")),
        })
        .collect()
}

fn run(arguments: &[String]) -> Result<(), String> {
    let (command, rest) = arguments
        .split_first()
        .ok_or("usage: kernel_images compile|manifest ...")?;
    let flags = flags(rest)?;
    let one = |name: &str| -> Result<&str, String> {
        flags
            .iter()
            .find(|(flag, _)| *flag == name)
            .map(|(_, value)| *value)
            .ok_or_else(|| format!("{command} needs {name}"))
    };
    let product = PathBuf::from(one("--product")?);
    let arch = parse_arch(one("--arch")?)?;
    let out = PathBuf::from(one("--out")?);
    let sources = KernelSources::in_product(&product, Dispatch::measured(1));
    match command.as_str() {
        "compile" => compile(&sources, arch, parse_arch(one("--compiler")?)?, one("--module")?, &out),
        "manifest" => {
            let images: Vec<&str> = flags
                .iter()
                .filter(|(flag, _)| *flag == "--image")
                .map(|(_, value)| *value)
                .collect();
            manifest(&sources, arch, &images, &out)
        }
        other => Err(format!("unknown command {other:?}")),
    }
}

fn parse_arch(text: &str) -> Result<(i32, i32), String> {
    text.split_once('.')
        .and_then(|(major, minor)| Some((major.parse().ok()?, minor.parse().ok()?)))
        .ok_or_else(|| format!("--arch {text:?} is not <major>.<minor>"))
}

/// Compiles `root` with the NVRTC bundled in the product, which must be the `pinned` version: another one is refused
/// before it compiles anything.
fn compile(
    sources: &KernelSources,
    arch: (i32, i32),
    pinned: (i32, i32),
    root: &str,
    out: &Path,
) -> Result<(), String> {
    let module: Module = modules()
        .into_iter()
        .find(|module| module.root() == root)
        .ok_or_else(|| format!("{root} is not a module of the catalog"))?;
    let bundled = sources.compiler().ok_or("no bundled NVRTC beside the sources")?;
    let nvrtc = Nvrtc::shared(Some(bundled)).map_err(|error| error.to_string())?;
    if nvrtc.version() != pinned {
        return Err(format!(
            "the NVRTC loaded is {:?} and the pinned one is {pinned:?}",
            nvrtc.version()
        ));
    }
    if sources.compiler_version() != Some(nvrtc.version()) {
        return Err(format!(
            "the NVRTC loaded is {:?} and the bundled one is {:?}",
            nvrtc.version(),
            sources.compiler_version()
        ));
    }
    let image = if module.architecture_specific() && arch.0 != 12 {
        Vec::new()
    } else {
        let target = if module.architecture_specific() {
            nvrtc.arch_specific_target_for(arch)
        } else {
            nvrtc.target_for(arch)
        }
        .map_err(|error| error.to_string())?;
        if !matches!(target, Target::Cubin(_) | Target::CubinSpecific(_)) {
            return Err(format!(
                "the compiler gives {} for {root}, not machine code",
                target.name()
            ));
        }
        let path = sources.share().join(root);
        let text = read_to_string(&path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        let options = sources.options(module);
        on_compile_stack(DEFAULT_COMPILE_STACK_BYTES, || nvrtc.compile(&text, &options, target))
            .map_err(|error| error.to_string())?
            .map_err(|error| format!("{root} does not compile: {error}"))?
    };
    write_file(out, &image)
}

fn manifest(sources: &KernelSources, arch: (i32, i32), images: &[&str], out: &Path) -> Result<(), String> {
    let directory = out.parent().unwrap_or_else(|| Path::new(""));
    let mut files: BTreeMap<String, PathBuf> = BTreeMap::new();
    for image in images {
        let (root, file) = image
            .split_once('=')
            .ok_or_else(|| format!("--image {image:?} is not <root>=<file>"))?;
        if files.insert(root.to_owned(), PathBuf::from(file)).is_some() {
            return Err(format!("{root} is given twice"));
        }
    }
    let catalog: Vec<&str> = modules().into_iter().map(Module::root).collect();
    for root in files.keys() {
        if !catalog.contains(&root.as_str()) {
            return Err(format!("{root} is not a module of the catalog"));
        }
    }
    let mut built = BTreeMap::new();
    for root in catalog {
        let file = files
            .get(root)
            .ok_or_else(|| format!("the catalog has the module {root} and no image was given for it"))?;
        let length = metadata(file)
            .map_err(|error| format!("cannot read {}: {error}", file.display()))?
            .len();
        if length == 0 {
            continue;
        }
        if file.parent().unwrap_or_else(|| Path::new("")) != directory {
            return Err(format!("{} does not lie beside the manifest", file.display()));
        }
        let name = file
            .file_name()
            .ok_or("an image without a name")?
            .to_string_lossy()
            .into_owned();
        built.insert(root.to_owned(), name);
    }
    let manifest = ImageManifest {
        digest: source_digest(sources.share()).map_err(|error| error.to_string())?,
        compiler: sources
            .compiler_version()
            .ok_or("the bundled compiler names no version")?,
        target: target_name(arch),
        modules: built,
    };
    write_file(out, manifest.render().as_bytes())
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        create_dir_all(parent).map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
    }
    write(path, bytes).map_err(|error| format!("cannot write {}: {error}", path.display()))
}
