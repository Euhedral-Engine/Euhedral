//! `cargo xtask native` and `cargo xtask native-verify`: the CUDA library of each product in
//! `native/native-products.json`.
//!
//! `native [--product <id>] [--force-download]` resolves the CUDA inputs of a product (the installed toolkit named by
//! `CUDA_HOME` or `CUDA_PATH` for the host's own product, otherwise the pinned redistributables downloaded into a
//! cache and unpacked under `build/cuda-dev/<id>`), checks that the headers and libraries belong together, runs
//! `zig build` in `native/` and completes the product tree under `build/native/<id>`: `lib/` (the library, the CUDA
//! runtime and NVRTC), `share/euhedral_cuda/` (the kernel sources), `cuda/include/` (the headers NVRTC compiles
//! against) and `files.sha256`. It writes no llguidance library: the Rust server links the crate.
//!
//! `native-verify [--product <id>]` checks a built tree: the kernel sources match `native/src`, the library is a
//! binary of the product's platform that imports the right runtime, the bundled runtime and headers are present and
//! `files.sha256` lists exactly the files there.
//!
//! Both take every product when `--product` is absent. The cache is `$XDG_CACHE_HOME/euhedral-cuda/<cuda version>` or,
//! without it, `xtask/cuda-cache/<cuda version>` under the Cargo target directory.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;

use crate::imports::binary_imports;
use crate::redist::{self, Download};
use crate::repository_root;

const PRODUCTS: &str = "native/native-products.json";
const HASHES: &str = "files.sha256";
const COMPONENTS: [&str; 4] = ["cudart", "nvrtc", "crt", "cccl"];
const MINIMUM_CUDA: u32 = 13010;

/// The operating system a product is built for and runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Platform {
    Linux,
    Windows,
}

impl Platform {
    /// The platform of this process, when the native products run there.
    fn host() -> Option<Self> {
        match (cfg!(target_arch = "x86_64"), cfg!(windows), cfg!(target_os = "linux")) {
            (true, true, _) => Some(Self::Windows),
            (true, _, true) => Some(Self::Linux),
            _ => None,
        }
    }
}

/// A product of the manifest.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Product {
    id: String,
    zig_target: String,
    filename: String,
    cuda_platform: String,
    host_os: Platform,
}

/// A redistributable archive: its path under the download root and its SHA-256.
#[derive(Debug, Deserialize)]
struct Component {
    path: String,
    sha256: String,
}

/// The parts of `native/native-products.json` that this command reads.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Manifest {
    cuda_version: String,
    download_root: String,
    products: Vec<Product>,
    redistributables: BTreeMap<String, BTreeMap<String, Component>>,
}

impl Manifest {
    fn load(root: &Path) -> Result<Self, String> {
        let path = root.join(PRODUCTS);
        let text = fs::read_to_string(&path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        serde_json::from_str(&text).map_err(|error| format!("cannot parse {}: {error}", path.display()))
    }

    /// The product `id`, or every product when `id` is `None`.
    fn select(&self, id: Option<&str>) -> Result<Vec<&Product>, String> {
        let Some(id) = id else {
            return Ok(self.products.iter().collect());
        };
        match self.products.iter().find(|product| product.id == id) {
            Some(product) => Ok(vec![product]),
            None => {
                let known: Vec<&str> = self.products.iter().map(|product| product.id.as_str()).collect();
                Err(format!("unknown product {id:?}: expected one of {}", known.join(", ")))
            }
        }
    }
}

/// The arguments both commands take.
#[derive(Debug, Default, PartialEq, Eq)]
struct Options {
    product: Option<String>,
    force_download: bool,
}

fn parse_options(arguments: &[&str], force_download_allowed: bool) -> Result<Options, String> {
    let mut options = Options::default();
    let mut remaining = arguments.iter();
    while let Some(&flag) = remaining.next() {
        match flag {
            "--product" => {
                let value = remaining.next().ok_or("--product needs a value")?;
                options.product = Some((*value).to_string());
            }
            "--force-download" if force_download_allowed => options.force_download = true,
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(options)
}

/// Where a product's CUDA headers and libraries come from.
#[derive(Debug, PartialEq, Eq)]
enum Source {
    /// An installed toolkit, selected by the caller.
    Toolkit,
    /// The pinned redistributables, unpacked under `build/cuda-dev/<id>`.
    Download,
}

/// The CUDA inputs of one product build.
#[derive(Debug)]
struct Inputs {
    source: Source,
    include: PathBuf,
    library: PathBuf,
    /// The directory of the driver library to link (`libcuda.so`), or of the generated import libraries on Windows.
    driver: PathBuf,
    /// The directory of the runtime libraries the product ships.
    runtime: PathBuf,
    /// Where the Windows import libraries are generated.
    imports: PathBuf,
    /// The unpack directory of a download.
    unpacked: PathBuf,
}

impl Inputs {
    /// Plans the inputs of `product`: `toolkit` is the home of an installed toolkit to use, if any.
    fn plan(root: &Path, product: &Product, toolkit: Option<&Path>) -> Self {
        let platform = product.host_os;
        let unpacked = root.join("build/cuda-dev").join(&product.id);
        let imports = root.join("build/cuda-import").join(&product.id);
        let Some(home) = toolkit else {
            return Self {
                source: Source::Download,
                include: unpacked.join("include"),
                library: unpacked.join("lib"),
                driver: if platform == Platform::Windows {
                    imports.clone()
                } else {
                    unpacked.join("lib")
                },
                runtime: unpacked.join("runtime"),
                imports,
                unpacked,
            };
        };
        let (include, library, runtime, driver) = match platform {
            Platform::Windows => (
                home.join("include"),
                home.join("lib/x64"),
                home.join("bin/x64"),
                imports.clone(),
            ),
            Platform::Linux => {
                let tree = home.join("targets/x86_64-linux");
                (
                    tree.join("include"),
                    tree.join("lib"),
                    tree.join("lib"),
                    tree.join("lib/stubs"),
                )
            }
        };
        Self {
            source: Source::Toolkit,
            include,
            library,
            driver,
            runtime,
            imports,
            unpacked,
        }
    }
}

/// The toolkit home to build `product` against: `CUDA_HOME` or `CUDA_PATH`, for the host's own product only, and not
/// when the pinned archives are forced.
fn toolkit_home(product: &Product, force_download: bool) -> Option<PathBuf> {
    choose_toolkit(
        product,
        force_download,
        Platform::host(),
        ["CUDA_HOME", "CUDA_PATH"].iter().map(env::var_os),
    )
}

/// [`toolkit_home`] over explicit inputs: `variables` holds the values of `CUDA_HOME` and `CUDA_PATH`, in that order.
fn choose_toolkit(
    product: &Product,
    force_download: bool,
    host: Option<Platform>,
    variables: impl IntoIterator<Item = Option<OsString>>,
) -> Option<PathBuf> {
    if force_download || host != Some(product.host_os) {
        return None;
    }
    variables
        .into_iter()
        .flatten()
        .find(|value| !value.is_empty())
        .map(PathBuf::from)
}

fn zig_program() -> OsString {
    env::var_os("ZIG").unwrap_or_else(|| "zig".into())
}

/// Fails unless running `program` with `probe` succeeds; `hint` says how to get the tool.
fn require_tool(program: &OsStr, probe: &str, hint: &str) -> Result<(), String> {
    match Command::new(program).arg(probe).output() {
        Ok(output) if output.status.success() => Ok(()),
        Ok(output) => Err(format!(
            "{} {probe} failed: {}; {hint}",
            program.to_string_lossy(),
            output.status
        )),
        Err(error) => Err(format!("cannot run {} ({error}); {hint}", program.to_string_lossy())),
    }
}

/// Where the downloaded archives are kept.
fn cache_directory(root: &Path, cuda_version: &str) -> PathBuf {
    match env::var_os("XDG_CACHE_HOME").filter(|value| !value.is_empty()) {
        Some(cache) => PathBuf::from(cache).join("euhedral-cuda").join(cuda_version),
        None => {
            let target = env::var_os("CARGO_TARGET_DIR").map_or_else(|| root.join("rust/target"), PathBuf::from);
            target.join("xtask/cuda-cache").join(cuda_version)
        }
    }
}

/// The value of the first `#define <macro> <digits>` of the header `include/<header>`.
fn header_version(include: &Path, header: &str, name: &str) -> Result<u32, String> {
    let path = include.join(header);
    let text = fs::read_to_string(&path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    text.lines()
        .filter_map(|line| line.trim_start().strip_prefix('#'))
        .filter_map(|line| line.trim_start().strip_prefix("define"))
        .filter(|rest| rest.starts_with(char::is_whitespace))
        .filter_map(|rest| {
            let mut words = rest.split_whitespace();
            let (macro_name, value) = (words.next()?, words.next()?);
            let digits: String = value.chars().take_while(char::is_ascii_digit).collect();
            (macro_name == name).then(|| digits.parse().ok()).flatten()
        })
        .next()
        .ok_or_else(|| format!("{} defines no numeric {name}", path.display()))
}

/// Fails unless the headers and the libraries are one CUDA 13.1 or later toolkit's: both header versions agree and are
/// at least 13.1, the headers sit beside the libraries' directory, and `nvrtc.h` is there.
fn check_coherent(include: &Path, library: &Path, platform: Platform) -> Result<(), String> {
    let runtime = header_version(include, "cuda_runtime_api.h", "CUDART_VERSION")?;
    let driver = header_version(include, "cuda.h", "CUDA_VERSION")?;
    if runtime < MINIMUM_CUDA || driver < MINIMUM_CUDA {
        return Err(format!(
            "CUDA headers in {} are older than {MINIMUM_CUDA}: CUDART_VERSION {runtime} (cuda_runtime_api.h), CUDA_VERSION {driver} (cuda.h)",
            include.display()
        ));
    }
    if runtime / 10 != driver / 10 {
        return Err(format!(
            "CUDA headers in {} disagree: CUDART_VERSION {runtime} (cuda_runtime_api.h) against CUDA_VERSION {driver} (cuda.h)",
            include.display()
        ));
    }
    let canonical = |path: &Path| {
        path.canonicalize()
            .map_err(|error| format!("cannot resolve {}: {error}", path.display()))
    };
    let library = canonical(library)?;
    let library_root =
        if platform == Platform::Windows && library.file_name().is_some_and(|name| name.eq_ignore_ascii_case("x64")) {
            library.parent().and_then(Path::parent)
        } else {
            library.parent()
        };
    if canonical(include)?.parent() != library_root {
        return Err(format!(
            "CUDA headers {} and libraries {} are not from one toolkit root",
            include.display(),
            library.display()
        ));
    }
    let nvrtc = include.join("nvrtc.h");
    if nvrtc.is_file() {
        Ok(())
    } else {
        Err(format!("missing {}", nvrtc.display()))
    }
}

/// Fails unless every file the build links is present and the headers are coherent with the libraries.
fn check_inputs(inputs: &Inputs, platform: Platform) -> Result<(), String> {
    check_coherent(&inputs.include, &inputs.library, platform)?;
    let required: Vec<PathBuf> = match platform {
        Platform::Windows => vec![
            inputs.library.join("cudart.lib"),
            inputs.library.join("nvrtc.lib"),
            inputs.driver.join("nvcuda.lib"),
            inputs.imports.join("cudart.lib"),
        ],
        Platform::Linux => vec![
            inputs.library.join("libcudart.so"),
            inputs.library.join("libnvrtc.so"),
            inputs.driver.join("libcuda.so"),
        ],
    };
    match required.iter().find(|path| !path.is_file()) {
        None => Ok(()),
        Some(missing) => {
            let hint = match inputs.source {
                Source::Toolkit => {
                    "the toolkit named by CUDA_HOME or CUDA_PATH lacks it; unset it or pass --force-download"
                }
                Source::Download => "the downloaded redistributables lack it",
            };
            Err(format!("CUDA 13.1+ input {} is missing: {hint}", missing.display()))
        }
    }
}

/// Downloads the pinned archives of `product` and unpacks them into the layout of [`redist`].
fn prepare_download(
    manifest: &Manifest,
    product: &Product,
    inputs: &Inputs,
    cache: &Path,
    download: Download,
) -> Result<(), String> {
    let components = manifest
        .redistributables
        .get(&product.cuda_platform)
        .ok_or_else(|| format!("{PRODUCTS} lists no redistributables for {}", product.cuda_platform))?;
    if inputs.unpacked.exists() {
        fs::remove_dir_all(&inputs.unpacked)
            .map_err(|error| format!("cannot clear {}: {error}", inputs.unpacked.display()))?;
    }
    // Later archives overwrite earlier ones, so the order is part of the layout.
    for name in COMPONENTS {
        let component = components
            .get(name)
            .ok_or_else(|| format!("{PRODUCTS} lists no {name} for {}", product.cuda_platform))?;
        println!("native: {} {name}", product.id);
        let archive = redist::fetch(
            cache,
            &manifest.download_root,
            &component.path,
            &component.sha256,
            download,
        )?;
        redist::unpack(&archive, &inputs.unpacked, product.host_os, &manifest.cuda_version)?;
    }
    if product.host_os == Platform::Linux {
        redist::link_linux_runtime(&inputs.unpacked, &manifest.cuda_version)?;
    }
    Ok(())
}

/// The Zig program and, when a build system owns the writable places, the directory its caches go to.
#[derive(Clone, Copy)]
struct Zig<'a> {
    program: &'a OsStr,
    cache: Option<&'a Path>,
}

/// Runs `zig <arguments>` in `directory`.
fn run_zig(zig: Zig, directory: &Path, arguments: &[OsString]) -> Result<(), String> {
    let mut command = Command::new(zig.program);
    if let Some(cache) = zig.cache {
        command
            .env("ZIG_GLOBAL_CACHE_DIR", cache.join("global"))
            .env("ZIG_LOCAL_CACHE_DIR", cache.join("local"));
    }
    let status = command
        .current_dir(directory)
        .args(arguments)
        .status()
        .map_err(|error| {
            format!(
                "cannot run {} ({error}); install Zig with `mise install` or set ZIG",
                zig.program.to_string_lossy()
            )
        })?;
    if status.success() {
        Ok(())
    } else {
        let command = arguments
            .first()
            .map(|argument| argument.to_string_lossy().into_owned())
            .unwrap_or_default();
        Err(format!("zig {command} failed: {status}"))
    }
}

/// Generates the Windows import libraries of the driver and the runtime with `zig dlltool`.
fn generate_import_libraries(root: &Path, zig: Zig, imports: &Path) -> Result<(), String> {
    fs::create_dir_all(imports).map_err(|error| format!("cannot create {}: {error}", imports.display()))?;
    for stem in ["nvcuda", "cudart"] {
        let definition = root.join(format!("native/{stem}.def"));
        let arguments: Vec<OsString> = vec![
            "dlltool".into(),
            "-m".into(),
            "i386:x86-64".into(),
            "-d".into(),
            definition.into(),
            "-l".into(),
            imports.join(format!("{stem}.lib")).into(),
        ];
        run_zig(zig, root, &arguments).map_err(|error| format!("generating the {stem} import library: {error}"))?;
    }
    Ok(())
}

/// Builds `product` into `prefix` from `inputs`, which `check_inputs` has accepted; the sources are those of the
/// repository at `root`.
fn build_product(
    root: &Path,
    prefix: &Path,
    manifest: &Manifest,
    product: &Product,
    inputs: &Inputs,
    zig: Zig,
) -> Result<(), String> {
    // Zig installs but never removes: clear the trees it owns so that a deleted source leaves no stale copy.
    for stale in ["share/euhedral_cuda", "cuda"] {
        let path = prefix.join(stale);
        if path.exists() {
            fs::remove_dir_all(&path).map_err(|error| format!("cannot clear {}: {error}", path.display()))?;
        }
    }
    let arguments: Vec<OsString> = vec![
        "build".into(),
        format!("-Dproduct-target={}", product.zig_target).into(),
        "-Doptimize=ReleaseSafe".into(),
        format!("-Dcuda-include-dir={}", inputs.include.display()).into(),
        format!("-Dcuda-lib-dir={}", inputs.library.display()).into(),
        format!("-Dcuda-driver-lib-dir={}", inputs.driver.display()).into(),
        "--prefix".into(),
        prefix.into(),
    ];
    println!("native: {} zig build", product.id);
    run_zig(zig, &root.join("native"), &arguments)?;
    // The product directory is the layout the server bundle carries: the CUDA runtime and NVRTC beside the library,
    // and the headers NVRTC compiles the kernel sources against.
    let lib = prefix.join("lib");
    for name in redist::runtime_files(product.host_os, &manifest.cuda_version) {
        let from = inputs.runtime.join(&name);
        install_runtime_file(&from, &lib, &name)?;
    }
    copy_files(&inputs.include, &prefix.join("cuda/include"))?;
    fs::write(prefix.join(HASHES), file_hashes(prefix)?).map_err(|error| format!("cannot write {HASHES}: {error}"))
}

/// Publishes a complete runtime library, preserving the previous entry on failure.
fn install_runtime_file(source: &Path, library: &Path, name: &str) -> Result<(), String> {
    let target = library.join(name);
    let staging =
        tempfile::tempdir_in(library).map_err(|error| format!("cannot stage {}: {error}", target.display()))?;
    let staged_file = staging.path().join(name);
    fs::copy(source, &staged_file)
        .map_err(|error| format!("cannot stage {} for {}: {error}", source.display(), target.display()))?;
    fs::rename(&staged_file, &target).map_err(|error| format!("cannot replace {}: {error}", target.display()))
}

/// Copies the regular files below `from` to the same relative paths below `to`.
fn copy_files(from: &Path, to: &Path) -> Result<(), String> {
    for relative in list_files(from)? {
        let target = to.join(&relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|error| format!("cannot create {}: {error}", parent.display()))?;
        }
        let source = from.join(&relative);
        fs::copy(&source, &target)
            .map_err(|error| format!("cannot copy {} to {}: {error}", source.display(), target.display()))?;
    }
    Ok(())
}

/// The relative paths (with `/` separators) of the regular files below `root`, sorted.
fn list_files(root: &Path) -> Result<Vec<String>, String> {
    fn walk(directory: &Path, prefix: &str, found: &mut Vec<String>) -> Result<(), String> {
        let entries =
            fs::read_dir(directory).map_err(|error| format!("cannot read {}: {error}", directory.display()))?;
        for entry in entries {
            let entry = entry.map_err(|error| format!("cannot read {}: {error}", directory.display()))?;
            let path = entry.path();
            let name = format!("{prefix}{}", entry.file_name().to_string_lossy());
            if path.is_dir() {
                walk(&path, &format!("{name}/"), found)?;
            } else if path.is_file() {
                found.push(name);
            }
        }
        Ok(())
    }
    let mut found = Vec::new();
    walk(root, "", &mut found)?;
    found.sort();
    Ok(found)
}

/// The text of `files.sha256` for the tree at `root`: `<sha256>  <relative path>` per file, sorted by path, as
/// `sha256sum` writes them, without the manifest itself.
fn file_hashes(root: &Path) -> Result<String, String> {
    let mut text = String::new();
    for relative in list_files(root)?.into_iter().filter(|relative| relative != HASHES) {
        text.push_str(&format!("{}  {relative}\n", redist::sha256_hex(&root.join(&relative))?));
    }
    Ok(text)
}

/// `cargo xtask native [--product <id>] [--force-download]`.
pub(crate) fn run(arguments: &[&str]) -> Result<(), String> {
    let options = parse_options(arguments, true)?;
    let root = repository_root();
    let manifest = Manifest::load(&root)?;
    let products = manifest.select(options.product.as_deref())?;
    // Plan every product and check the tools before the first download: a missing tool refuses at once.
    let plans: Vec<Inputs> = products
        .iter()
        .map(|product| Inputs::plan(&root, product, toolkit_home(product, options.force_download).as_deref()))
        .collect();
    let program = zig_program();
    let zig = Zig {
        program: &program,
        cache: None,
    };
    require_tool(zig.program, "version", "install Zig with `mise install` or set ZIG")?;
    if plans.iter().any(|inputs| inputs.source == Source::Download) {
        require_tool(
            OsStr::new("curl"),
            "--version",
            "it downloads the CUDA redistributables",
        )?;
    }
    let cache = cache_directory(&root, &manifest.cuda_version);
    for (product, inputs) in products.iter().zip(&plans) {
        if inputs.source == Source::Download {
            prepare_download(&manifest, product, inputs, &cache, &redist::download_with_curl)?;
        }
        if product.host_os == Platform::Windows {
            generate_import_libraries(&root, zig, &inputs.imports)?;
        }
        check_inputs(inputs, product.host_os)?;
        let prefix = root.join("build/native").join(&product.id);
        build_product(&root, &prefix, &manifest, product, inputs, zig)?;
        println!("native: built {}", prefix.display());
    }
    Ok(())
}

/// The arguments of `native-pinned`.
#[derive(Debug, Default, PartialEq, Eq)]
struct PinnedOptions {
    product: String,
    source: PathBuf,
    archives: PathBuf,
    work: PathBuf,
    prefix: PathBuf,
}

fn parse_pinned(arguments: &[&str]) -> Result<PinnedOptions, String> {
    let (mut product, mut source, mut archives, mut work, mut prefix) = (None, None, None, None, None);
    let mut remaining = arguments.iter();
    while let Some(&flag) = remaining.next() {
        let slot = match flag {
            "--product" => &mut product,
            "--source" => &mut source,
            "--archives" => &mut archives,
            "--work" => &mut work,
            "--prefix" => &mut prefix,
            other => return Err(format!("unknown argument {other:?}")),
        };
        *slot = Some((*remaining.next().ok_or_else(|| format!("{flag} needs a value"))?).to_string());
    }
    let need = |value: Option<String>, flag: &str| value.ok_or_else(|| format!("native-pinned needs {flag}"));
    Ok(PinnedOptions {
        product: need(product, "--product")?,
        source: PathBuf::from(need(source, "--source")?),
        archives: PathBuf::from(need(archives, "--archives")?),
        work: PathBuf::from(need(work, "--work")?),
        prefix: PathBuf::from(need(prefix, "--prefix")?),
    })
}

/// `cargo xtask native-pinned --product <id> --source <repository> --archives <dir> --work <dir> --prefix <dir>`:
/// the build of `native` from archives that are already in `archives` (a build system fetched them with the
/// manifest's checksums), never from an installed toolkit and never from the network. The product tree is written to
/// `prefix`; `work` holds the unpacked inputs.
pub(crate) fn run_pinned(arguments: &[&str]) -> Result<(), String> {
    let options = parse_pinned(arguments)?;
    for directory in [&options.work, &options.prefix] {
        fs::create_dir_all(directory).map_err(|error| format!("cannot create {}: {error}", directory.display()))?;
    }
    // Zig runs in another directory: every place it is given is absolute.
    let absolute = |path: &Path| {
        path.canonicalize()
            .map_err(|error| format!("cannot resolve {}: {error}", path.display()))
    };
    let (original, archives) = (absolute(&options.source)?, absolute(&options.archives)?);
    let (work, prefix) = (absolute(&options.work)?, absolute(&options.prefix)?);
    // A build system lays the sources out as links, which Zig's directory installs skip: the build runs on a copy.
    let source = work.join("source");
    copy_tree(&original.join("native"), &source.join("native"))?;
    let manifest = Manifest::load(&source)?;
    let products = manifest.select(Some(&options.product))?;
    let product = products.first().ok_or("no product selected")?;
    let inputs = Inputs::plan(&work, product, None);
    let mut program = zig_program();
    if Path::new(&program).components().count() > 1 {
        program = absolute(Path::new(&program))?.into_os_string();
    }
    let zig = Zig {
        program: &program,
        cache: Some(&work.join("zig-cache")),
    };
    require_tool(zig.program, "version", "pass the pinned Zig as ZIG")?;
    let missing = |url: &str, _: &Path| -> Result<(), String> {
        Err(format!(
            "{url} is not among the pinned archives in {}",
            archives.display()
        ))
    };
    prepare_download(&manifest, product, &inputs, &archives, &missing)?;
    if product.host_os == Platform::Windows {
        generate_import_libraries(&source, zig, &inputs.imports)?;
    }
    check_inputs(&inputs, product.host_os)?;
    build_product(&source, &prefix, &manifest, product, &inputs, zig)
}

/// Copies the directory `from` to `to` as regular files, following links.
fn copy_tree(from: &Path, to: &Path) -> Result<(), String> {
    let failed = |what: &str, path: &Path, error: io::Error| format!("cannot {what} {}: {error}", path.display());
    fs::create_dir_all(to).map_err(|error| failed("create", to, error))?;
    for entry in fs::read_dir(from).map_err(|error| failed("list", from, error))? {
        let entry = entry.map_err(|error| failed("list", from, error))?;
        let (source, target) = (entry.path(), to.join(entry.file_name()));
        if source.is_dir() {
            copy_tree(&source, &target)?;
        } else {
            fs::copy(&source, &target).map_err(|error| failed("copy", &source, error))?;
        }
    }
    Ok(())
}

/// `cargo xtask native-verify [--product <id>]`.
pub(crate) fn run_verify(arguments: &[&str]) -> Result<(), String> {
    let options = parse_options(arguments, false)?;
    let root = repository_root();
    let manifest = Manifest::load(&root)?;
    for product in manifest.select(options.product.as_deref())? {
        verify_product(&root, &manifest, product)?;
        println!("native: verified {}", product.id);
    }
    Ok(())
}

fn kernel_sources(root: &Path) -> Result<BTreeSet<String>, String> {
    Ok(list_files(root)?
        .into_iter()
        .filter(|name| name.ends_with(".cu") || name.ends_with(".cuh"))
        .collect())
}

/// Checks the tree of `product` under `build/native/<id>`.
fn verify_product(root: &Path, manifest: &Manifest, product: &Product) -> Result<(), String> {
    let id = &product.id;
    let prefix = root.join("build/native").join(id);
    let binary = prefix.join("lib").join(&product.filename);
    if !binary.is_file() {
        return Err(format!("missing native product {}", binary.display()));
    }
    let sources = kernel_sources(&root.join("native/src"))?;
    let installed = kernel_sources(&prefix.join("share/euhedral_cuda"))?;
    if sources != installed {
        return Err(format!(
            "NVRTC sources of {id} differ from native/src: missing {:?}, extra {:?}",
            sources.difference(&installed).collect::<Vec<_>>(),
            installed.difference(&sources).collect::<Vec<_>>()
        ));
    }
    let windows = product.host_os == Platform::Windows;
    let mut data = Vec::new();
    File::open(&binary)
        .and_then(|mut file| file.read_to_end(&mut data))
        .map_err(|error| format!("cannot read {}: {error}", binary.display()))?;
    let signature: &[u8] = if windows { b"MZ" } else { &[0x7f, b'E'] };
    if !data.starts_with(signature) {
        return Err(format!(
            "wrong binary format for {id}: {} is not a {:?} binary",
            binary.display(),
            product.host_os
        ));
    }
    let names = binary_imports(&data, product.host_os).map_err(|error| format!("{}: {error}", binary.display()))?;
    let wanted: &[&str] = if windows {
        &["cudart64_13.dll", "nvrtc64_130_0.dll", "nvcuda.dll"]
    } else {
        &["libcudart.so.13", "libnvrtc.so.13", "libcuda.so.1"]
    };
    let foreign = if windows { ".so" } else { ".dll" };
    if let Some(missing) = wanted.iter().find(|name| !names.contains(**name)) {
        return Err(format!(
            "CUDA imports do not match target {id}: {} does not import {missing} (imports {names:?})",
            binary.display()
        ));
    }
    if let Some(wrong) = names.iter().find(|name| name.ends_with(foreign)) {
        return Err(format!(
            "CUDA imports do not match target {id}: {} imports {wrong}, a {foreign} file",
            binary.display()
        ));
    }
    let bundled = redist::runtime_files(product.host_os, &manifest.cuda_version)
        .into_iter()
        .map(|name| format!("lib/{name}"))
        .chain([
            "cuda/include/cuda_fp4.h".to_string(),
            "cuda/include/nvrtc.h".to_string(),
        ]);
    for name in bundled {
        if !prefix.join(&name).is_file() {
            return Err(format!("missing {name} in {id}"));
        }
    }
    let hashes = prefix.join(HASHES);
    let text = fs::read_to_string(&hashes).map_err(|error| format!("cannot read {}: {error}", hashes.display()))?;
    let listed: BTreeSet<&str> = text
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| line.split_once("  ").map_or(line, |(_, path)| path))
        .collect();
    let files = list_files(&prefix)?;
    let present: BTreeSet<&str> = files
        .iter()
        .map(String::as_str)
        .filter(|name| *name != HASHES)
        .collect();
    if listed != present {
        return Err(format!(
            "{HASHES} does not list the files of {id}: unlisted {:?}, listed but absent {:?}",
            present.difference(&listed).collect::<Vec<_>>(),
            listed.difference(&present).collect::<Vec<_>>()
        ));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/native.rs"]
mod tests;
