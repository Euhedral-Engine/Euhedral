//! The workspace as `cargo metadata --no-deps` describes it, reduced to what the BUILD files need.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::iter;
use std::path::Path;

use serde_json::Value;

use crate::scan::{includes, mentions_windows, modules, normalize, rust_files, test_kinds};

/// Where a dependency applies: everywhere, or only on one family of operating systems. `Unix` is every platform but
/// Windows, `Linux` is Linux and Android only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Applies {
    Always,
    Unix,
    Linux,
    Windows,
}

/// Where a dependency with the given `target` applies, or why that target is not modelled.
pub(crate) fn applies(target: Option<&str>) -> Result<Applies, String> {
    match target {
        None => Ok(Applies::Always),
        Some("cfg(unix)") => Ok(Applies::Unix),
        Some("cfg(any(target_os = \"linux\", target_os = \"android\"))") => Ok(Applies::Linux),
        Some("cfg(windows)") => Ok(Applies::Windows),
        Some(other) => Err(format!("the target `{other}` is not modelled")),
    }
}

/// One dependency edge of a package.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Dep {
    /// The Bazel label: `//rust/crates/x:y` for a member, `@euhedral_rustee//...` for a RustEE crate, `@e//:name` for anything else.
    pub label: String,
    pub applies: Applies,
    pub dev: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct Target {
    /// The cargo target name (a bin keeps its hyphens).
    pub name: String,
    /// The source file, relative to the package.
    pub root: String,
}

#[derive(Debug)]
pub(crate) struct Package {
    pub name: String,
    /// The package directory relative to the repository root, with `/` separators.
    pub dir: String,
    pub version: String,
    pub edition: String,
    /// The features the package is built with in the one world (sorted).
    pub features: Vec<String>,
    /// Every feature the manifest declares (sorted), the values of `cfg(feature = ...)` in its sources.
    pub declared_features: Vec<String>,
    /// Whether the package has its own `clippy.toml`, the no-wait rules that Cargo applies to it.
    pub no_wait: bool,
    pub lib: Option<Target>,
    pub bins: Vec<Target>,
    pub tests: Vec<Target>,
    pub deps: Vec<Dep>,
    /// Files outside the package that its sources include (`include_str!`), by path from the repository root.
    pub outside: Vec<String>,
    /// For each test, the files outside the package that only its root file includes: no other target carries them.
    pub test_only: BTreeMap<String, Vec<String>>,
    /// For each test, the sibling test files it declares with `mod` (`tests/common.rs` for `mod common;`).
    pub test_modules: BTreeMap<String, Vec<String>>,
    /// Whether the library's or a binary's sources (`src/`, with the unit modules of `tests/unit/`) name Windows in a `cfg`:
    /// the unit tests then carry the `windows` tag.
    pub windows_unit: bool,
    /// The tests whose root file or sibling test files name Windows in a `cfg`.
    pub windows_tests: BTreeSet<String>,
    /// The tests with tests in their root file or sibling test files, every one of them `#[ignore]`d.
    pub ignored_tests: BTreeSet<String>,
    /// For each test whose files (its root, its sibling files and, for a `main.rs` in a directory, that directory) hold
    /// both host tests and `#[ignore]`d ones, the file that completes the mix.
    pub mixed_tests: BTreeMap<String, String>,
}

/// The `[workspace.lints]` tables: lint name and level, sorted by name.
#[derive(Debug, Default)]
pub(crate) struct Lints {
    pub rust: Vec<(String, String)>,
    pub clippy: Vec<(String, String)>,
}

#[derive(Debug)]
pub(crate) struct Workspace {
    pub packages: Vec<Package>,
    /// The lints every member takes with `[lints] workspace = true`.
    pub lints: Lints,
    /// The card test groups of `scripts/ci-device-groups.json` that run a binary on some of its modules.
    pub device_groups: Vec<DeviceGroup>,
}

/// One card test group that runs one test binary on some of its modules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeviceGroup {
    pub name: String,
    /// The package directory of the binary, from the repository root.
    pub dir: String,
    /// The binary's Bazel target name inside its package.
    pub binary: String,
    pub modules: Vec<String>,
}

/// Where the table of card groups is, from the repository root.
pub(crate) const DEVICE_GROUPS: &str = "scripts/ci-device-groups.json";

/// The groups of the table that name a binary. Fails if the table is not valid JSON of the expected shape.
pub(crate) fn device_groups(root: &Path) -> Result<Vec<DeviceGroup>, String> {
    let path = root.join(DEVICE_GROUPS);
    let text = fs::read_to_string(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
    let table: Value = serde_json::from_str(&text).map_err(|error| format!("parse {DEVICE_GROUPS}: {error}"))?;
    parse_device_groups(&table).map_err(|reason| format!("{DEVICE_GROUPS}: {reason}"))
}

fn parse_device_groups(table: &Value) -> Result<Vec<DeviceGroup>, String> {
    let groups = table
        .get("groups")
        .and_then(Value::as_object)
        .ok_or("no `groups` object")?;
    let mut found = Vec::new();
    for (name, group) in groups {
        let Some(binary) = group.get("binary") else {
            continue;
        };
        let label = binary.as_str().ok_or_else(|| format!("{name}: `binary` is not text"))?;
        let (dir, target) = label
            .strip_prefix("//")
            .and_then(|rest| rest.split_once(':'))
            .ok_or_else(|| format!("{name}: `{label}` is not a label of the form //package:target"))?;
        let modules = group
            .get("modules")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .map(|module| module.as_str().map(str::to_owned))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| format!("{name}: no `modules` list"))?
            .ok_or_else(|| format!("{name}: a module is not text"))?;
        found.push(DeviceGroup {
            name: name.clone(),
            dir: dir.to_owned(),
            binary: target.to_owned(),
            modules,
        });
    }
    Ok(found)
}

impl Package {
    /// The Bazel name of the library: the crate name.
    pub(crate) fn lib_name(&self) -> String {
        self.name.replace('-', "_")
    }
}

/// The RustEE crates this workspace takes from the module `euhedral_rustee`.
const RUSTEE_CRATES: &[&str] = &[
    "euhedral-core",
    "euhedral-data-structures",
    "euhedral-gpu",
    "euhedral-graph",
    "euhedral-hardware-utils",
    "euhedral-hashing",
    "euhedral-io",
    "euhedral-memory",
    "euhedral-net",
];

/// The target of a RustEE crate. One feature world, the one `cargo test --workspace` builds: RustEE names it `cuda_testing`
/// (cuda, fake and test-hooks on gpu), and the targets of that world agree on which copy of each crate they use.
fn rustee_label(crate_name: &str) -> Option<String> {
    RUSTEE_CRATES.contains(&crate_name).then(|| {
        format!(
            "@euhedral_rustee//{crate_name}:{}_cuda_testing",
            crate_name.replace('-', "_")
        )
    })
}

fn text<'a>(value: &'a Value, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("metadata: no string `{key}`"))
}

fn list<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value.get(key).and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

fn strings(value: &Value, key: &str) -> Vec<String> {
    list(value, key)
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

fn slashes(path: &str) -> String {
    path.replace('\\', "/")
}

/// Reads the metadata, resolves the features and refuses what it does not model.
pub(crate) fn load(metadata: &str, root: &Path) -> Result<Workspace, String> {
    let metadata: Value = serde_json::from_str(metadata).map_err(|error| format!("metadata: {error}"))?;
    let members: BTreeSet<String> = strings(&metadata, "workspace_members").into_iter().collect();
    let root_text = slashes(&root.to_string_lossy());
    let members: Vec<&Value> = list(&metadata, "packages")
        .iter()
        .filter(|package| text(package, "id").is_ok_and(|id| members.contains(id)))
        .collect();

    let names: BTreeSet<String> = members
        .iter()
        .filter_map(|package| text(package, "name").ok().map(str::to_owned))
        .collect();
    let mut features = resolve_features(&members, &names)?;

    let mut packages = Vec::new();
    for package in &members {
        let name = text(package, "name")?.to_owned();
        let manifest = slashes(text(package, "manifest_path")?);
        let dir = manifest
            .strip_suffix("/Cargo.toml")
            .and_then(|dir| dir.strip_prefix(&format!("{root_text}/")))
            .ok_or_else(|| format!("{name}: manifest {manifest} is not under {root_text}"))?
            .to_owned();
        let mut lib = None;
        let mut bins = Vec::new();
        let mut tests = Vec::new();
        for target in list(package, "targets") {
            let kinds = strings(target, "kind");
            let target_name = text(target, "name")?.to_owned();
            let src = slashes(text(target, "src_path")?);
            let root = src
                .strip_prefix(&format!("{}/", dir_abs(&manifest)))
                .ok_or_else(|| format!("{name}: {src} is outside the package"))?
                .to_owned();
            if !list(target, "required-features").is_empty() {
                return Err(format!(
                    "{name}: target {target_name} has required-features, which are not modelled"
                ));
            }
            let entry = Target {
                name: target_name.clone(),
                root,
            };
            match kinds.as_slice() {
                [kind] if kind == "lib" => lib = Some(entry),
                [kind] if kind == "bin" => bins.push(entry),
                [kind] if kind == "test" => tests.push(entry),
                other => {
                    return Err(format!(
                        "{name}: target {target_name} of kind {other:?} is not modelled"
                    ));
                }
            }
        }
        let mut deps = Vec::new();
        for dep in list(package, "dependencies") {
            let dep_name = text(dep, "name")?;
            match dep.get("kind").and_then(Value::as_str) {
                None => {}
                Some("dev") => {}
                Some(kind) => return Err(format!("{name}: a {kind} dependency ({dep_name}) is not modelled")),
            }
            if dep.get("rename").is_some_and(|rename| !rename.is_null()) {
                return Err(format!("{name}: the renamed dependency {dep_name} is not modelled"));
            }
            if dep.get("optional").and_then(Value::as_bool) == Some(true) {
                return Err(format!("{name}: the optional dependency {dep_name} is not modelled"));
            }
            let applies = applies(dep.get("target").and_then(Value::as_str))
                .map_err(|why| format!("{name}: {dep_name}: {why}"))?;
            let dev = dep.get("kind").and_then(Value::as_str) == Some("dev");
            let label = if names.contains(dep_name) {
                if dep_name == name {
                    continue;
                }
                let owner = members
                    .iter()
                    .find(|other| text(other, "name").is_ok_and(|n| n == dep_name))
                    .ok_or_else(|| format!("{dep_name} vanished"))?;
                if !list(owner, "targets")
                    .iter()
                    .any(|target| strings(target, "kind") == ["lib"])
                {
                    return Err(format!("{name}: {dep_name} has no library"));
                }
                let owner_manifest = slashes(text(owner, "manifest_path")?);
                let owner_dir = owner_manifest
                    .strip_suffix("/Cargo.toml")
                    .and_then(|dir| dir.strip_prefix(&format!("{root_text}/")))
                    .ok_or_else(|| format!("{dep_name}: manifest outside the workspace"))?;
                format!("//{owner_dir}:{}", dep_name.replace('-', "_"))
            } else if let Some(label) = rustee_label(dep_name) {
                label
            } else if dep_name.starts_with("euhedral-") {
                return Err(format!(
                    "{name}: {dep_name} is a RustEE crate with no known Bazel target (see rustee_label)"
                ));
            } else {
                format!("@e//:{dep_name}")
            };
            deps.push(Dep { label, applies, dev });
        }
        deps.sort();
        deps.dedup();
        tests.sort_by(|a, b| a.name.cmp(&b.name));
        bins.sort_by(|a, b| a.name.cmp(&b.name));
        let (outside, test_only, test_modules) = scan_package(root, &dir, &tests)?;
        let (windows_unit, windows_tests) = scan_windows(root, &dir, &tests, &test_modules)?;
        let ignored_tests = scan_ignored(root, &dir, &tests, &test_modules)?;
        let mixed_tests = scan_mixed(root, &dir, &tests, &test_modules)?;
        packages.push(Package {
            mixed_tests,
            windows_unit,
            windows_tests,
            outside,
            test_only,
            test_modules,
            ignored_tests,
            version: text(package, "version")?.to_owned(),
            edition: text(package, "edition")?.to_owned(),
            features: features.remove(&name).unwrap_or_default().into_iter().collect(),
            declared_features: declared_features(package),
            no_wait: root.join(&dir).join("clippy.toml").is_file(),
            dir: dir.clone(),
            name,
            lib,
            bins,
            tests,
            deps,
        });
    }
    packages.sort_by(|a, b| a.dir.cmp(&b.dir));
    let manifest = root.join("rust/Cargo.toml");
    let manifest = fs::read_to_string(&manifest).map_err(|error| format!("read {}: {error}", manifest.display()))?;
    Ok(Workspace {
        packages,
        lints: workspace_lints(&manifest)?,
        device_groups: Vec::new(),
    })
}

/// The features the package's manifest declares, sorted.
fn declared_features(package: &Value) -> Vec<String> {
    let mut names: Vec<String> = package
        .get("features")
        .and_then(Value::as_object)
        .map(|features| features.keys().cloned().collect())
        .unwrap_or_default();
    names.sort();
    names
}

/// The `[workspace.lints.rust]` and `[workspace.lints.clippy]` tables of a manifest. Each entry must be `name = "level"`;
/// any other form is refused.
pub(crate) fn workspace_lints(manifest: &str) -> Result<Lints, String> {
    let mut lints = Lints::default();
    let mut section: Option<bool> = None;
    for line in manifest
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        if line.starts_with('[') {
            section = match line {
                "[workspace.lints.rust]" => Some(true),
                "[workspace.lints.clippy]" => Some(false),
                _ => None,
            };
            continue;
        }
        let Some(is_rust) = section else { continue };
        let level = line
            .split_once('=')
            .and_then(|(name, level)| Some((name.trim(), level.trim().strip_prefix('"')?.strip_suffix('"')?)))
            .ok_or_else(|| format!("workspace lints: `{line}` is not `name = \"level\"`"))?;
        let table = if is_rust { &mut lints.rust } else { &mut lints.clippy };
        table.push((level.0.to_owned(), level.1.to_owned()));
    }
    lints.rust.sort();
    lints.clippy.sort();
    Ok(lints)
}

/// The includes that leave a package, those that only one test's root file makes, and the sibling files each test names
/// with `mod`.
type Scanned = (
    Vec<String>,
    BTreeMap<String, Vec<String>>,
    BTreeMap<String, Vec<String>>,
);

/// Reads the package's sources for the includes that leave it and the `mod` lines of its tests.
fn scan_package(root: &Path, dir: &str, tests: &[Target]) -> Result<Scanned, String> {
    let package_dir = root.join(dir);
    let mut outside = BTreeSet::new();
    let mut by_test_root: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut elsewhere = BTreeSet::new();
    for file in rust_files(&package_dir)? {
        let text = fs::read_to_string(&file).map_err(|error| format!("read {}: {error}", file.display()))?;
        let root_of = tests.iter().find(|test| package_dir.join(&test.root) == file);
        for literal in includes(&text) {
            let target = normalize(&file.parent().unwrap_or(&package_dir).join(&literal));
            if !target.starts_with(&package_dir) {
                let relative = target
                    .strip_prefix(root)
                    .map_err(|_| format!("{} leaves the repository", file.display()))?;
                let relative = slashes(&relative.to_string_lossy());
                match root_of {
                    Some(test) => by_test_root
                        .entry(test.name.clone())
                        .or_default()
                        .insert(relative.clone()),
                    None => elsewhere.insert(relative.clone()),
                };
                outside.insert(relative);
            }
        }
    }
    let test_only: BTreeMap<String, Vec<String>> = by_test_root
        .into_iter()
        .map(|(test, files)| {
            (
                test,
                files
                    .into_iter()
                    .filter(|file| !elsewhere.contains(file))
                    .collect::<Vec<_>>(),
            )
        })
        .filter(|(_, files)| !files.is_empty())
        .collect();
    let mut modules_of = BTreeMap::new();
    for test in tests {
        let file = package_dir.join(&test.root);
        let text = fs::read_to_string(&file).map_err(|error| format!("read {}: {error}", file.display()))?;
        let siblings: Vec<String> = modules(&text)
            .into_iter()
            .map(|name| format!("tests/{name}.rs"))
            .filter(|path| package_dir.join(path).is_file() && *path != test.root)
            .collect();
        if !siblings.is_empty() {
            modules_of.insert(test.name.clone(), siblings);
        }
    }
    Ok((outside.into_iter().collect(), test_only, modules_of))
}

/// The tests whose root file and sibling test files hold tests that are all `#[ignore]`d. Such a test runs only on the
/// card, so it has to be listed as a device test.
fn scan_ignored(
    root: &Path,
    dir: &str,
    tests: &[Target],
    test_modules: &BTreeMap<String, Vec<String>>,
) -> Result<BTreeSet<String>, String> {
    let package_dir = root.join(dir);
    let mut ignored = BTreeSet::new();
    for test in tests {
        let siblings = test_modules.get(&test.name).map_or(&[][..], Vec::as_slice);
        let (mut counted, mut skipped) = (0, 0);
        for file in iter::once(&test.root).chain(siblings) {
            let path = package_dir.join(file);
            let text = fs::read_to_string(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
            counted += text.matches("#[test]").count();
            skipped += text.matches("#[ignore").count();
        }
        if counted > 0 && skipped >= counted {
            ignored.insert(test.name.clone());
        }
    }
    Ok(ignored)
}

/// The tests whose source files collectively contain host and `#[ignore]`d cases, with the file that completes the mix.
fn scan_mixed(
    root: &Path,
    dir: &str,
    tests: &[Target],
    test_modules: &BTreeMap<String, Vec<String>>,
) -> Result<BTreeMap<String, String>, String> {
    let package_dir = root.join(dir);
    let mut mixed = BTreeMap::new();
    for test in tests {
        let main = package_dir.join(&test.root);
        let mut files = vec![main.clone()];
        for sibling in test_modules.get(&test.name).map_or(&[][..], Vec::as_slice) {
            files.push(package_dir.join(sibling));
        }
        if let Some(parent) = main.parent()
            && main.file_name().is_some_and(|name| name == "main.rs")
            && parent != package_dir.join("tests")
        {
            files.extend(rust_files(parent)?);
        }
        files.sort();
        files.dedup();
        let (mut host, mut ignored) = (false, false);
        for file in files {
            let text = fs::read_to_string(&file).map_err(|error| format!("read {}: {error}", file.display()))?;
            let (file_host, file_ignored) = test_kinds(&text);
            host |= file_host;
            ignored |= file_ignored;
            if host && ignored {
                let relative = file.strip_prefix(root).unwrap_or(&file);
                mixed.insert(test.name.clone(), slashes(&relative.to_string_lossy()));
                break;
            }
        }
    }
    Ok(mixed)
}

/// Where the package's sources name Windows in a `cfg`: in its library and binaries (with their unit modules), and in
/// each test's root file and sibling files. The files under `tests/` that no test names are not read: they are compiled
/// only through the unit modules.
fn scan_windows(
    root: &Path,
    dir: &str,
    tests: &[Target],
    test_modules: &BTreeMap<String, Vec<String>>,
) -> Result<(bool, BTreeSet<String>), String> {
    let package_dir = root.join(dir);
    let names_windows = |file: &Path| -> Result<bool, String> {
        let text = fs::read_to_string(file).map_err(|error| format!("read {}: {error}", file.display()))?;
        Ok(mentions_windows(&text))
    };
    let mut unit = false;
    for sub in ["src", "tests/unit"] {
        for file in rust_files(&package_dir.join(sub))? {
            unit = unit || names_windows(&file)?;
        }
    }
    let mut named = BTreeSet::new();
    for test in tests {
        let siblings = test_modules.get(&test.name).map_or(&[][..], Vec::as_slice);
        let files = iter::once(&test.root).chain(siblings);
        for file in files {
            if names_windows(&package_dir.join(file))? {
                named.insert(test.name.clone());
            }
        }
    }
    Ok((unit, named))
}

fn dir_abs(manifest: &str) -> &str {
    manifest.strip_suffix("/Cargo.toml").unwrap_or(manifest)
}

/// The features of every member in the one world: each member's defaults, plus what any member's dependency edge
/// (normal, dev, or on itself) asks for, closed under what a feature enables.
fn resolve_features(
    members: &[&Value],
    names: &BTreeSet<String>,
) -> Result<BTreeMap<String, BTreeSet<String>>, String> {
    let declared: BTreeMap<String, &Value> = members
        .iter()
        .filter_map(|package| Some((text(package, "name").ok()?.to_owned(), package.get("features")?)))
        .collect();
    let mut on: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut pending: Vec<(String, String)> = Vec::new();
    for package in members {
        let name = text(package, "name")?;
        for dep in list(package, "dependencies") {
            let dep_name = text(dep, "name")?;
            if !names.contains(dep_name) {
                continue;
            }
            if dep.get("uses_default_features").and_then(Value::as_bool) != Some(false)
                && declared[dep_name].get("default").is_some()
            {
                pending.push((dep_name.to_owned(), "default".to_owned()));
            }
            for feature in strings(dep, "features") {
                pending.push((dep_name.to_owned(), feature));
            }
        }
        if declared[name].get("default").is_some() && !pending.contains(&(name.to_owned(), "default".to_owned())) {
            pending.push((name.to_owned(), "default".to_owned()));
        }
    }
    while let Some((package, feature)) = pending.pop() {
        if !on.entry(package.clone()).or_default().insert(feature.clone()) {
            continue;
        }
        let enables = declared[package.as_str()]
            .get(&feature)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{package} has no feature `{feature}`"))?;
        for entry in enables.iter().filter_map(Value::as_str) {
            match entry.split_once('/') {
                None if entry.starts_with("dep:") => return Err(format!("{package}: `{entry}` is not modelled")),
                None => pending.push((package.clone(), entry.to_owned())),
                Some((dep, _)) if dep.ends_with('?') => {
                    return Err(format!("{package}: the weak feature `{entry}` is not modelled"));
                }
                Some((dep, enabled)) if names.contains(dep) => pending.push((dep.to_owned(), enabled.to_owned())),
                Some(_) => {
                    return Err(format!(
                        "{package}: `{entry}` enables a feature of an outside crate, which is not modelled"
                    ));
                }
            }
        }
    }
    Ok(on)
}

#[cfg(test)]
#[path = "../tests/unit/model.rs"]
mod tests;
