//! The crate layers hold: a crate depends only on crates of a lower layer, whatever the kind of the edge, and the
//! repository tools depend on no crate of the workspace and on no RustEE crate. The manifests are embedded with
//! `include_str!`, so the test runs the same under `cargo test` and in Bazel's sandbox, and only this test's
//! `compile_data` carries them.
//!
//! An edge is a `[dependencies]`, `[build-dependencies]` or `[dev-dependencies]` entry (also in a `[target.*]` table
//! and in a dotted `[dependencies.name]` table, named by its `package` key when it renames), or a `dep/feature` or
//! `dep?/feature` entry of `[features]`. The one edge that may point at the same layer is a dev-dependency of a crate
//! on itself, which enables its own test features.
//!
//! The same table holds the rules of which crates may depend on which: the crates whose workspace dependencies are a
//! fixed set, the helper crates that only a dev-dependency may name, the crates that own an external crate, the
//! external crates of `cuda` and the ones no crate may use.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::mem::take;

/// crate -> layer. Every member of `crates/` is placed here.
const LAYERS: &[(&str, u8)] = &[
    ("euhedral-inference-hub-deps", 0),
    ("test-support", 0),
    ("test-host", 1),
    ("euhedral-inference-settings", 0),
    ("euhedral-inference-host-gemv", 0),
    ("euhedral-inference-edrl", 1),
    ("euhedral-inference-runtime", 1),
    ("euhedral-inference-cuda", 1),
    ("euhedral-inference-tokenizer", 2),
    ("euhedral-inference-model", 2),
    ("euhedral-inference-api-protocol", 3),
    ("euhedral-inference-engine", 3),
    ("euhedral-inference-quantization", 3),
    ("euhedral-inference-api-server", 4),
    ("euhedral-inference-eval", 4),
    ("euhedral-inference-server", 5),
    ("euhedral-inference-quantize", 5),
    ("euhedral-inference-bench", 5),
];

/// The repository tools: outside the layers.
const TOOLS: &[&str] = &["xtask", "bazel-gen"];

/// The prefix of the names of the RustEE crates.
const RUSTEE_PREFIX: &str = "euhedral-";

const ROOT: &str = include_str!("../../../Cargo.toml");

const SETTINGS: &str = "euhedral-inference-settings";
const RUNTIME: &str = "euhedral-inference-runtime";
const MODEL: &str = "euhedral-inference-model";
const API_SERVER: &str = "euhedral-inference-api-server";
const SERVER: &str = "euhedral-inference-server";
const HOST_GEMV: &str = "euhedral-inference-host-gemv";
const HUB_DEPS: &str = "euhedral-inference-hub-deps";
const TEST_SUPPORT: &str = "test-support";
const TEST_HOST: &str = "test-host";

/// Crates whose dependencies on workspace crates (normal and build) are exactly this set, which is below the layer
/// rule: the crates with none, and those whose full set is fixed. Their dev-dependencies may add only the crate itself
/// and the two test helpers (the layer rule refuses `test-host` for a layer-0 crate).
const WORKSPACE_DEPS: &[(&str, &[&str])] = &[
    (HUB_DEPS, &[]),
    (TEST_SUPPORT, &[]),
    (TEST_HOST, &[SETTINGS]),
    (SETTINGS, &[]),
    (HOST_GEMV, &[]),
    (EDRL, &[]),
    (CUDA, &[]),
    (TOKENIZER, &[EDRL, RUNTIME]),
    (MODEL, &[SETTINGS, EDRL, CUDA]),
    (SERVER, &[SETTINGS, RUNTIME, API_SERVER]),
];

/// Crates that no crate may depend on except as a dev-dependency.
const DEV_ONLY: &[&str] = &[TEST_SUPPORT, TEST_HOST];

/// The crates that may depend on a RustEE crate.
const RUSTEE_OWNERS: &[&str] = &[
    TEST_HOST,
    RUNTIME,
    CUDA,
    MODEL,
    ENGINE,
    "euhedral-inference-quantization",
    API_SERVER,
    "euhedral-inference-eval",
    SERVER,
    "euhedral-inference-quantize",
    "euhedral-inference-bench",
];

/// An external crate and the only crates that may depend on it.
const CONFINED: &[(&str, &[&str])] = &[
    // Configuration is parsed in one place.
    ("serde_yaml_ng", &[SETTINGS]),
    // Signal handling belongs to the server binary: nothing else installs handlers.
    ("signal-hook", &[SERVER]),
];

/// A crate and the only external crates it may depend on (normal and build).
const EXTERNAL_ONLY: &[(&str, &[&str])] = &[(
    CUDA,
    &[
        "euhedral-data-structures",
        "euhedral-gpu",
        "euhedral-graph",
        "euhedral-io",
        "libloading",
        "thiserror",
    ],
)];

/// External crates no crate may depend on: a name or a `prefix*` pattern, and the rule it protects.
const DENIED: &[(&str, &str)] = &[
    (
        "level-zero*",
        "hardware agnosticism: no Intel iGPU-specific code; integrated-GPU compute goes through a vendor-neutral API chosen at run time",
    ),
    (
        "opencl3",
        "hardware agnosticism: no OpenCL; compute goes through CUDA or a vendor-neutral API",
    ),
    (
        "ocl",
        "hardware agnosticism: no OpenCL; compute goes through CUDA or a vendor-neutral API",
    ),
    (
        "core_affinity",
        "worker CPUs are never pinned or restricted; RustEE places the threads",
    ),
];

fn matches_pattern(pattern: &str, name: &str) -> bool {
    match pattern.strip_suffix('*') {
        Some(prefix) => name.starts_with(prefix),
        None => pattern == name,
    }
}

fn fixed_set(name: &str) -> Option<&'static [&'static str]> {
    WORKSPACE_DEPS
        .iter()
        .find(|(crate_name, _)| *crate_name == name)
        .map(|(_, set)| *set)
}

/// Why `edge` of `name`, an external crate, is refused by the rules on external crates.
fn external_violations(name: &str, edge: &Edge, tool: bool) -> Vec<String> {
    let dep = edge.dep.as_str();
    let mut refused = Vec::new();
    if edge.kind == Kind::Feature {
        return refused;
    }
    if dep.starts_with(RUSTEE_PREFIX) && !tool && !RUSTEE_OWNERS.contains(&name) {
        refused.push(format!("{name} may not depend on ['{dep}']: only {RUSTEE_OWNERS:?} do"));
    }
    if edge.kind == Kind::Dev {
        return refused;
    }
    for (confined, owners) in CONFINED {
        if dep == *confined && !owners.contains(&name) {
            refused.push(format!("{name} may not depend on {dep}: only {owners:?} do"));
        }
    }
    for (pattern, why) in DENIED {
        if matches_pattern(pattern, dep) {
            refused.push(format!("{name} may not depend on {dep}: {why}"));
        }
    }
    refused
}

/// member path -> manifest.
const MANIFESTS: &[(&str, &str)] = &[
    (
        "crates/api-protocol",
        include_str!("../../../crates/api-protocol/Cargo.toml"),
    ),
    (
        "crates/api-server",
        include_str!("../../../crates/api-server/Cargo.toml"),
    ),
    ("crates/bench", include_str!("../../../crates/bench/Cargo.toml")),
    ("crates/cuda", include_str!("../../../crates/cuda/Cargo.toml")),
    ("crates/edrl", include_str!("../../../crates/edrl/Cargo.toml")),
    ("crates/engine", include_str!("../../../crates/engine/Cargo.toml")),
    ("crates/eval", include_str!("../../../crates/eval/Cargo.toml")),
    ("crates/host-gemv", include_str!("../../../crates/host-gemv/Cargo.toml")),
    ("crates/hub-deps", include_str!("../../../crates/hub-deps/Cargo.toml")),
    ("crates/model", include_str!("../../../crates/model/Cargo.toml")),
    (
        "crates/quantization",
        include_str!("../../../crates/quantization/Cargo.toml"),
    ),
    ("crates/quantize", include_str!("../../../crates/quantize/Cargo.toml")),
    ("crates/runtime", include_str!("../../../crates/runtime/Cargo.toml")),
    ("crates/server", include_str!("../../../crates/server/Cargo.toml")),
    ("crates/settings", include_str!("../../../crates/settings/Cargo.toml")),
    ("crates/test-host", include_str!("../../../crates/test-host/Cargo.toml")),
    (
        "crates/test-support",
        include_str!("../../../crates/test-support/Cargo.toml"),
    ),
    ("crates/tokenizer", include_str!("../../../crates/tokenizer/Cargo.toml")),
    ("tools/bazel-gen", include_str!("../Cargo.toml")),
    ("xtask", include_str!("../../../xtask/Cargo.toml")),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Normal,
    Build,
    Dev,
    Feature,
}

#[derive(Debug, PartialEq, Eq)]
struct Edge {
    dep: String,
    kind: Kind,
    target_specific: bool,
}

impl fmt::Display for Edge {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let how = match self.kind {
            Kind::Normal => "a dependency",
            Kind::Build => "a build dependency",
            Kind::Dev => "a dev-dependency",
            Kind::Feature => "a feature",
        };
        let target = if self.target_specific { " (target-specific)" } else { "" };
        write!(out, "{how}{target} on {}", self.dep)
    }
}

#[derive(Debug)]
struct Manifest {
    name: String,
    edges: Vec<Edge>,
}

/// Where the lines being read belong.
enum Section {
    /// Before the first header: a manifest has no key here, so any entry is refused.
    Root,
    Other,
    Package,
    Features,
    /// `[workspace.dependencies]`: the renames members inherit with `workspace = true`.
    Workspace,
    /// A table of dependencies: `[dependencies]` and its relatives. `named` is the dependency of a dotted table.
    Dependencies {
        kind: Kind,
        target_specific: bool,
        named: Option<String>,
    },
}

/// One dependency key as a manifest declares it, before its package is resolved.
struct Declaration {
    key: String,
    package: Option<String>,
    /// The dependency is inherited from `[workspace.dependencies]`.
    workspace: bool,
    kind: Kind,
    target_specific: bool,
}

/// What a manifest says about its edges, read so far.
struct Reading {
    name: Option<String>,
    declarations: Vec<Declaration>,
    /// `[workspace.dependencies]` key -> package name, for the keys that rename.
    workspace: BTreeMap<String, String>,
    /// `dep/feature` entries of `[features]`: the dependency key.
    feature_keys: Vec<String>,
}

impl Reading {
    /// Records what a manifest says of dependency `key`, merging lines that name the same key (`tok.path`,
    /// `tok.package`).
    fn declare(&mut self, new: Declaration) {
        let same = |old: &&mut Declaration| {
            old.key == new.key && old.kind == new.kind && old.target_specific == new.target_specific
        };
        if let Some(old) = self.declarations.iter_mut().find(same) {
            old.package = old.package.take().or(new.package);
            old.workspace |= new.workspace;
        } else {
            self.declarations.push(new);
        }
    }
}

/// Reads a manifest into what it declares, refusing a shape it cannot read (a multi-line string, an unclosed bracket
/// or string, a table of dependencies it does not know, a key outside every table, a line that is not `key = value`),
/// so a manifest that hides an edge from the parser fails the test instead of passing it.
fn read(text: &str) -> Result<Reading, String> {
    let mut reading = Reading {
        name: None,
        declarations: Vec::new(),
        workspace: BTreeMap::new(),
        feature_keys: Vec::new(),
    };
    let mut section = Section::Root;
    let mut entry = String::new();
    let mut depth = 0i32;
    for (number, raw) in text.lines().enumerate() {
        let (line, delta) = code(raw).map_err(|why| format!("line {}: {why}", number + 1))?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if depth == 0 && line.starts_with('[') {
            section = header(line).map_err(|why| format!("line {}: {why}", number + 1))?;
            if let Section::Dependencies {
                kind,
                target_specific,
                named: Some(key),
            } = &section
            {
                reading.declare(Declaration {
                    key: key.clone(),
                    package: None,
                    workspace: false,
                    kind: *kind,
                    target_specific: *target_specific,
                });
            }
            continue;
        }
        entry.push_str(line);
        entry.push(' ');
        depth += delta;
        if depth < 0 {
            return Err(format!("line {}: a closing bracket without an opening one", number + 1));
        }
        if depth == 0 {
            read_entry(&mut reading, &section, &entry).map_err(|why| format!("`{}`: {why}", entry.trim()))?;
            entry.clear();
        }
    }
    if depth != 0 {
        return Err("a bracket is not closed at the end of the manifest".to_owned());
    }
    Ok(reading)
}

/// The `[workspace.dependencies]` key -> package renames of the root manifest.
fn workspace_renames(root: &str) -> Result<BTreeMap<String, String>, String> {
    Ok(read(root)?.workspace)
}

/// The edges of one manifest, with the `workspace = true` dependencies resolved through `workspace`.
fn parse(text: &str, workspace: &BTreeMap<String, String>) -> Result<Manifest, String> {
    let reading = read(text)?;
    let Some(name) = reading.name else {
        return Err("no [package] name".to_owned());
    };
    let mut edges = Vec::new();
    let mut packages: BTreeMap<String, String> = BTreeMap::new();
    for declaration in reading.declarations {
        let inherited = if declaration.workspace {
            workspace.get(&declaration.key).cloned()
        } else {
            None
        };
        let dep = declaration
            .package
            .or(inherited)
            .unwrap_or_else(|| declaration.key.clone());
        packages.insert(declaration.key, dep.clone());
        edges.push(Edge {
            dep,
            kind: declaration.kind,
            target_specific: declaration.target_specific,
        });
    }
    for key in reading.feature_keys {
        let dep = packages.get(&key).cloned().unwrap_or(key);
        edges.push(Edge {
            dep,
            kind: Kind::Feature,
            target_specific: false,
        });
    }
    Ok(Manifest { name, edges })
}

/// A line without its comment, and how many brackets it opens beyond those it closes (outside strings).
fn code(line: &str) -> Result<(String, i32), String> {
    if line.contains("\"\"\"") || line.contains("'''") {
        return Err("a multi-line string is not read".to_owned());
    }
    let mut out = String::new();
    let mut delta = 0;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for ch in line.chars() {
        if let Some(open) = quote {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' && open == '"' {
                escaped = true;
            } else if ch == open {
                quote = None;
            }
            continue;
        }
        match ch {
            '#' => break,
            '"' | '\'' => quote = Some(ch),
            '[' | '{' => delta += 1,
            ']' | '}' => delta -= 1,
            _ => {}
        }
        out.push(ch);
    }
    if quote.is_some() {
        return Err("a string is not closed".to_owned());
    }
    Ok((out, delta))
}

/// The quoted strings of `text`, without their quotes.
fn strings(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut current: Option<(char, String)> = None;
    let mut escaped = false;
    for ch in text.chars() {
        match &mut current {
            Some((open, so_far)) => {
                if escaped {
                    so_far.push(ch);
                    escaped = false;
                } else if ch == '\\' && *open == '"' {
                    escaped = true;
                } else if ch == *open {
                    found.push(take(so_far));
                    current = None;
                } else {
                    so_far.push(ch);
                }
            }
            None if ch == '"' || ch == '\'' => current = Some((ch, String::new())),
            None => {}
        }
    }
    found
}

/// The parts of a dotted key or table name (`a.'b.c'.d` is `a`, `b.c`, `d`).
fn key_parts(text: &str) -> Result<Vec<String>, String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for ch in text.chars() {
        match quote {
            Some(open) if ch == open => quote = None,
            Some(_) => current.push(ch),
            None => match ch {
                '"' | '\'' => quote = Some(ch),
                '.' => parts.push(take(&mut current).trim().to_owned()),
                _ => current.push(ch),
            },
        }
    }
    parts.push(current.trim().to_owned());
    if parts.iter().any(String::is_empty) {
        return Err(format!("`{text}` has an empty key part"));
    }
    Ok(parts)
}

fn dependency_kind(word: &str) -> Option<Kind> {
    match word {
        "dependencies" => Some(Kind::Normal),
        "dev-dependencies" | "dev_dependencies" => Some(Kind::Dev),
        "build-dependencies" | "build_dependencies" => Some(Kind::Build),
        _ => None,
    }
}

/// The section a `[table]` header opens.
fn header(line: &str) -> Result<Section, String> {
    if line.starts_with("[[") {
        return Ok(Section::Other);
    }
    let inner = line
        .strip_prefix('[')
        .and_then(|rest| rest.trim_end().strip_suffix(']'))
        .ok_or_else(|| format!("`{line}` is not a table header"))?;
    let parts = key_parts(inner)?;
    let (target_specific, rest) = if parts[0] == "target" {
        if parts.len() < 3 {
            return Err(format!("`{line}` is not a table the test knows"));
        }
        (true, &parts[2..])
    } else {
        (false, &parts[..])
    };
    if let Some(kind) = dependency_kind(&rest[0]) {
        return match rest.len() {
            1 => Ok(Section::Dependencies {
                kind,
                target_specific,
                named: None,
            }),
            2 => Ok(Section::Dependencies {
                kind,
                target_specific,
                named: Some(rest[1].clone()),
            }),
            _ => Err(format!("`{line}` is not a table of dependencies the test knows")),
        };
    }
    if target_specific {
        return Err(format!("`{line}` is not a table the test knows"));
    }
    if rest[0] == "workspace" && rest.get(1).is_some_and(|word| word == "dependencies") {
        return if rest.len() == 2 {
            Ok(Section::Workspace)
        } else {
            Err(format!("`{line}` is not a table of dependencies the test knows"))
        };
    }
    Ok(match rest[0].as_str() {
        "package" if rest.len() == 1 => Section::Package,
        "features" if rest.len() == 1 => Section::Features,
        _ => Section::Other,
    })
}

/// Reads one complete `key = value` entry of `section` into `reading`.
fn read_entry(reading: &mut Reading, section: &Section, entry: &str) -> Result<(), String> {
    let (key, value) = entry
        .split_once('=')
        .ok_or_else(|| "not a `key = value` entry".to_owned())?;
    let parts = key_parts(key)?;
    match section {
        Section::Root => return Err("a key outside every table".to_owned()),
        Section::Other => {}
        Section::Package => {
            if parts[0] == "name" {
                reading.name = strings(value).into_iter().next();
            }
        }
        Section::Features => {
            for text in strings(value) {
                if let Some((dep, _)) = text.split_once('/') {
                    reading.feature_keys.push(dep.trim_end_matches('?').to_owned());
                }
            }
        }
        Section::Workspace => {
            let package = field(&parts, value, "package").and_then(|text| strings(&text).into_iter().next());
            if let Some(package) = package {
                reading.workspace.insert(parts[0].clone(), package);
            }
        }
        Section::Dependencies {
            named: Some(key),
            kind,
            target_specific,
        } => {
            reading.declare(Declaration {
                key: key.clone(),
                package: if parts[0] == "package" {
                    strings(value).into_iter().next()
                } else {
                    None
                },
                workspace: parts[0] == "workspace" && value.trim_start().starts_with("true"),
                kind: *kind,
                target_specific: *target_specific,
            });
        }
        Section::Dependencies {
            kind,
            target_specific,
            named: None,
        } => {
            let package = field(&parts, value, "package").and_then(|text| strings(&text).into_iter().next());
            let workspace = field(&parts, value, "workspace").is_some_and(|text| text.trim_start().starts_with("true"));
            reading.declare(Declaration {
                key: parts[0].clone(),
                package,
                workspace,
                kind: *kind,
                target_specific: *target_specific,
            });
        }
    }
    Ok(())
}

/// What `name` is set to for the dependency `parts` names: in an inline table (`dep = { name = .. }`, the key
/// possibly quoted) or by a dotted key (`dep.name = ..`).
fn field(parts: &[String], value: &str, name: &str) -> Option<String> {
    if parts.len() > 1 {
        return (parts[1] == name && parts.len() == 2).then(|| value.to_owned());
    }
    inline_field(value, name)
}

/// The text after `name =` in an inline table, where `name` is a bare or quoted key.
fn inline_field(value: &str, name: &str) -> Option<String> {
    let mut from = 0;
    while let Some(at) = value[from..].find(name) {
        let start = from + at;
        let end = start + name.len();
        let before = value[..start].trim_end_matches(['"', '\'']).chars().next_back();
        let after = value[end..].trim_start_matches(['"', '\'']).trim_start();
        if before.is_none_or(|ch| ch == '{' || ch == ',' || ch.is_whitespace())
            && let Some(rest) = after.strip_prefix('=')
        {
            return Some(rest.to_owned());
        }
        from = end;
    }
    None
}

fn layer_of(name: &str) -> Option<u8> {
    LAYERS.iter().find(|(layer, _)| *layer == name).map(|(_, layer)| *layer)
}

fn is_tool(name: &str) -> bool {
    TOOLS.contains(&name)
}

/// Why each edge of `manifest` is refused, if any is.
fn violations(manifest: &Manifest) -> Vec<String> {
    let name = manifest.name.as_str();
    let own = layer_of(name);
    if own.is_none() && !is_tool(name) {
        return vec![format!("{name} is placed in neither LAYERS nor TOOLS")];
    }
    let mut refused = Vec::new();
    let mut external: BTreeSet<&str> = BTreeSet::new();
    for edge in &manifest.edges {
        let dep = edge.dep.as_str();
        let in_workspace = layer_of(dep).is_some() || is_tool(dep);
        let rustee = !in_workspace && dep.starts_with(RUSTEE_PREFIX);
        if !in_workspace {
            refused.extend(external_violations(name, edge, own.is_none()));
            if matches!(edge.kind, Kind::Normal | Kind::Build) {
                external.insert(dep);
            }
        }
        let Some(own) = own else {
            if in_workspace {
                refused.push(format!(
                    "{name} is a repository tool: it may not have {edge}, a crate of the workspace"
                ));
            } else if rustee {
                refused.push(format!(
                    "{name} is a repository tool: it may not have {edge}, a RustEE crate"
                ));
            }
            continue;
        };
        if is_tool(dep) {
            refused.push(format!(
                "{name} (layer {own}) may not have {edge}: it is a repository tool"
            ));
            continue;
        }
        let Some(layer) = layer_of(dep) else {
            continue;
        };
        if dep == name && edge.kind == Kind::Dev {
            continue;
        }
        let mut by_layer = false;
        if layer >= own {
            let relation = if layer == own {
                "the same layer"
            } else {
                "a higher layer"
            };
            refused.push(format!(
                "{name} (layer {own}) may not have {edge} (layer {layer}): that is {relation}, and a crate depends only on lower layers"
            ));
            by_layer = true;
        }
        if matches!(edge.kind, Kind::Normal | Kind::Build) && DEV_ONLY.contains(&dep) {
            refused.push(format!("{name} depends on {dep}, which is a dev-dependency only"));
            by_layer = true;
        }
        if let Some(fixed) = fixed_set(name)
            && edge.kind != Kind::Feature
            && !by_layer
            && !fixed.contains(&dep)
            && !(edge.kind == Kind::Dev && DEV_ONLY.contains(&dep))
        {
            let allowed = if fixed.is_empty() {
                "no workspace crate".to_owned()
            } else {
                format!("{fixed:?}")
            };
            refused.push(format!("{name} may not have {edge}: it depends on {allowed} only"));
        }
    }
    if let Some((_, only)) = EXTERNAL_ONLY.iter().find(|(crate_name, _)| *crate_name == name) {
        let extra: Vec<&str> = external.iter().copied().filter(|dep| !only.contains(dep)).collect();
        if !extra.is_empty() {
            refused.push(format!("{name} may depend externally only on {only:?}, has {extra:?}"));
        }
    }
    refused
}

fn parsed(text: &str) -> Manifest {
    parsed_in(ROOT, text)
}

/// `text` read with the `[workspace.dependencies]` renames of `root`.
fn parsed_in(root: &str, text: &str) -> Manifest {
    let workspace = match workspace_renames(root) {
        Ok(workspace) => workspace,
        Err(why) => panic!("the root manifest does not parse: {why}"),
    };
    match parse(text, &workspace) {
        Ok(manifest) => manifest,
        Err(why) => panic!("the manifest does not parse: {why}"),
    }
}

/// The member paths the root manifest lists.
fn members_of_root() -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    let mut listing = false;
    for line in ROOT.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("members") {
            let Some(rest) = rest.trim_start().strip_prefix('=') else {
                continue;
            };
            listing = true;
            found.extend(strings(rest));
            if rest.contains(']') {
                break;
            }
        } else if listing {
            found.extend(strings(line));
            if line.contains(']') {
                break;
            }
        }
    }
    found
}

#[test]
fn every_member_is_embedded_and_placed() {
    let embedded: BTreeSet<String> = MANIFESTS.iter().map(|(path, _)| (*path).to_owned()).collect();
    assert_eq!(
        members_of_root(),
        embedded,
        "the members of rust/Cargo.toml and the manifests embedded in this test differ"
    );
    let mut names = BTreeSet::new();
    for (path, text) in MANIFESTS {
        let manifest = parsed(text);
        assert!(
            layer_of(&manifest.name).is_some() || is_tool(&manifest.name),
            "{path} is the package {}, which is in neither LAYERS nor TOOLS",
            manifest.name
        );
        assert!(
            names.insert(manifest.name.clone()),
            "{} is a member twice",
            manifest.name
        );
    }
    for (name, _) in LAYERS {
        assert!(names.contains(*name), "LAYERS names {name}, which is not a member");
    }
    for name in TOOLS {
        assert!(names.contains(*name), "TOOLS names {name}, which is not a member");
    }
}

#[test]
fn the_workspace_depends_only_downward() {
    let mut refused = Vec::new();
    for (_, text) in MANIFESTS {
        refused.extend(violations(&parsed(text)));
    }
    assert!(refused.is_empty(), "layer violations:\n{}", refused.join("\n"));
}

fn refused(own: &str, sections: &str, expected: &str) {
    let text = format!("[package]\nname = \"{own}\"\n{sections}");
    let found = violations(&parsed(&text));
    assert!(
        found.iter().any(|why| why.contains(expected)),
        "expected a violation containing `{expected}`, got {found:?}"
    );
}

fn allowed(own: &str, sections: &str) {
    let text = format!("[package]\nname = \"{own}\"\n{sections}");
    let found = violations(&parsed(&text));
    assert!(found.is_empty(), "expected no violation, got {found:?}");
}

const EDRL: &str = "euhedral-inference-edrl";
const ENGINE: &str = "euhedral-inference-engine";
const TOKENIZER: &str = "euhedral-inference-tokenizer";
const CUDA: &str = "euhedral-inference-cuda";

#[test]
fn an_upward_dependency_is_refused() {
    refused(
        EDRL,
        &format!("[dependencies]\n{TOKENIZER} = {{ path = \"../tokenizer\" }}\n"),
        &format!("{EDRL} (layer 1) may not have a dependency on {TOKENIZER} (layer 2): that is a higher layer"),
    );
}

#[test]
fn an_upward_build_dependency_is_refused() {
    refused(
        EDRL,
        &format!("[build-dependencies]\n{TOKENIZER}.workspace = true\n"),
        &format!("may not have a build dependency on {TOKENIZER}"),
    );
}

#[test]
fn an_upward_dev_dependency_is_refused() {
    refused(
        EDRL,
        &format!("[dev-dependencies]\n{ENGINE} = {{ path = \"../engine\" }}\n"),
        &format!("may not have a dev-dependency on {ENGINE} (layer 3)"),
    );
}

#[test]
fn a_same_layer_dependency_is_refused() {
    refused(
        EDRL,
        &format!("[dependencies]\n{CUDA} = {{ path = \"../cuda\" }}\n"),
        "that is the same layer",
    );
}

#[test]
fn an_upward_target_specific_dependency_is_refused() {
    refused(
        EDRL,
        &format!("[target.'cfg(windows)'.dependencies]\n{TOKENIZER} = {{ path = \"../tokenizer\" }}\n"),
        &format!("may not have a dependency (target-specific) on {TOKENIZER}"),
    );
    refused(
        EDRL,
        &format!("[target.'cfg(unix)'.dev-dependencies]\n{ENGINE} = {{ path = \"../engine\" }}\n"),
        &format!("may not have a dev-dependency (target-specific) on {ENGINE}"),
    );
}

#[test]
fn an_upward_dotted_dependency_table_is_refused() {
    refused(
        EDRL,
        &format!("[dependencies.{TOKENIZER}]\npath = \"../tokenizer\"\n"),
        &format!("may not have a dependency on {TOKENIZER}"),
    );
}

#[test]
fn a_renamed_upward_dependency_is_refused_by_its_package() {
    refused(
        EDRL,
        &format!("[dependencies]\ntok = {{ package = \"{TOKENIZER}\", path = \"../tokenizer\" }}\n"),
        &format!("may not have a dependency on {TOKENIZER}"),
    );
    refused(
        EDRL,
        &format!("[dev-dependencies.tok]\npackage = \"{ENGINE}\"\npath = \"../engine\"\n"),
        &format!("may not have a dev-dependency on {ENGINE}"),
    );
}

#[test]
fn an_upward_feature_edge_is_refused() {
    refused(
        EDRL,
        &format!("[features]\nwide = [\n    \"{TOKENIZER}/fast\", # comment\n]\n"),
        &format!("may not have a feature on {TOKENIZER}"),
    );
    refused(
        EDRL,
        &format!("[features]\nwide = [\"{ENGINE}?/fast\"]\n"),
        &format!("may not have a feature on {ENGINE}"),
    );
}

#[test]
fn a_feature_edge_through_a_rename_is_refused_by_its_package() {
    refused(
        EDRL,
        &format!(
            "[dependencies]\ntok = {{ package = \"{TOKENIZER}\", path = \"../tokenizer\", optional = true }}\n[features]\nwide = [\"tok/fast\"]\n"
        ),
        &format!("may not have a feature on {TOKENIZER}"),
    );
}

#[test]
fn a_crate_depending_on_itself_is_refused_outside_dev_dependencies() {
    refused(
        EDRL,
        &format!("[dependencies]\n{EDRL} = {{ path = \".\" }}\n"),
        "that is the same layer",
    );
    refused(
        EDRL,
        &format!("[build-dependencies]\n{EDRL} = {{ path = \".\" }}\n"),
        "may not have a build dependency",
    );
    refused(
        EDRL,
        &format!("[features]\nown = [\"{EDRL}/test-util\"]\n"),
        "may not have a feature",
    );
}

#[test]
fn a_dev_dependency_on_the_crate_itself_is_allowed() {
    allowed(
        EDRL,
        &format!("[dev-dependencies]\n{EDRL} = {{ path = \".\", features = [\"test-util\"] }}\n"),
    );
    allowed(
        EDRL,
        &format!("[target.'cfg(unix)'.dev-dependencies]\n{EDRL} = {{ path = \".\" }}\n"),
    );
}

#[test]
fn a_lower_layer_and_an_external_crate_are_allowed() {
    allowed(
        ENGINE,
        &format!(
            "[dependencies]\n{CUDA} = {{ path = \"../cuda\" }}\neuhedral-core.workspace = true\nlog.workspace = true\n[features]\noracles = [\"{CUDA}/test-oracles\", \"euhedral-gpu/fake\"]\n"
        ),
    );
}

#[test]
fn a_tool_with_a_workspace_edge_is_refused() {
    refused(
        "bazel-gen",
        &format!("[dependencies]\n{EDRL} = {{ path = \"../../crates/edrl\" }}\n"),
        &format!("bazel-gen is a repository tool: it may not have a dependency on {EDRL}"),
    );
    refused(
        "xtask",
        "[dev-dependencies]\nxtask = { path = \".\" }\n",
        "xtask is a repository tool",
    );
    refused(
        "xtask",
        &format!("[features]\nwide = [\"{EDRL}/test-util\"]\n"),
        "xtask is a repository tool",
    );
}

#[test]
fn a_tool_with_a_rustee_edge_is_refused() {
    refused(
        "xtask",
        "[dependencies]\neuhedral-hashing.workspace = true\n",
        "xtask is a repository tool: it may not have a dependency on euhedral-hashing, a RustEE crate",
    );
    allowed("xtask", "[dependencies]\nserde_json.workspace = true\n");
}

#[test]
fn a_crate_depending_on_a_tool_is_refused() {
    refused(
        EDRL,
        "[dev-dependencies]\nxtask = { path = \"../../xtask\" }\n",
        "xtask: it is a repository tool",
    );
}

#[test]
fn a_crate_placed_nowhere_is_refused() {
    refused(
        "euhedral-inference-unplaced",
        "",
        "is placed in neither LAYERS nor TOOLS",
    );
}

#[test]
fn an_unreadable_manifest_is_refused() {
    for text in [
        "[package]\nname = \"a\"\n[dependencies]\nb = { path = \"x\"\n",
        "[package]\nname = \"a\"\n[dependencies]\nb = \"\"\"x\"\"\"\n",
        "[package]\nname = \"a\"\n[dependencies]\nb = \"x\n",
        "[package]\nname = \"a\"\n[dependencies]\nb\n",
        "[package]\nname = \"a\"\n[dependencies.b.c]\n",
        "[package]\nname = \"a\"\n[target.x]\n",
        "[package]\nname = \"a\"\n[dependencies]\nb = ]\n",
        "[dependencies]\n",
        "dependencies.b = { path = \"x\" }\n[package]\nname = \"a\"\n",
    ] {
        assert!(parse(text, &BTreeMap::new()).is_err(), "expected a refusal of {text:?}");
    }
}

/// A dependency of the edrl crate that is the tokenizer crate under another name, written in `shape`.
fn refused_tokenizer(shape: &str) {
    refused(EDRL, shape, TOKENIZER);
}

#[test]
fn a_rename_by_a_dotted_package_key_is_refused_by_its_package() {
    refused_tokenizer(&format!(
        "[dependencies]\ntok.path = \"../tokenizer\"\ntok.package = \"{TOKENIZER}\"\n"
    ));
}

#[test]
fn a_rename_by_a_quoted_package_key_is_refused_by_its_package() {
    refused_tokenizer(&format!("[dependencies]\ntok = {{ \"package\" = \"{TOKENIZER}\" }}\n"));
}

#[test]
fn a_dependency_written_before_any_table_is_refused_as_unreadable() {
    let text = format!("dependencies.{TOKENIZER} = {{ path = \"../tokenizer\" }}\n[package]\nname = \"{EDRL}\"\n");
    assert!(
        parse(&text, &BTreeMap::new()).is_err(),
        "a key before any table must be refused"
    );
}

#[test]
fn a_workspace_dependency_renamed_in_the_root_is_refused_by_its_package() {
    let root =
        format!("[workspace.dependencies]\ntok = {{ path = \"crates/tokenizer\", package = \"{TOKENIZER}\" }}\n");
    let text = format!("[package]\nname = \"{EDRL}\"\n[dependencies]\ntok.workspace = true\n");
    let found = violations(&parsed_in(&root, &text));
    assert!(found.iter().any(|why| why.contains(TOKENIZER)), "got {found:?}");
    let inline = format!("[package]\nname = \"{EDRL}\"\n[dependencies]\ntok = {{ workspace = true }}\n");
    let found = violations(&parsed_in(&root, &inline));
    assert!(found.iter().any(|why| why.contains(TOKENIZER)), "got {found:?}");
}

#[test]
fn a_crate_with_a_fixed_workspace_set_refuses_another_crate() {
    refused(
        TOKENIZER,
        &format!("[dependencies]\n{SETTINGS} = {{ path = \"../settings\" }}\n"),
        &format!("{TOKENIZER} may not have a dependency on {SETTINGS}: it depends on"),
    );
    refused(
        SERVER,
        &format!("[build-dependencies]\n{ENGINE} = {{ path = \"../engine\" }}\n"),
        &format!("{SERVER} may not have a build dependency on {ENGINE}"),
    );
    refused(
        EDRL,
        &format!("[dev-dependencies]\n{HUB_DEPS} = {{ path = \"../hub-deps\" }}\n"),
        &format!("{EDRL} may not have a dev-dependency on {HUB_DEPS}"),
    );
}

#[test]
fn a_fixed_set_allows_its_members_and_the_test_helpers() {
    allowed(
        MODEL,
        &format!(
            "[dependencies]\n{SETTINGS} = {{ path = \"x\" }}\n{EDRL} = {{ path = \"x\" }}\n{CUDA} = {{ path = \"x\" }}\n[dev-dependencies]\n{TEST_SUPPORT} = {{ path = \"x\" }}\n{TEST_HOST} = {{ path = \"x\" }}\n"
        ),
    );
    allowed(
        EDRL,
        &format!("[dev-dependencies]\n{TEST_SUPPORT} = {{ path = \"x\" }}\n"),
    );
}

#[test]
fn a_helper_crate_as_a_normal_or_build_dependency_is_refused() {
    refused(
        EDRL,
        &format!("[dependencies]\n{TEST_SUPPORT} = {{ path = \"x\" }}\n"),
        "which is a dev-dependency only",
    );
    refused(
        ENGINE,
        &format!("[build-dependencies]\n{TEST_HOST} = {{ path = \"x\" }}\n"),
        "which is a dev-dependency only",
    );
    refused(
        TEST_HOST,
        &format!("[dependencies]\n{EDRL} = {{ path = \"x\" }}\n"),
        &format!("{TEST_HOST} (layer 1) may not have a dependency on {EDRL}"),
    );
}

#[test]
fn a_crate_outside_the_owners_of_an_external_crate_is_refused() {
    for external in ["euhedral-hashing", "euhedral-gpu", "euhedral-net"] {
        for section in ["dependencies", "dev-dependencies", "build-dependencies"] {
            refused(
                SETTINGS,
                &format!("[{section}]\n{external} = \"1\"\n"),
                &format!("may not depend on ['{external}']"),
            );
        }
    }
    allowed(RUNTIME, "[dependencies]\neuhedral-hashing = \"1\"\n");
    refused(
        EDRL,
        "[dependencies]\nsignal-hook = \"1\"\n",
        "may not depend on signal-hook",
    );
    refused(
        EDRL,
        "[dependencies]\nserde_yaml_ng = \"1\"\n",
        "may not depend on serde_yaml_ng",
    );
    allowed(SERVER, "[dependencies]\nsignal-hook = \"1\"\n");
    allowed(SETTINGS, "[dependencies]\nserde_yaml_ng = \"1\"\n");
}

#[test]
fn a_denied_external_crate_is_refused() {
    refused(
        EDRL,
        "[dependencies]\nlevel-zero-sys = \"1\"\n",
        "may not depend on level-zero-sys",
    );
    refused(
        SETTINGS,
        "[build-dependencies]\ncore_affinity = \"1\"\n",
        "may not depend on core_affinity",
    );
    refused(ENGINE, "[dependencies]\nopencl3 = \"1\"\n", "may not depend on opencl3");
    refused(ENGINE, "[dependencies]\nocl = \"1\"\n", "may not depend on ocl");
    allowed(ENGINE, "[dependencies]\nserde_json = \"1\"\n");
}

#[test]
fn the_cuda_crate_refuses_an_external_crate_outside_its_list() {
    refused(
        CUDA,
        "[dependencies]\nserde_json = \"1\"\n",
        &format!("{CUDA} may depend externally only on"),
    );
    allowed(
        CUDA,
        "[dependencies]\nthiserror = \"1\"\nlibloading = \"1\"\neuhedral-gpu = \"1\"\n[dev-dependencies]\nserde_json = \"1\"\n",
    );
}
