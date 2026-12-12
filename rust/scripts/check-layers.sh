#!/usr/bin/env bash
# The layer check: dependencies between the workspace's crates point one way, a few external crates are confined to
# the crates that own them, and the no-wait clippy rules apply to every library crate.
#
#   scripts/check-layers.sh              check the workspace (exit 1 on a violation)
#   scripts/check-layers.sh --self-test  check the workspace, and prove the check fails on planted violations
#
# Part of the merge gate (mise task `rust-layers`, the `Layers` step of rust.yaml). Needs python3; reads
# `cargo metadata` (no build). Crates in the table below that do not exist yet are ignored, so a rule is in force
# before its crate lands; a workspace crate that is not in the table fails the check until it is placed.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v cargo >/dev/null 2>&1; then
    metadata="$(cargo metadata --format-version 1 --no-deps)"
else
    metadata="$(mise exec -- cargo metadata --format-version 1 --no-deps)"
fi

python3 -I - "$@" "$metadata" <<'PY'
import copy
import fnmatch
import json
import os
import sys

SETTINGS = "euhedral-inference-settings"
API_PROTOCOL = "euhedral-inference-api-protocol"
EDRL = "euhedral-inference-edrl"
CUDA = "euhedral-inference-cuda"
HOST_GEMV = "euhedral-inference-host-gemv"
RUNTIME = "euhedral-inference-runtime"
MODEL = "euhedral-inference-model"
TOKENIZER = "euhedral-inference-tokenizer"
ENGINE = "euhedral-inference-engine"
API_SERVER = "euhedral-inference-api-server"
EVAL = "euhedral-inference-eval"
BENCH = "euhedral-inference-bench"
QUANTIZATION = "euhedral-inference-quantization"
QUANTIZE = "euhedral-inference-quantize"
SERVER = "euhedral-inference-server"
TEST_SUPPORT = "test-support"
XTASK = "xtask"
BAZEL_GEN = "bazel-gen"
HUB_DEPS = "euhedral-inference-hub-deps"

# Every edge counts: normal, build and dev dependencies, in every target section. A crate depends only on crates of a
# lower layer; no peers, and no dev-dependency on a higher layer. The one other edge is a dev-dependency on the crate
# itself, which enables its own test features.
#
# crate -> layer.
LAYERS = {
    HUB_DEPS: 0,
    TEST_SUPPORT: 0,
    SETTINGS: 0,
    HOST_GEMV: 0,
    EDRL: 1,
    RUNTIME: 1,
    CUDA: 1,
    TOKENIZER: 2,
    MODEL: 2,
    API_PROTOCOL: 3,
    ENGINE: 3,
    QUANTIZATION: 3,
    API_SERVER: 4,
    EVAL: 4,
    SERVER: 5,
    QUANTIZE: 5,
    BENCH: 5,
}
# Repository tools: outside the layers, they depend on no crate of the workspace and on no RustEE crate, and no crate
# depends on them.
TOOLS = {XTASK, BAZEL_GEN}

# Edges that predate the layers and are allowed until the change that removes them: (crate, dependency) -> the kinds
# of dependency it covers (None is a normal dependency). Each entry is deleted when its condition holds.
TEMPORARY = {
    # Deleted when the engine no longer dev-depends on the bench crate.
    (ENGINE, BENCH): {"dev"},
    # Deleted when quantization no longer depends on the engine.
    (QUANTIZATION, ENGINE): {None},
    # Deleted when quantization no longer depends on the API protocol.
    (QUANTIZATION, API_PROTOCOL): {None},
}
# Crates whose normal and build dependencies on workspace crates are exactly a fixed set (below the layer rule): the
# crates with none, and those whose full set is fixed. Their dev-dependencies may name only the crate itself and
# test-support (which the layer rule refuses for a layer-0 crate).
WORKSPACE_DEPS = {
    HUB_DEPS: set(),
    TEST_SUPPORT: set(),
    SETTINGS: set(),
    HOST_GEMV: set(),
    EDRL: set(),
    CUDA: set(),
    TOKENIZER: {EDRL, RUNTIME},
    MODEL: {SETTINGS, EDRL, CUDA},
    SERVER: {SETTINGS, RUNTIME, API_SERVER},
}
# Crates that no crate may depend on except as a dev-dependency.
DEV_ONLY = {TEST_SUPPORT}
# Binaries: their main thread may block, so they do not carry the no-wait clippy.toml. Every other crate does.
BINARIES = {BENCH, QUANTIZE, SERVER, XTASK, BAZEL_GEN}

# external crate -> crates that may depend on it.
RUSTEE = {
    "euhedral-core",
    "euhedral-data-structures",
    "euhedral-gpu",
    "euhedral-graph",
    "euhedral-hardware-utils",
    "euhedral-hashing",
    "euhedral-io",
    "euhedral-memory",
    "euhedral-net",
}
RUSTEE_OWNERS = {RUNTIME, CUDA, MODEL, ENGINE, QUANTIZATION, API_SERVER, EVAL, SERVER, QUANTIZE, BENCH}
# Configuration is parsed in one place.
YAML = "serde_yaml_ng"
YAML_OWNERS = {SETTINGS}
# Signal handling belongs to the server binary: nothing else installs handlers.
SIGNALS = "signal-hook"
SIGNALS_OWNERS = {SERVER}
# crate -> the only external crates it may depend on.
EXTERNAL_ONLY = {CUDA: {"euhedral-data-structures", "euhedral-gpu", "euhedral-graph", "euhedral-io", "libloading", "thiserror"}}
# External crates no crate may depend on (glob patterns), with the rule each protects.
DENIED = {
    "level-zero*": "hardware agnosticism: no Intel iGPU-specific code; integrated-GPU compute goes through a "
                   "vendor-neutral API chosen at run time",
    "opencl3": "hardware agnosticism: no OpenCL; compute goes through CUDA or a vendor-neutral API",
    "ocl": "hardware agnosticism: no OpenCL; compute goes through CUDA or a vendor-neutral API",
    "core_affinity": "worker CPUs are never pinned or restricted; RustEE places the threads",
}

CANONICAL = "clippy-no-wait.toml"


def errors_before(errors, name, dep):
    """Whether the layer or dev-only rule already refused the edge from `name` to `dep`."""
    return any(e.startswith(name) and f" on {dep}" in e for e in errors)


def check(meta, clippy_texts):
    errors = []
    names = {p["name"] for p in meta["packages"]}
    for p in meta["packages"]:
        name = p["name"]
        tool = name in TOOLS
        if not tool and name not in LAYERS:
            errors.append(f"{name} is not in the layer table of scripts/check-layers.sh: place it")
            continue
        edges = [d for d in p["dependencies"] if d.get("kind") in (None, "build", "dev")]
        normal = {d["name"] for d in edges if d.get("kind") in (None, "build")}
        external = {n for n in normal if n not in names}

        for d in edges:
            dep, kind = d["name"], d.get("kind")
            how = "a dev-dependency" if kind == "dev" else "a build dependency" if kind == "build" else "a dependency"
            if dep not in names:
                if tool and dep in RUSTEE:
                    errors.append(f"{name} is a repository tool: it may not depend on {dep}")
                if dep in RUSTEE and name not in RUSTEE_OWNERS and not tool:
                    errors.append(f"{name} may not depend on ['{dep}']: only {sorted(RUSTEE_OWNERS)} do")
                continue
            if tool:
                errors.append(f"{name} is a repository tool: it may not depend on {dep}")
                continue
            if dep in TOOLS:
                errors.append(f"{name} may not depend on {dep}: it is a repository tool")
                continue
            if dep not in LAYERS:
                continue  # the entry of that crate reports it
            if dep == name and kind == "dev":
                continue
            if kind in TEMPORARY.get((name, dep), ()):
                continue
            if LAYERS[dep] >= LAYERS[name]:
                relation = "the same layer" if LAYERS[dep] == LAYERS[name] else "a higher layer"
                errors.append(f"{name} (layer {LAYERS[name]}) may not have {how} on {dep} (layer {LAYERS[dep]}): "
                              f"that is {relation}, and a crate depends only on lower layers")
            if kind != "dev" and dep in DEV_ONLY:
                errors.append(f"{name} depends on {dep}, which is a dev-dependency only")
            permitted = WORKSPACE_DEPS.get(name, set()) | ({TEST_SUPPORT} if kind == "dev" else set())
            if name in WORKSPACE_DEPS and dep not in permitted and not errors_before(errors, name, dep):
                allowed = sorted(permitted) or "no workspace crate"
                errors.append(f"{name} may not have {how} on {dep}: it depends on {allowed} only")

        if YAML in normal and name not in YAML_OWNERS:
            errors.append(f"{name} may not depend on {YAML}: configuration is parsed in {SETTINGS} only")
        if SIGNALS in normal and name not in SIGNALS_OWNERS:
            errors.append(f"{name} may not depend on {SIGNALS}: only the server binary installs signal handlers")
        for pattern, why in DENIED.items():
            for denied in sorted(n for n in external if fnmatch.fnmatchcase(n, pattern)):
                errors.append(f"{name} may not depend on {denied}: {why}")
        if name in EXTERNAL_ONLY and external - EXTERNAL_ONLY[name]:
            errors.append(f"{name} may depend externally only on {sorted(EXTERNAL_ONLY[name])}, "
                          f"has {sorted(external - EXTERNAL_ONLY[name])}")

        if name not in BINARIES:
            text = clippy_texts.get(name)
            if text is None:
                errors.append(f"{name} has no clippy.toml (the no-wait rules)")
            elif text != clippy_texts["__canonical__"]:
                errors.append(f"{name}'s clippy.toml differs from {CANONICAL}")
    return errors


def clippy_for(meta):
    texts = {"__canonical__": open(CANONICAL).read()}
    for p in meta["packages"]:
        f = os.path.join(os.path.dirname(p["manifest_path"]), "clippy.toml")
        if os.path.exists(f):
            texts[p["name"]] = open(f).read()
    return texts


def add_dependency(meta, crate, dependency, kind=None, target=None):
    for p in meta["packages"]:
        if p["name"] == crate:
            p["dependencies"].append({"name": dependency, "kind": kind, "target": target})
            return
    raise SystemExit(f"self-test: {crate} is missing from the workspace")


def self_test(meta, texts):
    # (description, edited metadata, edited clippy texts, a phrase the errors must contain)
    cases = []

    def plant(description, phrase, edge=None, text=None):
        planted, planted_texts = copy.deepcopy(meta), dict(texts)
        if edge:
            add_dependency(planted, *edge)
        if text:
            crate, value = text
            planted_texts[crate] = value
            if value is None:
                del planted_texts[crate]
        cases.append((description, planted, planted_texts, phrase))

    plant("an upward dependency", f"{EDRL} (layer 1) may not have a dependency on {TOKENIZER} (layer 2)",
          edge=(EDRL, TOKENIZER))
    plant("an upward build dependency", f"{EDRL} (layer 1) may not have a build dependency on {TOKENIZER}",
          edge=(EDRL, TOKENIZER, "build"))
    plant("an upward target-specific dependency", f"{SETTINGS} (layer 0) may not have a dependency on {CUDA}",
          edge=(SETTINGS, CUDA, None, "cfg(windows)"))
    plant("a same-layer dependency", f"{EDRL} (layer 1) may not have a dependency on {CUDA} (layer 1): that is the same layer",
          edge=(EDRL, CUDA))
    plant("a same-layer dev-dependency", f"{SETTINGS} (layer 0) may not have a dev-dependency on {HOST_GEMV}",
          edge=(SETTINGS, HOST_GEMV, "dev"))
    plant("an upward dev-dependency", f"{EDRL} (layer 1) may not have a dev-dependency on {ENGINE} (layer 3): that is a higher layer",
          edge=(EDRL, ENGINE, "dev"))
    plant("a dependency of a crate on itself", f"{EDRL} (layer 1) may not have a dependency on {EDRL}", edge=(EDRL, EDRL))
    plant("a build dependency of a crate on itself", f"{EDRL} (layer 1) may not have a build dependency on {EDRL}",
          edge=(EDRL, EDRL, "build"))
    for crate, dependency in ((CUDA, SETTINGS), (CUDA, HUB_DEPS), (EDRL, SETTINGS), (EDRL, HUB_DEPS)):
        for kind, how in ((None, "a dependency"), ("build", "a build dependency"), ("dev", "a dev-dependency")):
            plant(f"{crate} with {how} on {dependency}", f"{crate} may not have {how} on {dependency}",
                  edge=(crate, dependency, kind))
    plant("tokenizer depending on settings", f"{TOKENIZER} may not have a dependency on {SETTINGS}",
          edge=(TOKENIZER, SETTINGS))
    plant("server depending on the engine", f"{SERVER} may not have a dependency on {ENGINE}", edge=(SERVER, ENGINE))
    plant("server build-depending on the engine", f"{SERVER} may not have a build dependency on {ENGINE}",
          edge=(SERVER, ENGINE, "build"))
    plant("quantization build-depending on the engine (the exemption is a normal dependency)",
          f"{QUANTIZATION} (layer 3) may not have a build dependency on {ENGINE}", edge=(QUANTIZATION, ENGINE, "build"))
    plant("quantization dev-depending on the engine", f"{QUANTIZATION} (layer 3) may not have a dev-dependency on {ENGINE}",
          edge=(QUANTIZATION, ENGINE, "dev"))
    plant("quantization build-depending on the API protocol",
          f"{QUANTIZATION} (layer 3) may not have a build dependency on {API_PROTOCOL}",
          edge=(QUANTIZATION, API_PROTOCOL, "build"))
    plant("a dependency on a tool", f"{EDRL} may not depend on {XTASK}: it is a repository tool", edge=(EDRL, XTASK))
    plant("a tool depending on a workspace crate", f"{BAZEL_GEN} is a repository tool: it may not depend on {SETTINGS}",
          edge=(BAZEL_GEN, SETTINGS, "dev"))
    plant("a tool depending on a RustEE crate", f"{XTASK} is a repository tool: it may not depend on euhedral-hashing",
          edge=(XTASK, "euhedral-hashing"))
    plant("a denied crate (level-zero)", "may not depend on level-zero-sys", edge=(EDRL, "level-zero-sys"))
    plant("a denied crate (core_affinity)", "may not depend on core_affinity", edge=(SETTINGS, "core_affinity"))
    plant("an engine normal dependency on bench (the exemption is for a dev-dependency)",
          f"{ENGINE} (layer 3) may not have a dependency on {BENCH}", edge=(ENGINE, BENCH))
    plant("an engine build dependency on bench", f"{ENGINE} (layer 3) may not have a build dependency on {BENCH}",
          edge=(ENGINE, BENCH, "build"))
    plant("an engine dev-dependency on quantize (the exemption names bench)",
          f"{ENGINE} (layer 3) may not have a dev-dependency on {QUANTIZE}", edge=(ENGINE, QUANTIZE, "dev"))
    plant("an engine dev-dependency on quantization (the same layer)",
          f"{ENGINE} (layer 3) may not have a dev-dependency on {QUANTIZATION}", edge=(ENGINE, QUANTIZATION, "dev"))
    plant("a quantization dependency on the API server (the exemption names engine and the API protocol)",
          f"{QUANTIZATION} (layer 3) may not have a dependency on {API_SERVER}", edge=(QUANTIZATION, API_SERVER))
    plant("a quantization dependency on bench", f"{QUANTIZATION} (layer 3) may not have a dependency on {BENCH}",
          edge=(QUANTIZATION, BENCH))
    plant("an API protocol dependency on the engine (the exemption is quantization's)",
          f"{API_PROTOCOL} (layer 3) may not have a dependency on {ENGINE}", edge=(API_PROTOCOL, ENGINE))
    plant("an engine dependency on the API protocol", f"{ENGINE} (layer 3) may not have a dependency on {API_PROTOCOL}",
          edge=(ENGINE, API_PROTOCOL))
    plant("test-support as a normal dependency", "dev-dependency only", edge=(EDRL, TEST_SUPPORT))
    plant("signal-hook outside the server", f"may not depend on {SIGNALS}", edge=(EDRL, SIGNALS))
    plant("serde_yaml_ng outside settings", f"may not depend on {YAML}", edge=(EDRL, YAML))
    for rustee in sorted(RUSTEE):
        plant(f"{rustee} outside its owners", f"may not depend on ['{rustee}']", edge=(SETTINGS, rustee))
        plant(f"{rustee} as a dev-dependency outside its owners", f"may not depend on ['{rustee}']",
              edge=(SETTINGS, rustee, "dev"))
    plant("an extra external crate in cuda", f"{CUDA} may depend externally only on", edge=(CUDA, "serde_json"))
    plant("a drifted clippy.toml", f"{EDRL}'s clippy.toml differs", text=(EDRL, texts["__canonical__"] + "\n# drift\n"))
    plant("a missing clippy.toml", f"{SETTINGS} has no clippy.toml", text=(SETTINGS, None))
    unplaced = copy.deepcopy(meta)
    unplaced["packages"].append({"name": "euhedral-inference-unplaced", "dependencies": [],
                                 "manifest_path": "/nonexistent/Cargo.toml"})
    cases.append(("a crate missing from the table", unplaced, dict(texts), "is not in the layer table"))

    ok = True
    for description, planted, planted_texts, phrase in cases:
        found = check(planted, planted_texts)
        if not any(phrase in e for e in found):
            print(f"self-test: NOT caught: {description} (expected {phrase!r}, got {found})", file=sys.stderr)
            ok = False
    # What the table allows: a dev-dependency on a lower layer, on the crate itself, and on an external crate; and each
    # temporary edge in the kind it covers. The result stays that of the unmodified workspace.
    allowed = (
        (EDRL, TEST_SUPPORT, "dev", "a dev-dependency on a lower layer"),
        (EDRL, EDRL, "dev", "a dev-dependency on the crate itself"),
        (SETTINGS, "serde_json", "dev", "a dev-dependency on an external crate"),
        (ENGINE, BENCH, "dev", "the engine's dev-dependency on bench"),
        (QUANTIZATION, ENGINE, None, "quantization's dependency on the engine"),
        (QUANTIZATION, API_PROTOCOL, None, "quantization's dependency on the API protocol"),
    )
    for crate, dependency, kind, description in allowed:
        planted = copy.deepcopy(meta)
        add_dependency(planted, crate, dependency, kind)
        if check(planted, texts) != check(meta, texts):
            print(f"self-test: {description} changed the result", file=sys.stderr)
            ok = False
    # The unmodified workspace passes, and a table entry for an absent crate is ignored.
    if check(meta, texts):
        print("self-test: the unmodified workspace fails", file=sys.stderr)
        ok = False
    print("self-test:", f"all {len(cases)} planted violations are caught" if ok else "FAILED", file=sys.stderr)
    return ok


meta = json.loads(sys.argv[-1])
texts = clippy_for(meta)
errors = check(meta, texts)
for e in errors:
    print("layer check:", e, file=sys.stderr)

if "--self-test" in sys.argv[1:-1] and not self_test(meta, texts):
    sys.exit(2)

if errors:
    sys.exit(1)
print("layer check: ok", file=sys.stderr)
PY
