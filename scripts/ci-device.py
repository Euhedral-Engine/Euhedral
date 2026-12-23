#!/usr/bin/env python3
"""Runs the device tests of one CI group through Bazel and fails a run that skipped a test.

  ci-device.py run GROUP
      Runs `bazel test --config=gpu` on each target of the group, one invocation per target, and stops at the first
      failure. BAZEL_FLAGS (split like a shell line) is added to every invocation. The run fails when Bazel fails, when a
      target ran no test, or when a test printed `skipped:` and the line names none of ALLOWED_SKIPS.
  ci-device.py check
      Fails unless every module of the engine's device binary is in exactly one engine group, and unless every Bazel target
      tagged `gpu` is in a group or in LEFT_OUT (and none is in both).
  ci-device.py groups
      Prints the groups and their targets.
  ci-device.py labels
      Prints every target of the groups once, for the build that warms the cache before the groups run.

A group is a list of (label, modules); no modules means the whole target. The engine binary is one target shared by the
seven engine groups, which pick their tests by module (a libtest filter is a substring, so a module whose name ends with
another group's module name is skipped by name).
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATES = ROOT / "rust/crates"
ENGINE_DEVICE = "//rust/crates/engine:device_test"
ENGINE_MODULES = ROOT / "rust/crates/engine/tests/device/main.rs"

# The modules whose tests use the card without an engine of the model (the rig tests, with a reduced model), and the
# modules that start engines, by the settings they start with.
RIG_MODULES = [
    "batched", "bf16", "capture", "capture_exact", "flash", "formats", "formats_oracle", "prefix_copy", "retire",
    "stages", "state",
]
SMALL_ENGINE_MODULES = ["constraint", "hidden", "reserve", "sampled_mtp"]
# The modules that load the model with a long context, in three groups so that no job runs for long: the generation
# tests, the tests of a start, a fault and a close, and the tests of the speculative layer and the prefix cache.
BIG_ENGINE_MODULES = ["generation"]
LIFECYCLE_ENGINE_MODULES = ["cancel", "capture_fault", "composite", "loader"]
PREFIX_ENGINE_MODULES = ["mtp", "prefix_mtp", "prefix_restore"]
# The modules that load the dflash2 artifact (the second model on the card), and the cut-invariance module, which loads it
# and the RCO one and has a job of its own: each of its tests starts an engine of its own settings.
DFLASH2_ENGINE_MODULES = ["dflash2", "prefix_dflash2"]
CUTS_ENGINE_MODULES = ["cut_invariance"]

GROUPS = {
    "kernels": [
        ("//rust/crates/cuda:gpu_test", None),
        ("//rust/crates/cuda:kernels_gpu_test", None),
        ("//rust/crates/cuda:math_gpu_test", None),
        ("//rust/crates/quantization:kernels_gpu_test", None),
    ],
    # The quantization kernels' numbers, on the card with the CUDA math libraries and the GPTQ fixture. One target at a
    # time, each measured alone (host and card peak, run): gptq 2.3G and 2.3G, 25 s; trellis 1.9G and 0.5G, 14 s;
    # trellis_quantizer 3.1G and 3.4G, 26 s; training 1.6G and 0.7G, 7 s; drafter 1.6G and 1.0G, 9 s; train_lane,
    # score and calibrate together 2.5G and 1.5G, 19 s. Ask 4G of host memory, 5G of the card and 300 s for the group.
    "quantization": [
        ("//rust/crates/quantization:gptq_gpu_test", None),
        ("//rust/crates/quantization:trellis_gpu_test", None),
        ("//rust/crates/quantization:trellis_quantizer_gpu_test", None),
        ("//rust/crates/quantization:training_gpu_test", None),
        ("//rust/crates/quantization:drafter_gpu_test", None),
        ("//rust/crates/quantization:train_lane_gpu_test", None),
        ("//rust/crates/quantization:score_gpu_test", None),
        ("//rust/crates/quantization:calibrate_gpu_test", None),
    ],
    "servers": [
        ("//rust/crates/api-server:engine_constraint_device_test", None),
        ("//rust/crates/api-server:engine_device_test", None),
        ("//rust/crates/server:engine_device_test", None),
        ("//rust/crates/tokenizer:prompt_sizes_test", None),
        ("//rust/crates/tokenizer:real_vocabulary_test", None),
    ],
    "engine-rig": [
        ("//rust/crates/engine:staging_plan_device_test", None),
        (ENGINE_DEVICE, RIG_MODULES),
    ],
    "engine-small": [(ENGINE_DEVICE, SMALL_ENGINE_MODULES)],
    "engine-big": [(ENGINE_DEVICE, BIG_ENGINE_MODULES)],
    "engine-lifecycle": [(ENGINE_DEVICE, LIFECYCLE_ENGINE_MODULES)],
    "engine-prefix": [(ENGINE_DEVICE, PREFIX_ENGINE_MODULES)],
    "engine-draft": [(ENGINE_DEVICE, DFLASH2_ENGINE_MODULES)],
    "engine-cuts": [(ENGINE_DEVICE, CUTS_ENGINE_MODULES)],
}

# The Bazel targets tagged `gpu` that no group runs, each with its reason.
LEFT_OUT = {
    "//rust/crates/quantization:trellis_range_gpu_test": (
        "checks that a real artifact's activations fit FP16: it needs the BF16 checkpoint and calibration tokens, and "
        "runs when an artifact is calibrated"
    ),
    "//rust/crates/quantization:forward_gpu_test": (
        "its rig compiles all 16 engine modules for each test (about 89 s), and four of its six tests need a "
        "checkpoint CI does not hold"
    ),
    "//rust/crates/eval:generate_gpu_test": "loads the 27B model for two assertions that an engine device test can make",
    "//rust/crates/eval:reference_gpu_test": "loads the 27B model; the file and resume behavior is a host test",
}

# A test that prints `skipped:` (or `skipped,` after what it skipped) did not run. These lines are expected: two
# measurements run only when the variable that selects them is set.
ALLOWED_SKIPS = (
    "EUHEDRAL_HIDDEN_SEQUENCES",
    "EUHEDRAL_RATES_SEQUENCES",
)

SKIPPED = re.compile(r"skipped[:,] .*")
STARTED = re.compile(r"\btest (\w+)::")
PASSED = re.compile(r"test result: \w+\. (\d+) passed")


def engine_modules(source=None):
    """The test modules the engine's device binary declares in its `main.rs`: every `mod` but the shared helpers, which
    are included with a `#[path]`."""
    lines = (source or ENGINE_MODULES).read_text().splitlines()
    return [
        match.group(1)
        for index, line in enumerate(lines)
        if (match := re.match(r"mod (\w+);", line)) and not lines[index - 1].startswith("#[path")
    ]


def filters(modules, every_module):
    """The libtest arguments that select `modules` of a binary with `every_module`: a filter for each, and a skip for
    each other module whose name ends with one of theirs (its tests would match the filter by substring)."""
    chosen = set(modules)
    skips = sorted(
        other for other in set(every_module) - chosen if any(other.endswith(f"_{name}") for name in chosen)
    )
    return [f"--test_arg={name}::" for name in modules] + [f"--test_arg=--skip={other}::" for other in skips]


def problems(output, modules=None):
    """Why the output of one `bazel test` run of one target is not a pass, one line each (empty when it is). With
    `modules`, each of them must have started a test: a filter that matches nothing passes with the tests of the others."""
    found = []
    for line in sorted({match.group(0) for match in SKIPPED.finditer(output)}):
        if not any(allowed in line for allowed in ALLOWED_SKIPS):
            found.append(f"a test skipped, and device tests must run: {line}")
    if sum(int(count) for count in PASSED.findall(output)) == 0:
        found.append("the target ran no test")
    started = set(STARTED.findall(output))
    for module in modules or []:
        if module not in started:
            found.append(f"the module {module} ran no test")
    return found


def skip_counts(output):
    """Each `skipped:` line of the output with the number of its occurrences."""
    lines = [match.group(0) for match in SKIPPED.finditer(output)]
    return {line: lines.count(line) for line in sorted(set(lines))}


def run_target(label, modules):
    command = ["bazel", "test", "--config=gpu", *shlex.split(os.environ.get("BAZEL_FLAGS", "")), label]
    if modules is not None:
        command += filters(modules, engine_modules())
    print("+ " + shlex.join(command), flush=True)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in process.stdout:
        sys.stdout.write(line)
        lines.append(line)
    status = process.wait()
    output = "".join(lines)
    for line, count in skip_counts(output).items():
        print(f"{count:4} {line}", flush=True)
    if status != 0:
        sys.exit(f"ci-device.py: {label} failed (bazel exit {status})")
    found = problems(output, modules)
    if found:
        sys.exit("\n".join(f"ci-device.py: {label}: {why}" for why in found))


def run(group):
    if group not in GROUPS:
        sys.exit(f"ci-device.py: no group {group}; groups: {', '.join(GROUPS)}")
    for label, modules in GROUPS[group]:
        run_target(label, modules)


def gpu_targets(crates=None):
    """The labels of the Bazel targets tagged `gpu`, read from the BUILD files under `crates`."""
    found = set()
    for build in sorted((crates or CRATES).glob("*/BUILD.bazel")):
        for rule in re.findall(r"^\w+\(\n(.*?)^\)", build.read_text(), re.MULTILINE | re.DOTALL):
            tags = re.search(r"^    tags = \[(.*?)\]", rule, re.MULTILINE | re.DOTALL)
            name = re.search(r'^    name = "([^"]+)"', rule, re.MULTILINE)
            if tags and name and '"gpu"' in tags.group(1):
                found.add(f"//rust/crates/{build.parent.name}:{name.group(1)}")
    return found


def target_problems(targets, groups, left_out):
    """Why the `gpu` `targets` are not all accounted for, one line each: a target in no group and not left out, a target
    both in a group and left out, and a grouped or left-out label that is no `gpu` target."""
    grouped = {label for entries in groups.values() for label, _ in entries}
    found = [f"{label} is tagged gpu and is in no group and not in LEFT_OUT" for label in sorted(targets - grouped - set(left_out))]
    found += [f"{label} is in a group and in LEFT_OUT" for label in sorted(grouped & set(left_out))]
    found += [f"a group runs {label}, which is no target tagged gpu" for label in sorted(grouped - targets)]
    found += [f"LEFT_OUT names {label}, which is no target tagged gpu" for label in sorted(set(left_out) - targets)]
    return found


def check():
    claimed = {}
    for name in ("engine-rig", "engine-small", "engine-big", "engine-lifecycle", "engine-prefix", "engine-draft", "engine-cuts"):
        for _, modules in GROUPS[name]:
            for module in modules or []:
                if module in claimed:
                    sys.exit(f"ci-device.py: module {module} is in the groups {claimed[module]} and {name}")
                claimed[module] = name
    declared = set(engine_modules())
    if declared != set(claimed):
        sys.exit(
            f"ci-device.py: modules in no engine group: {sorted(declared - set(claimed))}; "
            f"groups naming no module: {sorted(set(claimed) - declared)}"
        )
    found = target_problems(gpu_targets(), GROUPS, LEFT_OUT)
    if found:
        sys.exit("\n".join(f"ci-device.py: {why}" for why in found))


def main():
    arguments = sys.argv[1:]
    if len(arguments) == 2 and arguments[0] == "run":
        run(arguments[1])
    elif arguments == ["check"]:
        check()
    elif arguments == ["groups"]:
        for name, targets in GROUPS.items():
            print(name, *[label for label, _ in targets])
    elif arguments == ["labels"]:
        print(*sorted({label for targets in GROUPS.values() for label, _ in targets}))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
