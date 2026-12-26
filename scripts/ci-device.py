#!/usr/bin/env python3
"""Runs the device tests of one CI card job through Bazel in one invocation and fails a run that skipped a test.

  ci-device.py run JOB
      Runs `bazel test --config=gpu` once on every target of the job's groups, one test at a time, with the flags of
      `flags` and BAZEL_FLAGS (split like a shell line). The run fails when Bazel fails, when a target ran no test, when a test
      printed `skipped:`, or when a module of a group ran no test, and it refuses to start when a variable a group needs is unset. CARD_GROUPS
      (group names split on spaces) limits the run to those groups of the job.
  ci-device.py check
      Fails unless the table is consistent: every job's groups exist, every group is in exactly one job, every module of
      each device binary is in exactly one group, and every Bazel target tagged `gpu` is in a group or in `left_out` (and
      none is in both).
  ci-device.py groups
      Prints the jobs with their groups and the groups with their targets.
  ci-device.py flags
      Prints the disk cache flags of the run: the repository's shared store, for a pull request (the EVENT variable) and
      only when /cache is a writable directory. Every Bazel command of a card job and of the build before it carries them.
  ci-device.py labels
      Prints every target of the groups once, for the build that makes the outputs the card jobs reuse.

The table is `scripts/ci-device-groups.json`; `rust/tools/bazel-gen` reads it too and writes, in the package of each group's
binary, one test target per group that runs that one binary on the group's modules (`device_<group>_test`). A group is its
`targets` (run whole) and, when it has a `binary`, that target of its modules.
"""

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "scripts/ci-device-groups.json"
CRATES = ROOT / "rust/crates"
TEST_LOGS = ROOT / "bazel-testlogs"
# The pull requests' store of the repository, which the runner mounts at /cache and only for a pull request's job; the build
# job and the card jobs of a run read and fill it. A card test is `external` and `no-cache`, so no test result enters it.
CACHE_DIR = Path("/cache")
DISK_CACHE_MAX = "30G"

# A test that prints `skipped:` (or `skipped,` after what it skipped) did not run: every such line fails the run. A count
# (`skipped: 0` in the prefix cache's statistics) is no skip.
SKIPPED = re.compile(r"skipped(?:, .*|: (?!\d+, failed: \d+, evictions: \d+, restores: \d+).*)")
STARTED = re.compile(r"\btest (\w+)::")
PASSED = re.compile(r"test result: \w+\. (\d+) passed")


def load_table(path=TABLE):
    return json.loads(Path(path).read_text())


def wrapper_label(binary, group):
    """The test target of `group` that runs `binary` on the group's modules; bazel-gen writes it by the same rule."""
    package = binary.partition(":")[0]
    return f"{package}:device_{group.replace('-', '_')}_test"


def group_targets(table, name):
    """The (label, modules) pairs of a group: its whole targets, then its binary's target of its modules."""
    group = table["groups"][name]
    pairs = [(label, None) for label in group["targets"]]
    if "binary" in group:
        pairs.append((wrapper_label(group["binary"], name), group["modules"]))
    return pairs


def job_targets(table, job, only=None):
    """The targets of the job's groups; with `only` (a list of group names), of those groups alone."""
    names = [name for name in table["jobs"][job] if only is None or name in only]
    return [pair for name in names for pair in group_targets(table, name)]


def missing_needs(table, job, environment, only=None):
    """Why the run cannot start, one line each: a variable that a group of the job needs (its `needs`) and the environment
    leaves unset or empty. A card job fails on it before it builds anything; a test would skip."""
    names = [name for name in table["jobs"][job] if only is None or name in only]
    return [
        f"the group {name} needs {variable}, which is not set"
        for name in names
        for variable in table["groups"][name].get("needs", [])
        if not environment.get(variable)
    ]


def declared_modules(source):
    """The test modules a device binary declares in its root file: every `mod` but the shared helpers, which are included
    with a `#[path]`."""
    lines = Path(source).read_text().splitlines()
    return [
        match.group(1)
        for index, line in enumerate(lines)
        if (match := re.match(r"mod (\w+);", line)) and not lines[index - 1].startswith("#[path")
    ]


def table_problems(table, declared):
    """Why the table is not a partition of the card's tests, one line each (empty when it is). `declared` maps each binary
    to the modules its root file declares."""
    found = []
    groups = table["groups"]
    owner = {}
    for job, names in table["jobs"].items():
        for name in names:
            if name not in groups:
                found.append(f"job {job} names the group {name}, which is not defined")
            elif name in owner:
                found.append(f"group {name} is in the jobs {owner[name]} and {job}")
            else:
                owner[name] = job
    for name in groups:
        if name not in owner:
            found.append(f"group {name} is in no job")
    claimed = {}
    for name, group in groups.items():
        binary = group.get("binary")
        if binary is None:
            if group.get("modules"):
                found.append(f"group {name} has modules and no binary")
            continue
        if binary not in table["binaries"]:
            found.append(f"group {name} names the binary {binary}, which is not in `binaries`")
            continue
        if not group.get("modules"):
            found.append(f"group {name} names the binary {binary} and no module")
        for module in group.get("modules", []):
            if (binary, module) in claimed:
                found.append(f"module {module} of {binary} is in the groups {claimed[(binary, module)]} and {name}")
            claimed[(binary, module)] = name
    for binary in table["binaries"]:
        mine = {module for (other, module) in claimed if other == binary}
        every = set(declared[binary])
        if every - mine:
            found.append(f"modules of {binary} in no group: {sorted(every - mine)}")
        if mine - every:
            found.append(f"groups naming modules {binary} does not declare: {sorted(mine - every)}")
    return found


def problems(output, modules=None):
    """Why the log of one test target is not a pass, one line each (empty when it is). With `modules`, each of them must
    have started a test: a filter that matches nothing passes with the tests of the others."""
    found = []
    for line in sorted({match.group(0) for match in SKIPPED.finditer(output)}):
        found.append(f"a test skipped, and device tests must run: {line}")
    if passed_count(output) == 0:
        found.append("the target ran no test")
    started = set(STARTED.findall(output))
    for module in modules or []:
        if module not in started:
            found.append(f"the module {module} ran no test")
    return found


def passed_count(output):
    """The number of tests the log's result lines count as passed."""
    return sum(int(count) for count in PASSED.findall(output))


def skip_counts(output):
    """Each `skipped:` line of the output with the number of its occurrences."""
    lines = [match.group(0) for match in SKIPPED.finditer(output)]
    return {line: lines.count(line) for line in sorted(set(lines))}


def log_path(label, logs=TEST_LOGS):
    package, _, name = label.removeprefix("//").partition(":")
    return Path(logs) / package / name / "test.log"


def disk_cache_flags(event, cache=CACHE_DIR):
    """The Bazel flags that use the shared disk cache: only a pull request's run, and only when `cache` is a writable
    directory. Empty otherwise, and the commands then use the remote cache alone."""
    if event != "pull_request" or not (cache.is_dir() and os.access(cache, os.W_OK)):
        return []
    # Bazel collects after an idle delay of five minutes by default, and a job shuts it down sooner: no delay.
    return [
        f"--disk_cache={cache}/bazel-disk",
        f"--experimental_disk_cache_gc_max_size={DISK_CACHE_MAX}",
        "--experimental_disk_cache_gc_idle_delay=0s",
    ]


def bazel_command(table, job, flags, only=None):
    """One invocation for the job, one test at a time (the card is the job's alone, and its ask is the largest group's),
    stopping at the first failed target."""
    labels = [label for label, _ in job_targets(table, job, only)]
    return ["bazel", "test", "--config=gpu", "--local_test_jobs=1", "--notest_keep_going", *flags, *labels]


def run(job):
    table = load_table()
    if job not in table["jobs"]:
        sys.exit(f"ci-device.py: no job {job}; jobs: {', '.join(table['jobs'])}")
    only = os.environ.get("CARD_GROUPS", "").split() or None
    unknown = [name for name in only or [] if name not in table["jobs"][job]]
    if unknown:
        sys.exit(f"ci-device.py: CARD_GROUPS names groups that are not in {job}: {unknown}")
    missing = missing_needs(table, job, os.environ, only)
    if missing:
        sys.exit("\n".join(f"ci-device.py: {why}" for why in missing))
    flags = disk_cache_flags(os.environ.get("EVENT", "")) + shlex.split(os.environ.get("BAZEL_FLAGS", ""))
    command = bazel_command(table, job, flags, only)
    print("+ " + shlex.join(command), flush=True)
    status = subprocess.run(command, check=False).returncode
    if status != 0:
        sys.exit(f"ci-device.py: bazel exit {status}")
    found = []
    logs = []
    for label, modules in job_targets(table, job, only):
        path = log_path(label)
        if not path.is_file():
            found.append(f"{label}: no test log at {path}")
            continue
        text = path.read_text(errors="replace")
        logs.append(text)
        print(f"{label}: {passed_count(text)} tests passed", flush=True)
        found += [f"{label}: {why}" for why in problems(text, modules)]
    for line, count in skip_counts("\n".join(logs)).items():
        print(f"{count:4} {line}", flush=True)
    if found:
        sys.exit("\n".join(f"ci-device.py: {why}" for why in found))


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


def target_problems(targets, table):
    """Why the `gpu` `targets` are not all accounted for, one line each: a target in no group and not left out, a target
    both in a group and left out, and a grouped or left-out label that is no `gpu` target. A device binary is run through
    the wrapper targets of its groups, so the binary's own label counts as grouped."""
    grouped = {label for name in table["groups"] for label, _ in group_targets(table, name)} | set(table["binaries"])
    left_out = set(table.get("left_out", {}))
    found = [f"{label} is tagged gpu and is in no group and not in left_out" for label in sorted(targets - grouped - left_out)]
    found += [f"{label} is in a group and in left_out" for label in sorted(grouped & left_out)]
    found += [f"a group runs {label}, which is no target tagged gpu" for label in sorted(grouped - targets - set(table["binaries"]))]
    found += [f"left_out names {label}, which is no target tagged gpu" for label in sorted(left_out - targets)]
    return found


def check():
    table = load_table()
    declared = {binary: declared_modules(ROOT / source) for binary, source in table["binaries"].items()}
    found = table_problems(table, declared) + target_problems(gpu_targets(), table)
    if found:
        sys.exit("\n".join(f"ci-device.py: {why}" for why in found))


def main():
    arguments = sys.argv[1:]
    if len(arguments) == 2 and arguments[0] == "run":
        run(arguments[1])
    elif arguments == ["check"]:
        check()
    elif arguments == ["groups"]:
        table = load_table()
        for job, names in table["jobs"].items():
            print(job, *names)
        for name in table["groups"]:
            print(name, *[label for label, _ in group_targets(table, name)])
    elif arguments == ["flags"]:
        print(*disk_cache_flags(os.environ.get("EVENT", "")))
    elif arguments == ["labels"]:
        table = load_table()
        print(*sorted({label for job in table["jobs"] for label, _ in job_targets(table, job)}))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
