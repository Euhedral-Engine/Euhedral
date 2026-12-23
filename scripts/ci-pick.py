#!/usr/bin/env python3
"""Picks the card groups a change can reach, so a card job whose groups it cannot reach is skipped.

  ci-pick.py base
      Prints the newest first-parent ancestor of the merge base with the pull request's target (origin/$BASE_REF, main when
      unset) that `ci-landed.py` calls a tested tree, looking back at most LOOKBACK commits, and nothing when there is none
      or the answer cannot be had. On an integration branch a tested tree is a landed pull request (a merge commit whose
      second parent has the same tree and a green land run); further back, on main, the rule of ci-landed.py holds.
      The diff against it is what a run has to test. Why the chain holds: a green land run tested its head's tree as the
      tested base it started from plus the groups its diff reached, and that base is an ancestor of the landing, because the
      head contained the target when it ran. By induction a landing with a green run is tested, though its run skipped
      groups. A commit that reached the branch without a land run is no tested tree: the walk steps over it, so its
      changes stay in the diff of every later run until a run that covers them lands. Nothing tested within the look-back
      or an unanswered question gives no base, and every group runs.
  ci-pick.py pick
      Reads the environment: EVENT, BASE (what `base` printed), CHANGED_PATHS (the paths that differ from it, split on
      white space; a name with white space is two paths that name no file, which runs every group) and CHANGED_COUNT (how
      many there are: a list that lost a path or is empty runs every group). Prints one line `JOB=group group` for each card job of the table: the groups to run. Every group when the event is not
      a pull request (the EVENT variable), when BASE is empty or when anything fails or is not understood. A job with no
      group is `JOB=none`; an empty value runs every group of the job. Environment: BAZEL_FLAGS (split like a shell line) is added to each `bazel query`.

A changed path is a global one (the Bazel and toolchain files, `.bzl` files, the CI workflows and scripts, the group table, and
what the native library is built from: Bazel does not see its inputs), a document (not a target's input), or a file of a
Bazel package. The files of packages are asked of Bazel: `rdeps` of the group targets. A path that no package holds, a file no
target uses, a deleted file and a query that fails all run every group: the pick never fails towards running less.
"""

import importlib.util
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOOKBACK = 20
MAX_PATHS = 400
ROOT_FILES = frozenset({"BUILD.bazel", "BUILD"})
GLOBAL_NAMES = frozenset(
    {"MODULE.bazel", "MODULE.bazel.lock", ".bazelrc", ".bazelversion", ".bazelignore", "mise.toml", "Cargo.toml", "Cargo.lock",
     "rustfmt.toml", "clippy.toml"}
)
GLOBAL_PREFIXES = (
    ".gitea/", "scripts/", "bazel/", "native/", "rust/kernels/", "rust/resources/", "rust/xtask/", "rust/scripts/", "container/",
    "config/", "tools/",
)


def load_device():
    spec = importlib.util.spec_from_file_location("ci_device", ROOT / "scripts/ci-device.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def is_global(path):
    """Whether a change to `path` can change any group, or a group's inputs Bazel does not see."""
    name = path.rsplit("/", 1)[-1]
    return (
        path in ROOT_FILES
        or name in GLOBAL_NAMES
        or name.startswith("rust-toolchain")
        or path.endswith(".bzl")
        or path.startswith(GLOBAL_PREFIXES)
    )


def is_document(path):
    """A path under `docs/`: no target takes it as input."""
    return path.startswith("docs/")


def package_labels(path, is_file):
    """The labels of Bazel that name `path`: its file in its package, and for a BUILD file the whole package. None when no
    package holds it (no BUILD file above it)."""
    folder = Path(path).parent
    while True:
        if any(is_file(str(folder / build)) for build in ("BUILD.bazel", "BUILD")):
            package = "" if str(folder) == "." else str(folder)
            inside = path[len(package) + 1 :] if package else path
            labels = [f"//{package}:{inside}"]
            if inside in ("BUILD.bazel", "BUILD"):
                labels.append(f"//{package}:all")
            return labels
        if str(folder) == ".":
            return None
        folder = folder.parent


def used_labels(graph):
    """The labels that some target of `bazel query --output=graph` depends on: the targets of its edges."""
    return set(re.findall(r'-> "([^"]+)"', graph))


def reached_groups(table, reached, device):
    """The groups of the table with a target in `reached`."""
    return {
        name
        for name in table["groups"]
        if any(label in reached for label, _ in device.group_targets(table, name))
    }


def pick(paths, table, is_file, query, device):
    """(picks, why): `picks` maps each job of the table to the groups to run, or is None, with `why`, when every group runs.
    `query(expression, output)` returns the text of a `bazel query`, and raises when it fails."""
    every = {job: list(names) for job, names in table["jobs"].items()}
    if len(paths) > MAX_PATHS:
        return None, f"{len(paths)} changed paths"
    labels = []
    optional = set()
    for path in paths:
        if is_global(path):
            return None, f"{path} is a global file"
        if is_document(path):
            continue
        named = package_labels(path, is_file)
        if named is None and path.endswith(".md"):
            continue
        if named is None:
            return None, f"{path} is in no package"
        labels += named
        if path.endswith(".md"):
            optional.update(named)
    if not labels:
        return {job: [] for job in every}, "no path reaches a target"
    changed = f"set({' '.join(labels)})"
    users = used_labels(query(f"rdeps(//..., {changed}, 1)", "graph"))
    for label in labels:
        if label not in optional and not label.endswith((":all", ":BUILD.bazel", ":BUILD")) and label not in users:
            return None, f"{label} is the input of no target"
    targets = sorted({label for name in table["groups"] for label, _ in device.group_targets(table, name)})
    reached = set(query(f"rdeps(set({' '.join(targets)}), {changed})", "label").split())
    groups = reached_groups(table, reached, device)
    return {job: [name for name in names if name in groups] for job, names in every.items()}, "the groups the change reaches"


def newest_tested(candidates, tested):
    """The first of `candidates` (newest first) that `tested(commit)` calls tested (exit 0); None when none is, or when an
    answer cannot be had (exit 2), because an older commit would only be asked the same way."""
    for commit in candidates:
        code = tested(commit)
        if code == 0:
            return commit
        if code != 1:
            return None
    return None


def git(*arguments):
    return subprocess.run(["git", *arguments], check=True, capture_output=True, text=True).stdout


def base():
    target = os.environ.get("BASE_REF") or "main"
    start = git("merge-base", f"origin/{target}", "HEAD").strip()
    candidates = git("rev-list", "--first-parent", "-n", str(LOOKBACK), start).split()

    def tested(commit):
        command = [sys.executable, str(ROOT / "scripts/ci-landed.py"), "--probe", commit]
        return subprocess.run(command, check=False, stdout=sys.stderr).returncode

    return newest_tested(candidates, tested)


def run_query(expression, output):
    flags = shlex.split(os.environ.get("BAZEL_FLAGS", ""))
    extra = ["--nograph:factored", "--noimplicit_deps"] if output == "graph" else []
    command = ["bazel", "query", f"--output={output}", *extra, *flags, expression]
    return subprocess.run(command, check=True, capture_output=True, text=True, cwd=ROOT).stdout


def pick_lines(event, base_commit, changed, count):
    device = load_device()
    table = device.load_table()
    every = {job: list(names) for job, names in table["jobs"].items()}
    picks, why = None, f"the event is {event or 'unknown'}"
    if event == "pull_request" and base_commit:
        try:
            paths = changed.split()
            if not paths or str(len(paths)) != count:
                raise ValueError(f"{len(paths)} paths came, {count!r} were counted")
            picks, why = pick(paths, table, lambda path: (ROOT / path).is_file(), run_query, device)
        except Exception as error:  # whatever fails, every group runs: the pick never fails towards running less
            picks, why = None, f"the pick failed: {error}"
    elif event == "pull_request":
        why = "no tested base"
    print(f"ci-pick: {why}", file=sys.stderr)
    return [f"{job}={' '.join((picks or every)[job]) or 'none'}" for job in every]


def main():
    arguments = sys.argv[1:]
    if arguments == ["base"]:
        print(base() or "")
    elif arguments == ["pick"]:
        environment = os.environ
        print(*pick_lines(environment.get("EVENT", ""), environment.get("BASE", ""), environment.get("CHANGED_PATHS", ""), environment.get("CHANGED_COUNT", "")), sep="\n")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
