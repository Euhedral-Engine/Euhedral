#!/usr/bin/env python3
"""Lint the cache-filling workflow: only a push to an integration branch can start it, so a pull request never writes the
cache server.

A file fails when:
  - its `on:` has any event but `push` (a pull request, a dispatch, a schedule or a call from another workflow could run it);
  - its `push` has no `branches:` list, or one entry that is not `rust/next*`;
  - it has a `tags:` or `paths:` filter on the push (a tag push is not a merge);
  - another workflow file of the directory calls it with `uses:`.
Plain text is read, like scripts/lint-workflows.py: no YAML library.

usage: lint-warm-cache.py [DIRECTORY]   (default .gitea/workflows; exit 0: clean, 1: a violation)
"""

import re
import sys
from pathlib import Path

WARM = "warm-cache.yaml"
BRANCH = "rust/next*"


def events(lines):
    """The event names under the top-level `on:` and the lines of each event's body."""
    start = next((i for i, line in enumerate(lines) if re.match(r"^on:", line)), None)
    if start is None:
        return None
    inline = lines[start].partition(":")[2].strip()
    if inline:
        return {name.strip(" []\"'"): [] for name in inline.split(",") if name.strip(" []\"'")}
    found, current = {}, None
    for line in lines[start + 1:]:
        if line.strip() and not line.startswith((" ", "#")):
            break
        if match := re.match(r"^  ([\w-]+):", line):
            current = match.group(1)
            found[current] = []
        elif current is not None:
            found[current].append(line)
    return found


def lint(text):
    """The problems of the warm-cache workflow's text, one line each."""
    problems = []
    found = events(text.splitlines())
    if found is None:
        return ["no `on:` block"]
    extra = sorted(set(found) - {"push"})
    if extra:
        problems.append(f"the cache-filling workflow may run only on push, not on {', '.join(extra)}")
    if "push" not in found:
        problems.append("the cache-filling workflow has no push trigger")
        return problems
    body = "\n".join(found["push"])
    if re.search(r"^\s+(tags|paths|paths-ignore|tags-ignore|branches-ignore):", body, re.M):
        problems.append("push may have only a `branches:` filter")
    branches = re.findall(r"branches:\s*\[(.*?)\]", body)
    names = [name.strip().strip("\"'") for name in ",".join(branches).split(",") if name.strip()]
    if names != [BRANCH]:
        problems.append(f"push must be for {BRANCH} alone, not for {names or 'every branch'}")
    return problems


def callers(directory):
    """The workflow files of the directory that call the warm-cache workflow."""
    return sorted(
        path.name
        for path in Path(directory).glob("*.y*ml")
        if path.name != WARM and re.search(rf"^\s*uses:.*{re.escape(WARM)}", path.read_text(), re.M)
    )


def main(argv):
    directory = Path(argv[0] if argv else ".gitea/workflows")
    problems = [f"{WARM}: {problem}" for problem in lint((directory / WARM).read_text())]
    problems += [f"{name}: calls {WARM}, so a pull request could run it" for name in callers(directory)]
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
