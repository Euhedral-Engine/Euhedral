#!/usr/bin/env python3
"""The Bazel disk folder one CI run hands from its build job to its card jobs.

  ci-bazel-store.py make ROOT RUN ATTEMPT
      Deletes the stale folders under ROOT, makes ROOT/bazel-run/RUN-ATTEMPT-<random> and prints its path. Fails if the
      folder exists.
  ci-bazel-store.py flag EVENT FOLDER
      Prints the Bazel flag that makes every command of the job use FOLDER: `--disk_cache=FOLDER` for a pull request, and
      nothing for any other event, or an empty FOLDER, whose commands use the remote cache alone. Touches the folder's
      marker.
  ci-bazel-store.py size FOLDER
      Prints the size of FOLDER in bytes. A missing folder prints 0: the job rebuilds.

A folder is a hand-off of one run, never a cache across runs: the first run's build job deletes folders whose marker is
older than STALE_SECONDS.
"""

import os
import re
import secrets
import shutil
import sys
import time
from pathlib import Path

STALE_SECONDS = 24 * 60 * 60
PARENT = "bazel-run"
MARKER = ".used"
NAME = re.compile(r"[0-9]+-[0-9]+-[0-9a-f]{16}")


def make(root, run, attempt, token=None):
    """Makes the run's folder with a random part in its name and writes its marker. Raises FileExistsError if the folder
    exists, and ValueError if `run` or `attempt` is not a number."""
    for value in (run, attempt):
        if not str(value).isdigit():
            raise ValueError(f"run and attempt must be numbers, got {value!r}")
    parent = Path(root) / PARENT
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / f"{run}-{attempt}-{token or secrets.token_hex(8)}"
    folder.mkdir()
    (folder / MARKER).touch()
    return folder


def touch(folder):
    """Marks the folder used now. A folder that is gone is not an error: the job rebuilds."""
    marker = Path(folder) / MARKER
    if marker.parent.is_dir():
        marker.touch()


def used_at(folder):
    """When the folder was last used: its marker's time, else its own."""
    marker = folder / MARKER
    return (marker if marker.is_file() else folder).stat().st_mtime


def sweep(root, now):
    """Deletes the folders under ROOT/bazel-run whose use is older than STALE_SECONDS at `now` and whose name is a run's.
    Returns the deleted folders. Symbolic links and other names are left alone."""
    parent = Path(root) / PARENT
    if not parent.is_dir():
        return []
    gone = []
    for folder in sorted(parent.iterdir()):
        if folder.is_symlink() or not folder.is_dir() or not NAME.fullmatch(folder.name):
            continue
        if now - used_at(folder) > STALE_SECONDS:
            shutil.rmtree(folder, ignore_errors=True)
            gone.append(folder)
    return gone


def size(folder):
    """The bytes of the files under the folder, 0 if it is gone."""
    total = 0
    for base, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(base, name)
            if not os.path.islink(path):
                total += os.path.getsize(path)
    return total


def flag(event, folder):
    """The Bazel flag for the event, empty unless it is a pull request that has a folder."""
    if event != "pull_request" or not folder:
        return ""
    touch(folder)
    return f"--disk_cache={folder}"


def main():
    arguments = sys.argv[1:]
    if len(arguments) == 4 and arguments[0] == "make":
        for stale in sweep(arguments[1], time.time()):
            print(f"deleted the stale folder {stale.name}", file=sys.stderr)
        print(make(arguments[1], arguments[2], arguments[3]))
    elif len(arguments) == 3 and arguments[0] == "flag":
        print(flag(arguments[1], arguments[2]))
    elif len(arguments) == 2 and arguments[0] == "size":
        print(size(arguments[1]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
