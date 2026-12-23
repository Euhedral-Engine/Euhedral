#!/usr/bin/env bash
# Runs a device test binary on the module filters of one card group. Arguments: the runfiles path of the binary, then the
# filters. Bazel appends its own test arguments (`--ignored`, `--nocapture`), which the binary takes as they are.
# Exit: the binary's.
set -euo pipefail

binary="$TEST_SRCDIR/$1"
shift
exec "$binary" "$@"
