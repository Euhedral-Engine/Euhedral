#!/usr/bin/env bash
# Runs a device test binary on the module filters of one card group. Arguments: the runfiles path of the binary, then the
# filters. Run all cases in those modules, including those tagged `#[ignore]`. Preserve other Bazel test arguments.
# Exit: the binary's.
set -euo pipefail

binary="$TEST_SRCDIR/$1"
shift
arguments=()
for argument in "$@"; do
  if [[ "$argument" != --ignored ]]; then
    arguments+=("$argument")
  fi
done
exec "$binary" --include-ignored "${arguments[@]}"
