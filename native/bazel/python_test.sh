#!/bin/sh
# Runs a Python unittest file of native/tests against the checkout in the test's runfiles. The first argument is the file.
set -eu
EUHEDRAL_NATIVE_ROOT="$(pwd)"
EUHEDRAL_NATIVE_OUTPUT="$(pwd)/native/bazel"
export EUHEDRAL_NATIVE_ROOT EUHEDRAL_NATIVE_OUTPUT
exec python3 "$@"
