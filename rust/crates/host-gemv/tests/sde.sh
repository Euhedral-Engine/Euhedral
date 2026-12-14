#!/usr/bin/env bash
# Runs test binaries under Intel SDE with the Sapphire Rapids model, so that the AVX-512 VNNI kernel executes on a machine
# without it. The tests fail when the variant is not among the available ones (`EUHEDRAL_EXPECT_ISA`) or when it is wrong.
# Arguments: the runfiles path of the SDE launcher, the instruction set the tests expect, the runfiles paths of the test
# binaries. Exit: 0 when every test passes under SDE, the first failing test's status otherwise.
set -euo pipefail

sde="$TEST_SRCDIR/$1"
export EUHEDRAL_EXPECT_ISA="$2"
shift 2

for test in "$@"; do
  "$sde" -spr -- "$TEST_SRCDIR/$test"
done
