#!/usr/bin/env bash
# Runs the device tests of one card job: prints the job's memory limits, points the tests at the native library and the model
# artifacts, and runs `scripts/ci-device.py run JOB` with the run's Bazel folder. Shuts Bazel down and prints the folder's
# size at the end, whatever the result.
# Argument: the job name of scripts/ci-device-groups.json. Environment: EVENT (the workflow's event), STORE (the run's folder,
# empty when there is none), BAZEL_MEMORY_MB (what Bazel plans its actions within), and the Actions variables the tests read
# (EUHEDRAL_TEST_QWEN_RCO_ARTIFACT, EUHEDRAL_TEST_QUANTIZATION_CUDA_LIBRARIES). The native library is under build/native.
# Exit: the run's.
set -euo pipefail

job="$1"
store_script="scripts/ci-bazel-store.py"

finish() {
  status=$?
  bazel shutdown || true
  echo "Bazel folder bytes: $(python3 "$store_script" size "${STORE:-/nonexistent}")"
  exit "$status"
}
trap finish EXIT

# What an engine start reads to size its host budget: the memory limits of this job's cgroup and its parents.
grep -E "^(MemTotal|MemAvailable)" /proc/meminfo || true
group="/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/self/cgroup)"
while [ "${#group}" -ge 14 ]; do
  echo "== $group"
  for file in memory.max memory.current; do
    echo "$file: $(cat "$group/$file" 2>&1)"
  done
  grep -E "^(anon|file|active_file|inactive_file|file_dirty|file_writeback|shmem) " "$group/memory.stat" 2>&1 || true
  group="${group%/*}"
done

export EUHEDRAL_TEST_CUDA_LIBRARY="$PWD/build/native/linux-x64/lib/libeuhedral_cuda.so"
# The dflash2 artifact is beside the RCO one.
if [ -n "${EUHEDRAL_TEST_QWEN_RCO_ARTIFACT:-}" ]; then
  export EUHEDRAL_TEST_QWEN_DFLASH2_ARTIFACT="$(dirname "$EUHEDRAL_TEST_QWEN_RCO_ARTIFACT")/qwen3_8_27b_nvfp4_dflash2.edrl"
fi
# The compiled kernel modules of the kernel tests are cached in a directory of the job.
export EUHEDRAL_TEST_KERNEL_CACHE="$PWD/build/kernel-cache"
mkdir -p "$EUHEDRAL_TEST_KERNEL_CACHE"
for name in EUHEDRAL_TEST_QWEN_RCO_ARTIFACT EUHEDRAL_TEST_QWEN_DFLASH2_ARTIFACT EUHEDRAL_TEST_QUANTIZATION_CUDA_LIBRARIES; do
  [ -n "${!name:-}" ] || unset "$name"
done

# Every Bazel command of the job carries the folder, a pull request's only.
export BAZEL_FLAGS="$(python3 "$store_script" flag "$EVENT" "${STORE:-}") --local_resources=memory=$BAZEL_MEMORY_MB"
python3 scripts/ci-device.py run "$job"
