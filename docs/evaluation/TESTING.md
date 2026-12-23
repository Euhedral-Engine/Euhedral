# Testing

For toolchain setup and build commands, see [building and testing](../development/BUILDING.md).

## Host tests

`mise run rust-test` (`cargo test --workspace` in `rust/`) runs the CPU tests of every crate. They need no GPU.
`mise run rust-check` adds the layer check, formatting and clippy. A test that reads a file makes it with `tempfile`:
CI runs every test under Bazel's sandbox, where a crate's own files are not on disk.

## Device tests

A test that needs the GPU, the native library or a model is marked `#[ignore]` and skips with a message when its
setting is missing. Run one binary or one test by name with `--ignored`:

```bash
cd rust
cargo test --release -p euhedral-inference-engine --test device -- --ignored --nocapture <test name>
```

Settings are looked up in this order: `EUHEDRAL_TEST_<KEY>` in the environment (`euhedral.qwen.rco-artifact` is
`EUHEDRAL_TEST_QWEN_RCO_ARTIFACT`), then `~/.config/euhedral/test.properties` (or the file named by
`EUHEDRAL_TEST_CONFIG`), then `gradle.properties` in the Gradle user home (`~/.gradle/gradle.properties`), kept as a fallback for existing setups. The native library is named by `euhedral.cuda.library` (`EUHEDRAL_TEST_CUDA_LIBRARY`), normally the `libeuhedral_cuda.so` that `cargo xtask native` builds under `build/native/linux-x64/lib/`.

The device tests are Bazel targets tagged `gpu` (and `external`), and CI runs them with `bazel test --config=gpu`,
which runs the `#[ignore]`d tests optimised, with debug assertions and overflow checks on, and prints the output of
each. The settings above reach them through the environment of the command (`EUHEDRAL_TEST_CUDA_LIBRARY`,
`EUHEDRAL_TEST_QWEN_RCO_ARTIFACT`, `EUHEDRAL_TEST_QUANTIZATION_CUDA_LIBRARIES`): the home directory is not visible to a
Bazel test. On a machine whose loader does not find NVRTC, also set `EUHEDRAL_NVRTC` to the path of `libnvrtc.so.13` and
add its directory to `LD_LIBRARY_PATH`.

```bash
bazel test --config=gpu //rust/crates/engine:device_test --test_arg=cancel::
```

CI runs the groups with `scripts/ci-device.py` (`run GROUP` runs one group and fails when a test skipped, except the
two measurements that run only when their selector is set, which the script lists, or when a module of the group
ran no test; `check` fails unless every module of the engine's
device binary is in exactly one group). The groups keep the tests that load a model together, so an artifact loads
once per group, and keep the Flash-Next groups apart, because their whole-model tests pin host memory sized from what
the cgroup has left.

The `kernels` and `quantization` groups run the kernel and quantization device targets (the second with the GPTQ
fixture and the CUDA math libraries). Each target of the `quantization` group, run alone, peaked at this much host
and card memory and took this long: `gptq` 2.3 GB and 2.3 GB, 25 s; `trellis` 1.9 GB and 0.5 GB, 14 s;
`trellis_quantizer` 3.1 GB and 3.4 GB, 26 s; `training` 1.6 GB and 0.7 GB, 7 s; `drafter` 1.6 GB and 1.0 GB, 9 s; and
`train_lane`, `score` and `calibrate` together 2.5 GB and 1.5 GB, 19 s. `check` also fails when a target tagged `gpu`
is in no group and not in `LEFT_OUT` (a list in `scripts/ci-device.py`, each entry with its reason), is in both, or
when a group names a label that is no `gpu` target, so a new device target cannot go unrun unnoticed. The Bazel
generator refuses a test file whose tests are all `#[ignore]`d and that is not in its `DEVICE_TESTS` table, which would
leave it with no `gpu` tag and no gate. `LEFT_OUT` holds `trellis_range`, `forward`, and eval's `generate` and
`reference`, each with its reason there: a checkpoint or a model CI does not hold, or too much run time for what it
checks.

Stop any serving container before running a device test.

### Keeping the suite fast

- Load once, then reuse; an artifact load is several seconds.
- Time before cutting: a scalar CPU reference over the whole model, or a sweep over many row counts, costs far more
  than the check it supports. Keep a representative case for each boundary the test is about, and say in a comment
  why the reduced case still covers it.
- A deadline in a test is hang detection: about ten times the expected runtime.
