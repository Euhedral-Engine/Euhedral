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

Stop any serving container before running a device test.

### Keeping the suite fast

- Load once, then reuse; an artifact load is several seconds.
- Take the reduced model first. The rig (`rust/crates/engine/tests/device/rig.rs`) is layers 0 to 3 of the RCO artifact with
  its heads and the MTP layer, and it takes the chunk, the cache format and the prompt recurrence as options: a test of
  the cuts, the capture or the batch needs no engine of the whole model. The engine refuses a model of other than 64
  layers, so a test that needs one of the engine's own starts is a full-model test; keep one of those for each artifact,
  on an engine another test already starts.
- Engines are shared by their `Settings` (`common::engine`): tests that ask for equal settings follow each other and
  start once. A test that needs a hook (the engine takes each once), or a clean cache, starts its own engine, or
  takes prompts no other test uses.
- Time before cutting: a scalar CPU reference over the whole model, or a sweep over many row counts, costs far more
  than the check it supports. Keep a representative case for each boundary the test is about, and say in a comment
  why the reduced case still covers it.
- A deadline in a test is hang detection: about ten times the expected runtime.
