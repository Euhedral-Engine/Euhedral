# Testing

For toolchain setup and build commands, see [building and testing](../development/BUILDING.md).

## Host tests

`mise run rust-test` (`cargo test --workspace` in `rust/`) runs the CPU tests of every crate. They need no GPU.
`mise run rust-check` adds the layer check, formatting and clippy. A test that reads a file makes it with `tempfile`:
CI runs every test under Bazel's sandbox, where a crate's own files are not on disk.

### Tests of the real tokenizer

The tests that read Qwen3.8-27B's vocabulary (`rust/crates/tokenizer/tests/real_vocabulary.rs`, `prompt_sizes.rs` and
`artifact_tokens.rs`, the grammar tests of `api-protocol/src/output_grammar/real_vocabulary.rs` and
`the_real_tokenizer_passes_the_startup_checks` of the API server) are host tests: they need no card and no artifact.
They build the artifact's tokenizer section with `encode_tokenizer_section` from `tokenizer.json`,
`tokenizer_config.json` and `chat_template.jinja`, and the special-token ids of the model's generation config
(`test_support::qwen_tokenizer_files`).

Under Bazel the three files are inputs of the module (`http_file` rules in `MODULE.bazel`: the public Qwen3.8-27B
repository on Hugging Face at one commit, each file checked by its sha256), and the test finds them through its
runfiles; a missing file fails the test. Under Cargo the files are the directory named by `euhedral.qwen.tokenizer-dir`
(`EUHEDRAL_TEST_QWEN_TOKENIZER_DIR`), for instance the BF16 checkpoint, and a machine without it prints `skipped:`.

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
once per group (the `servers` group is the one test that starts the shipped server binary on the model, sends it a chat,
a JSON-schema chat and a thinking message with a JSON-schema output, and stops it with SIGTERM; it first checks that the artifact's tokenizer section is the pinned files, and a failure says to update the pins in `MODULE.bazel`), and keep the Flash-Next groups apart, because their whole-model
tests pin host memory sized from what the cgroup has left.

Stop any serving container before running a device test.

### Keeping the suite fast

- Load once, then reuse; an artifact load is several seconds.
- Time before cutting: a scalar CPU reference over the whole model, or a sweep over many row counts, costs far more
  than the check it supports. Keep a representative case for each boundary the test is about, and say in a comment
  why the reduced case still covers it.
- A deadline in a test is hang detection: about ten times the expected runtime.
