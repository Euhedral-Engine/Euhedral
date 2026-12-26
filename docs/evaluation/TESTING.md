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
`EUHEDRAL_TEST_CONFIG`), then `gradle.properties` in the Gradle user home (`~/.gradle/gradle.properties`), kept as a fallback for existing setups. Under Bazel the native library and the prebuilt kernel images come from the build (`//native/bazel:linux-x64`, `//native/bazel:kernel_images`, named to the test by its rule); outside Bazel, `euhedral.cuda.library` (`EUHEDRAL_TEST_CUDA_LIBRARY`) names the `libeuhedral_cuda.so` that `cargo xtask native` builds under `build/native/linux-x64/lib/`, and `euhedral.kernel.images` (`EUHEDRAL_TEST_KERNEL_IMAGES`) may name a manifest of images (see `native/README.md`); without it the kernels compile at start. The engine takes the images as an argument when it starts; the server binary reads `EUHEDRAL_TEST_KERNEL_IMAGES` only when built with the `test-kernel-images` feature, which only the Bazel test build enables and no bundle, image or release build does. The kernel-cache test needs no setting: it compiles one module into its own temporary cache directory.

The device tests are Bazel targets tagged `gpu`, `external` and `no-cache`, and CI runs them with `bazel test --config=gpu`,
which runs the `#[ignore]`d tests optimised, with debug assertions and overflow checks on, and prints the output of
each. The settings above reach them through the environment of the command (`EUHEDRAL_TEST_QWEN_RCO_ARTIFACT`, `EUHEDRAL_TEST_QUANTIZATION_CUDA_LIBRARIES`): the home directory is not visible to a
Bazel test. On a machine whose loader does not find NVRTC, also set `EUHEDRAL_NVRTC` to the path of `libnvrtc.so.13` and
add its directory to `LD_LIBRARY_PATH`.

```bash
bazel test --config=gpu //rust/crates/engine:device_test --test_arg=cancel::
```

The card tests are in groups, and the groups are in three card jobs. `scripts/ci-device-groups.json` is the one table: each
job lists its groups, and each group lists the targets it runs whole and, for the engine's device binary, the modules it
runs. `rust/tools/bazel-gen` reads the table and writes, beside the binary, one test target per group of modules
(`//rust/crates/engine:device_<group>_test`, the same binary with the group's module filters as arguments);
`scripts/ci-device.py` reads it too. `ci-device.py run JOB` runs one `bazel test --config=gpu` on every target of the job's
groups, one test at a time, and fails when a test skipped (every skip fails the run), when a target ran no test, or when a module of a group ran no test; it refuses to start when a variable a group needs (`needs` in the table: an artifact, the
math libraries) is unset, where a test would skip. It prints the tests each target passed. `check` fails unless
every module of the engine's device binary is in exactly one group and every group is in exactly one job. Grouped targets
run both ordinary tests and tests marked `#[ignore]` in those modules.
To run one group by hand, run its target: `bazel test --config=gpu //rust/crates/engine:device_engine_rig_test`.

| Job | Groups | Card (GiB) | Host (GiB) |
| --- | --- | --- | --- |
| `card-light` | kernels, quantization, engine-rig | 5.5 | 12 |
| `card-rco` | engine-small, engine-big, engine-lifecycle, engine-prefix | 22 | 15 |
| `card-draft` | engine-draft, engine-cuts, servers | 19.5 | 11 |

A job leases GPU memory and host memory once. The kernel can reclaim the model file's page cache under the host cap.
The two model jobs use the card in turn, and the light job can share the card with either. A group runs its cases in one
process so tests can reuse the loaded model. The Flash-Next groups run separately because their whole-model tests size
pinned host memory from what the cgroup has left. Inside a job, Bazel runs one test target at a time.

The jobs of a CI run:

- `card-build` builds and lints the GPU targets with `--config=card-ci` without a card lease. The host gate builds and lints
  the remaining Rust targets. On a pull request every Bazel command of the build and
  of the card jobs adds `--disk_cache=/cache/bazel-disk` with a 30G bound that Bazel enforces at once, without its five-minute idle delay (a small bound on a scratch store shrank from 118 MB to 102 MB before the command returned) (`ci-device.py flags`: only for a pull request,
  only where `/cache` is a writable directory), the repository's store, so the card jobs find the build's outputs and
  compile nothing, and the next run finds them too. A card test is `external` and `no-cache`: no test result enters the
  store or comes from it. A push and a dispatch use no disk cache.
  On a pull request it also picks the groups to run (`scripts/ci-pick.py`): `changes` finds the newest first-parent ancestor of the
  merge base with the pull request's target branch whose tree is tested (`ci-landed.py --probe`: a landed pull request on
  an integration branch, a tested commit of main further back) and lists the paths that differ from it; the picker asks Bazel
  which group targets depend on them (`rdeps`). A card job with no picked group is skipped, and `device` accepts that skip
  only when the build job picked none for it. Every group runs for a dispatch, when no tested base is known, when a path is
  global (the Bazel files, `.bzl` files, toolchain and Cargo files, the CI workflows and scripts, the group table, and
  `native/`, `rust/kernels/`, `rust/resources/` and `rust/xtask/`, which the native library is built from), when a path
  is in no package or is the input of no target, and when anything in the pick fails. Files under `docs/` pick nothing; other `.md` files go through the same query.
  The pick is sound because a green run counts as tested only through a base that was tested: a run that skipped groups
  had a tested base at its start, so by induction the tree is the tested base plus the groups its diff reaches.
  What Bazel cannot see is not covered, and a change of it alone picks no group: the Actions variables that name the
  model artifacts and settings (`EUHEDRAL_TEST_*`), the model files and goldens they point to (outside the repository), the
  driver, the card and the job image. Such a change is noticed only by a run that runs everything: a global path in the
  same pull request, or a dispatched run, which runs every group. Run one by hand after changing any of them.
  Which jobs run at all is a separate rule: every change except `docs/` and `.github/` runs `rust`, `native-package`,
  the card jobs' build and `gate`, so a Bazel input that nobody listed is not skipped.
- The native library and the kernel images are data of the device targets: `card-build` builds them, no card job builds either
  and no engine start compiles a kernel. `card-build` then runs `//native/bazel:products_test`, which builds both native products with
  the pinned Zig and so needs a Linux x86-64 host; the tag `linux-x64-host` keeps it out of the host gate and Windows. `native-package` still builds the CUDA
  products with `cargo xtask native`, because the bundles read `build/native/<id>`.
- `card-light`, `card-rco` and `card-draft` run the groups above (`scripts/ci-card.sh JOB` does the steps they share).
- `device` is the one status to require for the card tests: it fails unless every job above passed.
- `gate`, `windows`, `gate-ok` and `land-guard` are the Bazel gate and the landing guard, as before.
- `warm-cache` is a separate workflow that a push to an integration branch alone starts. It builds the workspace with
  `--config=ci`, the card targets with `--config=card-ci`, and the native products in the products test's configuration.
  A pull request can reuse those outputs from the cache server.
  No pull request can start it (`scripts/lint-warm-cache.py`).

The runner cancels a run when one of its jobs fails, so no job exists only to report another job's failure.

The `kernels` and `quantization` groups run the kernel and quantization device targets (the second with the GPTQ
fixture and the CUDA math libraries). Each target of the `quantization` group, run alone, peaked at this much host
and card memory and took this long: `gptq` 2.3 GB and 2.3 GB, 25 s; `trellis` 1.9 GB and 0.5 GB, 14 s;
`trellis_quantizer` 3.1 GB and 3.4 GB, 26 s; `training` 1.6 GB and 0.7 GB, 7 s; `drafter` 1.6 GB and 1.0 GB, 9 s; and
`train_lane`, `score` and `calibrate` together 2.5 GB and 1.5 GB, 19 s. The group in `card-light`, run as CI runs it (one test at a time through `ci-device.py run`), peaked at 2.51 GB of host memory and 3.38 GB of the card and took 120 s, so `card-light`'s ask is set by the rig. `check` also fails when a target tagged `gpu`
is in no group and not in `left_out` (a table in `scripts/ci-device-groups.json`, each entry with its reason), is in both, or
when a group names a label that is no `gpu` target, so a new device target cannot go unrun unnoticed. The Bazel
generator refuses a test file whose tests are all `#[ignore]`d and that is not in its `DEVICE_TESTS` table, which would
leave it with no `gpu` tag and no gate. `left_out` holds `trellis_range`, `forward`, and eval's `generate` and
`reference`, each with its reason there: a checkpoint or a model CI does not hold, or too much run time for what it
checks.

The `servers` group is one test, `//rust/crates/server:engine_device_test`: it starts the shipped server binary on the model,
sends it a chat, a JSON-schema chat and a thinking message with a JSON-schema output, and stops it with SIGTERM. It first
checks that the artifact's tokenizer section is the pinned files, and a failure says to update the pins in `MODULE.bazel`.
Warm, it took 11.7 s and peaked at 9.82 GB of host memory and 14.12 GB of the card. It is in `card-draft`, which loads the
second model and has the card to spare for it.

The generation, cancel, hidden, constraint and sampled-speculation tests share three engines of `tests/common/rig.rs`
(resident with as many sequences as its 15 GiB budget holds, at least four; staged with two; the disk tier with
four), because the harness keeps an engine for the next test whose settings and library are the same. A test that
must change the engine for good (turning graphs off, a forced close) takes it out of the harness and closes it itself.

The harness keeps one engine per binary run, so the grouping sets the number of engine starts. One run of all five
modules took 323 s with 5 loads (peaks 12.84 GB host, 15.28 GB card). The five stay in two groups, `generation` alone
(`engine-big`: 4 loads, 197 s measured on its branch) and the other four (`engine-small`: 2 loads, 105 s), about 302 s,
because the one run was not shorter; the pass over every group measures the two again.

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
