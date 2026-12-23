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

The device tests are Bazel targets tagged `gpu`, `external` and `no-cache`, and CI runs them with `bazel test --config=gpu`,
which runs the `#[ignore]`d tests optimised, with debug assertions and overflow checks on, and prints the output of
each. The settings above reach them through the environment of the command (`EUHEDRAL_TEST_CUDA_LIBRARY`,
`EUHEDRAL_TEST_QWEN_RCO_ARTIFACT`, `EUHEDRAL_TEST_QUANTIZATION_CUDA_LIBRARIES`): the home directory is not visible to a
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
groups, one test at a time, and fails when a test skipped (except the two measurements that run only when their selector
is set, which the script lists), when a target ran no test, or when a module of a group ran no test. `check` fails unless
every module of the engine's device binary is in exactly one group and every group is in exactly one job.
To run one group by hand, run its target: `bazel test --config=gpu //rust/crates/engine:device_engine_rig_test`.

| Job | Groups | Card | Host |
| --- | --- | --- | --- |
| `card-light` | kernels, engine-rig | 5.5 GB | 12 GB |
| `card-rco` | engine-small, engine-big, engine-lifecycle, engine-prefix | 23.5 GB | 13 GB |
| `card-draft` | engine-draft, engine-cuts, servers | 19.5 GB | 9 GB |

A job asks for the card and the memory once. The card ask is the largest peak measured on the card plus 1.5 GB; the host
ask is the largest memory its processes hold, plus a quarter (the page cache of the 15.8 GB model file is not counted: the
kernel takes it back under the cap). No two of the model jobs fit the card together; `card-light` fits beside either. The groups keep the tests that load a model together, so an artifact
loads once per group, and keep the Flash-Next groups apart, because their whole-model tests pin host memory sized from what
the cgroup has left. Inside a job one test runs at a time.

The jobs of a CI run:

- `card-build` builds every card target once, without the card. On a pull request every Bazel command of the build and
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
- `card-light`, `card-rco` and `card-draft` run the groups above (`scripts/ci-card.sh JOB` does the steps they share).
- `device` is the one status to require for the card tests: it fails unless every job above passed.
- `gate`, `windows`, `gate-ok` and `land-guard` are the Bazel gate and the landing guard, as before.
- `warm-cache` is a separate workflow that a push to an integration branch alone starts. It builds the workspace with
  `--config=ci` and the card targets with `--config=gpu`, writing the cache server, so a pull request reads what merged.
  No pull request can start it (`scripts/lint-warm-cache.py`).

The runner cancels a run when one of its jobs fails, so no job exists only to report another job's failure.

Stop any serving container before running a device test.

### Keeping the suite fast

- Load once, then reuse; an artifact load is several seconds.
- Time before cutting: a scalar CPU reference over the whole model, or a sweep over many row counts, costs far more
  than the check it supports. Keep a representative case for each boundary the test is about, and say in a comment
  why the reduced case still covers it.
- A deadline in a test is hang detection: about ten times the expected runtime.
