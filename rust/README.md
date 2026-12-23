# Rust workspace

The Rust crates of Euhedral-Inference. `mise run rust-check` runs the layer check, formatting, clippy (`-D warnings`)
and the CPU tests; CI runs the tests through Bazel on Linux, and the Windows-specific tests on Windows.

## CI

CI is Bazel (`.gitea/workflows/ci.yaml`); Cargo runs there only for what Bazel cannot do today (the CUDA bindings check, the
layer script, the server crates built alone, the native library and the bundles).
- `gate`: `bazel test //... --config=ci` on Linux, which includes `sde_avx512_vnni_test` of host-gemv: its tests under
  Intel SDE (a pinned release, `intel_sde` in `MODULE.bazel`), where the AVX-512 VNNI kernel runs and must be selected.
- `windows`: on a local Windows VM, `--platforms=@euhedral_build//platforms:windows_x86_64 --config=ci`: a build and clippy of
  the whole workspace (without the `gpu`, `exclusive` and `sde` tests), then the tests tagged `windows` on that build.
  bazel-gen gives the tag to the unit tests of a library or binary whose `src/` or `tests/unit/` names Windows in a `cfg`
  (`cfg(windows)`, `target_os = "windows"`, under `any` or `all`, not under `not`; comments and strings do not count), and
  to the integration tests whose root or sibling files do. A new Windows code path joins by itself after
  `bazel run //:gazelle`.
- GitHub runs only the NEON test of host-gemv, on an arm64 runner (`.github/workflows/rust.yaml`). The `sde` tag marks the
  tests that need Linux x86-64; runs elsewhere filter it out.

## Architecture rules

The rules are enforced by the compiler toolchain, not by review. Each is checked in one of three places:

- **clippy ban**: `clippy-no-wait.toml` lists the banned calls and types. Every library crate has a `clippy.toml` that
  is byte-identical to it. A library crate is every crate except `xtask` and the binaries (`bench`, `quantize`), whose main thread
  may block. `test-support` counts as a library: it keeps the same file and excepts itself in its source.
- **lint**: `[workspace.lints]` in `Cargo.toml`, inherited by every crate through `[lints] workspace = true`.
- **layer check**: two tests of `tools/bazel-gen`, run by `bazel test //rust/tools/bazel-gen:layering_test
  //rust/tools/bazel-gen:sources_test` and by `cargo test -p bazel-gen --test layering --test sources` (mise task
  `rust-layers`). `layering` reads every member's manifest (embedded with `include_str!`, so it needs no file at run
  time) and holds the layer table: normal, build and dev dependencies (and `dep/feature` entries of `[features]`) point
  to a lower layer, the crates with a fixed set of workspace dependencies keep it, `test-support` and `test-host` are
  dev-dependencies only, RustEE crates are confined to their owners, `serde_yaml_ng` to settings, `signal-hook` to the
  server, `cuda` has its own external list, and the denied crates are refused. The denied-crate, YAML, signal and cuda
  rules count normal and build dependencies only. Every rule covers every target section. A crate that is not in the
  tables fails the test until it is placed. `sources` reads the crates' files (its data under Bazel): every library
  crate's `clippy.toml` is byte-identical to `clippy-no-wait.toml`, and no source defines an inline `#[cfg(test)]`
  module. Each rule has a test that plants its violation and fails unless the check catches it.

| Rule | Enforced by |
| --- | --- |
| Threads belong to the lattice: no `thread::spawn`, `Builder::spawn`, `scope`, `spawn_scoped`, `JoinHandle::join` | clippy ban |
| Nothing waits or spins: no `sleep`, `park`, `park_timeout`, `yield_now`, `spin_loop`, `Condvar`, `Barrier`, `Child::wait`, `Child::wait_with_output`, `Command::output`, `Command::status`, and RustEE's `spin_wait::await_while` and `await_termination` | clippy ban |
| No channels: no `mpsc` (`channel`, `sync_channel`, `Sender`, `SyncSender`, `Receiver`) | clippy ban |
| No locks: no `Mutex` or `RwLock`; state is owned by a sink or a source and polled one frame at a time | clippy ban |
| No blocking I/O: no `std::fs::{read, read_to_string, write, copy, read_dir, metadata}`, `File::open`, `File::create`, `OpenOptions::open`, `io::stdin`, `TcpStream`, `TcpListener::accept` | clippy ban |
| No waiting CUDA calls: the public wrappers (`CudaLibrary::synchronize`, `DeviceBuffer::copy_from_host` and `copy_to_host`, `PinnedPool::trim`) in every crate that links cuda, and inside cuda the generated `EuhedralCuda` methods behind them (synchronize, synchronous copies, `cudaFree`-style frees). A call through a generated function-pointer field is invisible to clippy: give it the same scoped allow | clippy ban (`allow-invalid`: active where the cuda crate is linked) |
| The environment is read in one place: no `std::env::var`, `var_os`, `vars`, `vars_os` outside the settings crate and a binary's `main` | clippy ban |
| No fully qualified names: import the type (`use std::mem;` then `mem::swap(&mut a, &mut b)`, not `std::mem::swap(..)`); a path of more than two segments from a crate root is flagged | `absolute_paths` lint, `absolute-paths-max-segments = 2` in `clippy.toml` (`use` items are not checked) |
| Libraries do not print | `print_stdout`, `print_stderr` lints |
| No `dbg!`, `todo!`, `unwrap()` or `expect()` in library code (tests may unwrap and expect) | `dbg_macro`, `todo`, `unwrap_used`, `expect_used` lints; `allow-unwrap-in-tests`, `allow-expect-in-tests` |
| Every `unsafe` block states why it is sound | `undocumented_unsafe_blocks` lint |
| Dependencies point to lower layers only, in layers 0 to 5 (hub-deps, test-support, settings, host-gemv: 0; edrl, runtime, cuda, test-host: 1; tokenizer, model: 2; api-protocol, engine, quantization: 3; api-server, eval: 4; server, quantize, bench: 5): no peer, no dev-dependency on a higher layer, a dev-dependency on the crate itself allowed; `hub-deps`, `test-support`, `settings`, `host-gemv`, `edrl` and `cuda` depend on no workspace crate except `test-support` in dev (and `edrl` and `cuda` on themselves); `test-host` depends only on `settings`; `tokenizer` depends only on `edrl` and `runtime`, and `server` only on `settings`, `runtime` and `api-server`; `xtask` and `bazel-gen` depend on no workspace or RustEE crate, and nothing depends on them; two edges are allowed until they are removed: the engine's dev-dependency on `bench` and quantization's normal dependencies on the engine and the API protocol | layer check |
| Configuration is parsed in one place: only the settings crate depends on `serde_yaml_ng` | layer check |
| Only the test-host, runtime, cuda, model, engine, quantization, api-server, eval, server, quantize and bench crates depend on a RustEE crate; cuda depends on no crate of ours and externally only on `euhedral-data-structures`, `euhedral-gpu`, `euhedral-graph`, `euhedral-io`, `libloading` and `thiserror` | layer check |
| No crate depends on `level-zero*`, `opencl3`, `ocl` (hardware agnosticism) or `core_affinity` (worker CPUs are never pinned) | layer check |
| `test-support` and `test-host` are dev-dependencies only | layer check |
| Every library crate's `clippy.toml` equals `clippy-no-wait.toml` | layer check |

### Making a justified exception

An exception is a scoped `#[allow]` on the smallest item that needs it, with a `reason` that names the rule:

```rust
#[allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O: the configuration file is read once at startup, before the lattice exists"
)]
fn read_file(file: &Path) { /* ... */ }
```

- A call that has no non-blocking form (startup, shutdown, a test fixture) gets the allow where it is called, never a
  crate-wide one. A test file may carry a file-level allow for its fixtures.
- Never edit one crate's `clippy.toml` to loosen it: the `sources` test fails on any difference. To change a ban, change
  `clippy-no-wait.toml` and copy it to every library crate.
- A new library crate gets a copy of `clippy-no-wait.toml` as its `clippy.toml` and `[lints] workspace = true`, and a
  row in the layer table of `tools/bazel-gen/tests/layering.rs`. A new binary is added to `BINARIES` in `tools/bazel-gen/tests/sources.rs`.
- A layer or external-dependency exception is a change to the tables in `tools/bazel-gen/tests/layering.rs`, reviewed as a change
  to the architecture.

## Kernel launches through RustEE

`crates/cuda/src/launch/` holds the engine's kernel launches as data. `catalog.rs` lists every kernel the engine launches
(name, source module, architecture-specific target, shared-memory opt-in, programmatic dependent launch) and the
planned launch the family files produce. Two files turn a plan into work on a RustEE lane:

- `load.rs` compiles the kernel modules the catalog names through `euhedral-gpu`'s NVRTC path, from the sources the
  native library installs (`share/euhedral_cuda`), with the native loader's options, the bundled NVRTC and the native
  loader's include paths, in the device's own machine code (a PTX-only compiler is refused). `load` returns a
  `KernelTable` indexed like the catalog: each kernel is a RustEE kernel handle (the architecture-specific modules
  compile for the architecture-specific target, and each kernel is opted in to the dynamic shared memory the catalog
  records), or unavailable with a typed reason.
- `queue.rs` enqueues a planned launch on any `LaneEnqueue`, writing its tensor maps (encoded by the driver) and the
  sized argument words into one argument buffer per thread that is reused in place, with the launch's programmatic flag.

The device tests `kernels_gpu` (ignored by default) check that every catalog kernel resolves with parameters a
plan can pass and print the module compile and load times.

## Native library

`cargo xtask native [--product linux-x64|windows-x64] [--force-download]` builds the CUDA library of each product in
`native/native-products.json` (every product without `--product`) with the pinned Zig (`ZIG` names it, else `zig` on
the path) into `build/native/<product>/`: `lib/` (the library, the CUDA runtime and NVRTC), `share/euhedral_cuda/` (the
kernel sources), `cuda/include/` (the headers NVRTC compiles against) and `files.sha256`. The CUDA headers and
libraries are the pinned 13.1 redistributables, downloaded with `curl` into `$XDG_CACHE_HOME/euhedral-cuda/` (else
`xtask/cuda-cache/` under the Cargo target directory), checked against the SHA-256 values of the manifest and
unpacked under `build/cuda-dev/<product>`; for the host's own product, `CUDA_HOME` or `CUDA_PATH` selects an installed
toolkit instead (`--force-download` ignores it). Headers that disagree, or a toolkit without the libraries, are
refused. `cargo xtask native-verify [--product <id>]` checks a built tree: the kernel sources equal `native/src`, the
library imports the CUDA runtime of its platform, and `files.sha256` lists the files there. Rust links llguidance as a
crate, so the tree carries no llguidance library.

## Server bundle

`cargo xtask bundle --product linux-x64` (or `windows-x64`, on Windows or cross-built on Linux x86-64 with `cargo zigbuild` for
`x86_64-pc-windows-gnu`) builds `euhedral-server` in release and
assembles a runnable directory from it and the native product in `build/native/<product>` (build it with
`cargo xtask native --product <product>` first; `--native <dir>` and `--out <dir>` override the product and output
directories). The result is `build/bundle/euhedral-server-<product>/` and an archive of it (`.tar.gz` for linux-x64, `.zip` for windows-x64, where the server is `bin/euhedral-server.exe` and `lib/` holds the DLLs):

```text
bin/euhedral-server
lib/                  the CUDA library, CUDA runtime and NVRTC
share/euhedral_cuda/  the kernel sources
cuda/include/         the CUDA headers
files.sha256          the manifest of the kernel sources
```

Unpack it anywhere and run `bin/euhedral-server --config <file>`: with no `host.native-cache` set, the server finds
`lib/` beside `bin/`. CI builds both products' archives in the `native-package` job, cross-building the Windows server on Linux, and uploads them as
`rust-server-linux-x64` and `rust-server-windows-x64`; a missing or empty input fails the job.

`docker build -f rust/Dockerfile .` (from the repository root) puts the linux-x64 bundle and `euhedral-health-probe`, the
image's health check, into the distroless image; see `docs/OPERATIONS.md`.

## Runtime

`euhedral-inference-runtime` (`crates/runtime`) holds the host-side building blocks the higher crates share: `Handoff`, the
closure frame `OnceFrame`, `HostRuntime` (a lattice with its asynchronous I/O and a pool of closure frames), seeded
`Random` and `SplittableRandom` generators in the style of Java's (`java_random`), and the file and lattice
configuration helpers.

## Quantization

`euhedral-inference-quantization` (`crates/quantization`) is the library behind the quantization tools, with the `.npy` and `.npz` formats (`npy`,
`npz`). `euhedral-inference-quantize` (`crates/quantize`) is the command line, a binary called `quantization` that
dispatches the quantization commands. A command whose work is not wired yet exits with code 3; `train-blocks`,
`train-model` and `rotate` are not part of this tool.

## cuBLAS and cuSOLVER

`crates/cuda/src/math.rs` loads NVIDIA's cuBLAS, cuSOLVER, cuSPARSE and nvJitLink libraries from a directory the caller
names (`MathLibraries::load`), and gives each lane one `LaneHandles` whose calls (BF16 and FP32 GEMM, the Cholesky
factor, inverse and solve) enqueue on the stream the lane lends. Nothing waits; the `info` word of a factorisation is
read after the queue retires the work. The device tests (`math_gpu`) take the directory from
`euhedral.quantization.cuda-libraries` (`EUHEDRAL_TEST_QUANTIZATION_CUDA_LIBRARIES`) and skip without it.

Test settings are looked up in this order: `EUHEDRAL_TEST_<KEY>` in the environment, then `~/.config/euhedral/test.properties` (or the file named by `EUHEDRAL_TEST_CONFIG`), then `gradle.properties` in the Gradle user home.

## Benchmark

`euhedral-bench` (crate `euhedral-inference-bench`) measures the Rust engine with its configuration
files (`rust/resources/bench/configs`) and writes rows in its result schema (`euhedral-inference.benchmark-result` version 1,
`implementation` `rust`):

```text
cargo run --release -p euhedral-inference-bench -- run CONFIG.json [--fork-id ID] [--validate-only]
cargo run --release -p euhedral-inference-bench -- dump --artifact FILE --prefix N --steps N --out FILE
```

A configuration that asks for something this engine does not do is refused with the reason, never run with the request
dropped: `prefixCacheBytes` above 0 (the prefix cache is on only for prefix scenarios), a negative value, unknown fields,
and `temperature`, `topK` or `topP` without `generation.mode` `sample`. `cpus`, `excludeCpus` and `excludeCores` resolve
to the set of processors the engine's workers may use, and `sample` runs the seeded sampler. The binary is a thin `main.rs`
over the library: the library prints and exits nowhere, and its few blocking file calls are scoped exceptions; `main.rs`
carries the print exceptions and starts, then waits for, each request. The decode rate runs from the first token found to
the last token found.

### Quality tools

```text
euhedral-bench score --artifact FILE --results FILE (--reference R.kld --name NAME)... [--values DIR] [--config YAML]
euhedral-bench drift --artifact FILE --prefix N --steps N --candidate host-tier|exact [--config YAML]
```

`score` forces each chunk of a llama.cpp reference (`.kld`) on a fresh sequence: a prefill of N / 2 + 1 tokens, then the
rest teacher-forced one row at a time (the rows a verification of up to 8 tokens gives). Each logits row is copied,
its reference record is read with `AsyncIo`, and the row is scored in a frame of the `host` lake: NLL, reference NLL, KL over the reference entries above the -16 floor, top-1 agreement and the
probability difference. The summary lines are appended to `--results`; `--values DIR` writes
`DIR/NAME.values` in the format `tools/t5/run.py` reads (`--rust-bench PATH`).

`drift` decodes `PREFIX + STEPS` forced tokens of the corpus document twice and compares the second run's final hidden
state and logits row with the first's at every step: the first on the default settings (all layers on the GPU), the
second on `--config` (`host-tier`, which needs it) or on the same settings (`exact`, which must agree bitwise). It
exits 1 when the mean KL reaches 1e-2, when more than 2% of the steps flip top-1 with a lead above 0.25, when the
median peak 32-step hidden error reaches 12%, or when the median late/early hidden error is above 1.5.

