# Euhedral CUDA native ABI

This directory contains the plain C ABI used by the Rust binding (`rust/crates/cuda`).

The engine requires an NVIDIA Blackwell GPU (compute capability 12.x); the engine refuses any other device.

The minimum CUDA header/runtime ABI is 13.1.x. An installed newer CUDA 13.x toolkit is accepted
when its headers and target libraries are complete. The host must also provide the CUDA driver library and NVRTC runtime; the driver must
support the target GPU. This native layer does not install or manage NVIDIA drivers.

## Source layout

`src/host/` holds the C ABI compiled into the library. It accepts opaque device addresses and knows nothing about Euhedral frames. The Rust
engine plans and launches every kernel itself (RustEE lanes and graph capture); the library only allocates and copies memory, reports the
device, compiles the kernel modules with NVRTC and answers what the device can run:

| File | Entry points |
| --- | --- |
| `euhedral_cuda.c` | Memory allocation (device, pinned host, huge-page host weights), memory and device queries, the calling thread's selected stream, host-device copies. |
| `cuda_kernel_loader.c`, `.h` | Compiles an installed CUDA module root once per process with NVRTC and loads it, on a dedicated thread with a large stack (NVRTC overflows a worker thread's). Ordinary modules compile to the device's own cubin (`sm_<major><minor>`); the modules that use arch-specific instructions (`q3_mx`, `nvfp4_native`) compile for `sm_<major><minor>a`. No PTX is left for the driver to JIT. Also holds the exact-numerics selection. |
| `kernel_table.{c,h}` | A table of kernels: loads each entry's module once and answers whether an entry runs on this device. Entries name their module root, so a table may span modules. |
| `linear_kernels.c` | The shared `linear` table: `linear_kernel_count`, `linear_kernel_name` and `linear_kernel_available`. |
| `qwen4_ops.c` | The names of the Flash-Next (`qwen4_exp`) kernels: `qwen4_kernel_name`. |
| `nvfp4_native.c` | Whether the native FP4 tensor-core route runs on this device, and the scratch one native linear needs. |
| `q3_mx.c` | Whether the block-scaled MXFP8 route for Q3/Q4/Q5 linears runs on this device. |

The kernels' dispatch (row-count routes, exact numerics, the scalar references) is the Rust launch planner's (`rust/crates/cuda/src/launch`).

Every other file under `src/` is CUDA source, installed unchanged at the same relative path under
`share/euhedral_cuda/` next to the library. Each domain folder's `kernels.cu` is the NVRTC module
root the Rust engine loads through NVRTC; its headers are that module's leaves and strategies:

| Folder | Module contents |
| --- | --- |
| `common/` | Shared device helpers (`pdl.cuh`: programmatic dependent launch). |
| `embedding/` | Q3 row-split (`ROW_SPLIT_K128_V1`) and P2E2 embedding to BF16 hidden states. |
| `norm/` | Standalone BF16 RMSNorm. |
| `elementwise/` | Residual add, residual RMSNorm (including the one-row kernel) and SwiGLU. |
| `linear/` | BF16-to-FP32 linear. |
| `q3/`, `q45/` | Q3 and Q4/Q5 weight formats: layout, numerics, the one-row contiguous decode kernel and its 2 to 8 row twins; `q3/p2e2.cuh` holds the lossless P2E2 decode and expansion kernels. |
| `q3_mx/` | Prefill on block-scaled MXFP8 tensor cores for Q3, Q4 and Q5 linears and the paired gate/up SwiGLU region (`sm_12xa`). |
| `nvfp4/` | NVFP4 weights (plain and SD4 scale tables): scale-table helpers, the tensor-core decode kernels for 1 to 8 rows. |
| `nvfp4_native/` | Native FP4 tensor-core route: activation quantization, the 128x128 linear, the paired gate/up SwiGLU tile and the skinny kernels up to 64 rows (`sm_12xa`). |
| `reference/` | Scalar references (Q3, Q4/Q5, NVFP4 plain and SD4; `trellis.cuh`, included by the trellis module). |
| `gdn/` | Gated DeltaNet control, projections, convolution, recurrence and gated RMSNorm. |
| `attention/` | NVFP4 KV append, QK norm/RoPE, per-head and GQA decode attention with row twins, the 32-row prefill tile and the producer-warp FA2 prefill kernel, and the exact twins and single-warp controls used as test oracles. |
| `sampling/` | Greedy token selection on the device (argmax over the final logits row). |
| `qwen4/` | The Flash-Next (`qwen4_exp`) operators: BF16 linear, embedding gather, grouped RMSNorm, the hyper-connection mix and injection, the per-layer embedding (n-gram record expansion, gate, dilated convolution) and the rows of its convolution history, and (with the model's other blocks) the GDN control and gated norm, the router and the shared expert's SwiGLU. [docs/flash-next/FLASH_NEXT_EXECUTION.md](../docs/flash-next/FLASH_NEXT_EXECUTION.md). |
| `trellis/` | Trellis (EXL3) linear kernels, module root `trellis/kernels.cu`, the entries of the `linear` table: the input prepass (`suh`, 128-point Hadamard), the row-exact FP16 tensor-core GEMM that decodes trellis tiles in registers (fused epilogue, or K-split partials and `epilogue.cuh`), decode to BF16 for prefill and the epilogue of the BF16 route. `codebook.cuh` is the one decode source (mul1 codebook, ring window, tensor-core order, Hadamard butterfly); the quantization module compiles it too. `reference/trellis.cuh` is the scalar reference, compiled into this module. |
| `dflash/` | The DFlash2 drafter: BF16 tensor-core linear (rows independent of the row count), Qwen3 RMSNorm, grouped dynamic convolution, Q/K norm and RoPE, the context ring append, sliding-window block attention on tensor cores (key splits and a merge), SwiGLU, top-16 and the candidate selector, each rounding where the published PyTorch model rounds. |

Includes within a folder are relative; includes across folders name the path from the tree root
(`common/pdl.cuh`, `nvfp4/nvfp4.cuh`), which NVRTC resolves through the installed root.

The exported C API (`include/euhedral_cuda.h`) falls into these groups:
- configuration: `set_include_directory` (the CUDA headers NVRTC compiles against), `select_exact_numerics`;
- memory and transfers: `euhedral_cuda_malloc`/`free`, the stream-ordered `malloc_async`/`free_async`, `host_malloc`/`host_free`,
  `host_weights_malloc`/`free`/`device_pointer`, `device_memory_info`, `copy_host_to_device`, `copy_device_to_host`, `synchronize`;
- device: `multiprocessor_count`, `compute_capability`;
- the calling thread's selected stream: `stream_select`, `stream_clear`;
- route availability: `nvfp4_native_available`, `nvfp4_native_scratch_bytes`, `q3_mx_available`;
- kernel tables: `linear_kernel_count`, `linear_kernel_name`, `linear_kernel_available`, `qwen4_kernel_name`.

## Tests

`tests/` holds the native Python/CUDA tests. They compile a source with the pinned NVRTC runtime and launch its kernels on the device,
and skip when the runtime or a GPU is unavailable; the pinned runtime is built by `cargo xtask native`. Several tests (attention, MXFP8, native FP4) need
NumPy. `gpu_harness.py` is the shared harness (NVRTC compilation, module loading, launches); the tests are:

| Test | Covers |
| --- | --- |
| `test_pdl_wait.py` | The wait rule of programmatic launch, by source (`pdl_wait_check.py`): every kernel that calls `euhedral_pdl_begin()` does so as a top-level statement before any `return` and before any use (read or write) of a pointer parameter (address arithmetic and `const` model weights excepted), following helpers within the kernel's own translation unit; every kernel the Rust launch catalog registers reaches the wait. A structural source parser, not libclang; the gaps are listed in its docstring. Host only, run by the CI `native-package` job. |
| `test_dflash.py` | The DFlash2 operators against NumPy oracles with the reference's rounding points: convolution, top-16 and selector bit for bit, the linear's rows identical at every row count. |
| `test_q3_kernels.py` | Q3 reference against FP64, contiguous decode against the reference, the 2 to 8 row twins bit for bit one-row. |
| `test_q45_kernels.py` | Q4/Q5 reference, contiguous decode, row twins, the capped grid. |
| `test_q3_conversion.py` | The device-level Q3 scale-conversion contract. |
| `test_q3_mx.py` | The MXFP8 route: activation quantizer, Q3/Q4/Q5 linears, split-K and the gate/up kernel against FP64 (`sm_12x`). |
| `test_q3_p2e2.py` | P2E2 decode, expansion and embedding kernels bit for bit against the row-split routes. |
| `test_trellis.py` | The NumPy decoder against the golden tiles, device decode bit for bit, the prepass bit for bit, the tensor-core route and the prefill route against float64, n rows bitwise equal to n one-row launches, the scalar reference, and the FP16 range of the prepass (`trellis_reference.py` is the oracle). |
| `test_nvfp4.py` | NVFP4 decode at both tiles (rows bitwise one-row), the scalar reference, and the SD4 kernels against the plain kernels. |
| `test_nvfp4_native.py` | The native FP4 route: quantizer, linear, paired gate/up and skinny kernels against FP64, the paired tile bit for bit the linear plus the elementwise SwiGLU, determinism, SD4 (`sm_12x`). |
| `test_attention_nvfp4.py` | NVFP4 KV format and attention against a mathematical oracle, the GQA decode kernel and the row twins bit for bit. |
| `test_gdn_convolution.py`, `test_gdn_recurrence.py` | GDN convolution and recurrence against the frozen reference kernels. |
| `test_gdn_chunk_recurrence.py` | The chunked GDN recurrence against the float64 row recurrence on four input regimes (state error, share of outputs equal to the rounded reference), and its bit invariance under the block size, under cuts on the 16-row chunk grid, for prompts ending mid-chunk, and for a one-row launch (needs NumPy). |
| `test_gdn_chunk_prepare.py` | The chunked GDN recurrence's control blocks (T, M and the per-row scalars) against a float64 host computation: a full chunk, partial chunks with their padding rules, and an alpha of exactly 0. |
| `test_qwen_regions.py` | Fused regions (control, residual norm, row-owned QK norm/RoPE) against the unfused numerical boundaries. |
| `test_sampling_argmax.py` | Device greedy selection against the host argmax, and the scored selection against the host log-softmax. |
| `test_products.py` | The installed CUDA products against `native-products.json`. |

`native-products.json` defines the two supported targets: `x86_64-linux-gnu` (`linux-x64`)
and `x86_64-windows-gnu` (`windows-x64`). There is no macOS CUDA product. `cargo xtask native` builds
both products, each into the layout the server bundle carries, at `build/native/<product>/`:

- `lib/`: the CUDA library, and the CUDA runtime and NVRTC (with its builtins) it links;
- `share/euhedral_cuda/`: the runtime-compiled CUDA tree, which `cargo xtask native-verify` checks equals `src/`;
- `cuda/include/`: the CUDA headers NVRTC compiles the kernels against;
- `files.sha256`: every file's SHA-256 and relative path.

The Linux library carries the search path `$ORIGIN`, so it finds the runtime beside it; on Windows the engine loads the
runtime DLLs from the same directory by full path before the library. The engine passes the headers' directory
(`cuda/include` beside `lib/`) to the library (`euhedral_cuda_set_include_directory`). `cargo xtask bundle` puts a
product and the server binary into one directory (`rust/README.md`).

For ordinary builds the pinned CUDA 13.1 redistributables are used. Set `CUDA_HOME` or
`CUDA_PATH` to explicitly select an installed matching host toolkit instead; merely installing
one at `/usr/local/cuda` or under Program Files does not override the pinned default. A newer
host NVRTC can emit PTX the installed driver cannot JIT, even if its headers and libraries link.
The selected host toolkit must have headers at version 13.1 or higher,
the runtime/NVRTC link libraries, and the target driver stub/import library. When no suitable
host toolkit is selected, `cargo xtask native` downloads the official NVIDIA 13.1 cudart, NVRTC, CUDA CRT,
and CCCL redistributable archives for each target, checks the SHA-256 values in the manifest,
and caches them under the user cache directory. The Windows driver import is generated with the
pinned Zig `dlltool` from an explicit driver ABI export list; it does not link the host's
Linux driver stub or NVIDIA's Windows static loader. Downloads include no NVIDIA kernel driver.
Rust links llguidance as a crate, so the products carry no llguidance library.

Use Zig 0.16.0 (the version recorded in `mise.toml`; `ZIG` names another binary). Build and verify the products with:

```text
cd rust
cargo xtask native
cargo xtask native-verify
```

`--product linux-x64` or `--product windows-x64` selects one product, and `--force-download` chooses the pinned 13.1
archives over an installed toolkit. Windows cross builds still require Windows CUDA import libraries, never Linux
`.so` files. Only the matching product is executed in the device tests, which load it from its layout; a compatible
host driver is still required.

Build and test with the tasks of `mise.toml`:

```text
mise run rust-native         # cargo xtask native --product linux-x64
mise run rust-native-verify  # cargo xtask native-verify --product linux-x64
mise run native-test         # python3 -m unittest discover -s native/tests -p 'test_*.py' (needs a GPU)
```

### Bazel

On a Linux x86-64 host the products are also Bazel targets, built from the same description (`native-products.json`,
through `cargo xtask native-pinned`): `//native/bazel:linux-x64` and `//native/bazel:windows-x64` produce the tree
above, `files.sha256` included. The pinned Zig 0.16.0 (`@zig_linux_x86_64`) and the CUDA archives
(`@cuda_linux_x86_64`, `@cuda_windows_x86_64`, fetched from `downloadRoot` and checked against the manifest's SHA-256
values) are external inputs; the build never looks at an installed toolkit. The build runs on a copy of `native/`,
because Zig's directory install skips the links a Bazel sandbox holds.

`//native/bazel:kernel_images` compiles the kernel modules of the catalog (`rust/crates/cuda/src/launch/catalog.rs`)
once, without the card: one action per module, each a process of its own with the loader's options and headers, the
NVRTC bundled in the product, and the target of the build setting `//native/bazel:device_arch` (12.0, the CI card).
The compiler is pinned (`compiler = "13.1"`, the major and minor of `cudaVersion`; `products_test` checks the two
agree): an action fails on any other NVRTC. The actions read a small tree of their own, made from the product: the
kernel sources, `cuda/include` and the bundled NVRTC. A change to the C++ sources changes the product and not that tree,
so no image is compiled again for it; a changed archive, NVRTC or kernel source reruns the images. The library is built
with `-ffile-prefix-map`, so its bytes do not depend on the path of the checkout or of a sandbox. A clean output base
builds both products and the images in 60 s (plus 54 s to fetch the archives and Zig); one compile at a time takes 77 s
in all, the longest module (`trellis_fp8`) 31 s, and the largest peak is 0.47 GB, so each action declares one CPU and 1 GB.
The products and the images carry the tag `gpu`, which the Windows commands filter out, and `products_test` carries
`linux-x64-host` (it builds both products with Zig on a Linux x86-64 host), which they filter out too. No target names a
platform.

The device tests take the library and the images from the build (`EUHEDRAL_TEST_CUDA_LIBRARY` and
`EUHEDRAL_TEST_KERNEL_IMAGES` are set by their rule). The images are a test seam: the engine's start takes them as an
argument (`EngineRuntime::start_composite_with_images`; the production starts pass none), and the test support code
reads the setting. The server's test build does the same: its binary reads `EUHEDRAL_TEST_KERNEL_IMAGES` behind the
cargo feature `test-kernel-images`, which is off by default and in every bundle, image and release build (the self
dev-dependency of the server crate turns it on for its tests; the `sources` test of bazel-gen refuses the feature in a
default feature set or a normal dependency). The manifest names the digests of the kernel sources, of the compile options
(flags, headers and include layout of every module), of `cuda/include` and of the NVRTC library, the compiler version and
the target; the loader refuses a set that differs in any of them, or lacks a module, with an error naming both values.
Production starts compile from the installed sources. The standard Flash startup on Linux x86-64 can reuse checked
compiled modules from a manifested installation, as described in [Starting](../docs/OPERATIONS.md#starting). Flash startup
with a compact expert companion uses the same cache for ordinary modules and caches its two architecture-specific
modules under their own keys. Two one-time proofs ran on the RTX 5090 and were then deleted, so that no
test of a card group compiles the catalog: the images hold the kernels the product compiles (every kernel's name, local
memory, parameters and shared-memory limit were equal), and an engine on the 27B NVFP4 artifact generated the same 128
greedy tokens with images and with compiled kernels, started in 21.4 s with images and 130.0 s compiling (peak 16.8 GB
of host memory, 12.7 GB on the card). The cuda crate's `kernels_gpu` test compiles the whole catalog cold in about 80 s
(the figure the images avoid); the module cache is proved on one small module in a temporary directory.
Quantization's own seven modules (`gptq`, `trellis`, `score`, `rows`, `mtp`, `drafter`, `train`; compiled with
`--std=c++17` from sources the quantization crate holds) are not in the images and compile on the card in each test
process that loads them. Measured on the card in one process: `trellis` 6174 ms, `train` 1619 ms, `gptq` 983 ms,
`drafter` 379 ms, `score` 174 ms, `mtp` 62 ms, `rows` 51 ms: 9.44 s for the seven. Summed over the quantization
device targets by the modules each loads (`trellis` in three, `drafter` and `train` in two, `gptq` in two) the compile
is about 26 s a run. The product paths of quantization do not take images.

`//native/bazel:pdl_wait_test` and `//native/bazel:products_test` run the host tests `test_pdl_wait.py` and
`test_products.py` (Python 3 from the machine's PATH).

The device tests of the Rust crates that load a model are listed in `docs/evaluation/TESTING.md`. Do not overlap them on one GPU.

The runtime needs only a compatible NVIDIA driver installed on the host (or injected by NVIDIA
Container Toolkit); the product layout carries the CUDA user-space runtime, NVRTC and headers.
Driver stubs and development import libraries are for linking only, not runtime deployment.
