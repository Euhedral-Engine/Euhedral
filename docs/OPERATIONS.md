# Operations

## Settings

The server reads one YAML file, `--config <path>` (or `EUHEDRAL_CONFIG`). [config/euhedral.example.yaml](../config/euhedral.example.yaml)
sets every key and says what it does, its default, and whether it is required; the minimal file is `model.artifact`
and `model.name`. Any key can also be set, or overridden, by the variable named `EUHEDRAL_` plus the
key path in capitals with `.` and `-` as `_`: `model.artifact` is `EUHEDRAL_MODEL_ARTIFACT`. `PORT` also sets
`server.port`. An unknown key, an invalid value or a variable of a retired name stops the server before anything loads,
with every problem named on its own line of standard error and exit status 2.

`mise deploy <file.yaml|.env>` reads the host model path, model name, and port from the supplied file and
handles the image build and mounts. YAML uses `model.artifact`, `model.name`, and `server.port`; `.env` uses
`EUHEDRAL_ARTIFACT_FILE` (or `EUHEDRAL_MODEL_ARTIFACT`), `EUHEDRAL_MODEL_NAME`, and `EUHEDRAL_SERVER_PORT`
(or `PORT`). Relative host paths resolve from the settings file's directory. Deploy mounts the artifact at
`/models/model.edrl` and overrides the container setting to match. The server never reads `.env`.
See [Docker deployment](DEPLOYMENT.md) for both formats and the cutover checks.

| Setting | Default | Meaning |
|---|---|---|
| `model.artifact` | required | The `.edrl` artifact to serve. It carries the checkpoint's tokenizer, chat template and special-token ids ([Artifacts and their tokenizer](#artifacts-and-their-tokenizer)). |
| `host.native-cache` | the user's cache directory | Where the jar unpacks its native files (the CUDA library, llguidance, the CUDA runtime and NVRTC, kernel sources and CUDA headers), in a subdirectory named by their content hash: `$XDG_CACHE_HOME/euhedral`, else `~/.cache/euhedral`; `%LOCALAPPDATA%\euhedral` on Windows. Servers started together share one copy. The directory is per user (keep it `0700`): give each user their own, or leave the default. The Rust server has no jar to unpack: it loads the CUDA library from `lib/` under this directory when it is set, else from `lib/` beside the executable. |
| `host.cpus` | every available processor | Processor IDs or ranges for the engine's worker threads, for example `2-5,8`; Euhedral pins one worker per selected core. |
| `model.qwen4-int8-output-head` | `off` | Path to the INT8 output-head companion for the supported Qwen4-35B-A3B NVFP4 artifact. Produce it with `quantization export-int8-head --artifact MODEL.edrl --out HEAD.int8`. The server checks the companion against the Qwen4 source head descriptor before admitting it. Set `off` and restart to restore the artifact's BF16 head. Use ordinary inference with speculative decoding disabled. |
| `model.qwen4-compact-expert-bank` | `off` | Path to the lossless Qwen4 expert-bank companion for ordinary FP8 KV runs. Use a companion produced from the same EDRL artifact you serve. See [Lossless expert companion](flash-next/FLASH_NEXT_EXPERTS.md#lossless-expert-companion). |
| `model.name` | required | The name clients send as `model`. |
| `sampling.temperature` | 1.0 | Temperature for a request that sets none; 0 is greedy decoding. |
| `sampling.top-k` | 20 | Top-k for a request that sets none (the OpenAI APIs have no field for it); 0 keeps every token. |
| `sampling.top-p` | 0.95 | Top-p for a request that sets none, above 0 and at most 1. |
| `context.max-tokens` | 32768 | The longest prompt plus completion. The engine keeps device memory for that much KV cache and holds weights in pinned host memory when both do not fit. At most the model's 262144 positions. |
| `prefix-cache.flash` | off | Set to `single-tenant` to share one prompt checkpoint within a Qwen4 MoE server. Use only when all users may share prompt history. |
| `prefix-cache.size` | 4GiB | Pinned host memory for the dense prefix cache or the Flash device checkpoint cap. 0 disables the dense cache and conflicts with explicit Flash sharing. |
| `prefix-cache.checkpoint-tokens` | 2048 | Prompt tokens between dense checkpoints, a multiple of 512. Flash uses the natural prefill width. |
| `prefix-cache.copy-piece-bytes` | 16MiB | The most bytes one prefix-cache copy moves at a time. Only the Rust engine reads it. |
| `context.kv-cache-format` | the artifact's (`nvfp4`) | The attention cache format: `nvfp4` (144 bytes per head row), `fp8` (272 bytes: H256-rotated E4M3 codes with a power-of-two scale per 16 values) or `bf16` (512 bytes, the keys and values as computed). `auto` is `nvfp4` for a quantized model. Flash-Next accepts `auto`, `nvfp4`, and `fp8`. The engine sizes the context's device memory by it ([ATTENTION_DECODE.md](kernels/ATTENTION_DECODE.md#cache-formats)). |
| `speculation.mode` | `artifact` | `artifact` drafts with the drafter the artifact carries (DFlash2 when it holds one, else MTP); `mtp` and `dflash2` choose that drafter on an artifact that holds both, and the load is refused, naming the setting, the value and the file, when the artifact lacks the one chosen (with `mtp` the DFlash2 objects are not loaded); `none` loads no draft layer, draft head or draft state and never drafts. Only the Rust engine reads it (`quantize reference` and `quantize score` set `none`). |
| `batching.max-sequences` | 1 | Generations that run at once, each with its own sequence state (KV cache, recurrent state, workspace) in device memory. Requests beyond it wait in the queue below. `0` takes as many as fit without holding back more weights in host memory than one sequence does; `1` or more is planned exactly as asked, and weights leave the device to make room. Flash-Next artifacts always run one sequence, and `0` yields 1 without a speculation profile or on DFlash2. |
| `context.kv-cache-on-gpu-tokens` | 65536 | Tokens of each sequence's attention cache that stay in device memory. When the weights and every sequence's whole cache do not fit, the pages past this many tokens move to pinned host memory before any weight leaves the GPU, and each attention layer copies them in before it reads them ([ATTENTION_DECODE.md](kernels/ATTENTION_DECODE.md#cache-pages-in-host-memory)). Raise it to keep more of the cache on the GPU at the price of weights in host memory; lower it to fit longer contexts or more sequences. |
| `batching.max-tokens-per-pass` | the prefill chunk | The most rows one shared decode or verification pass holds; lower it to bound a pass. It also caps the sequence count `batching.max-sequences: 0` chooses. |
| `batching.max-sequences-per-pass` | unlimited (1 with DFlash2) | The most sequences one shared pass serves; with DFlash2 a pass serves one. |
| `batching.forced-rows` | 0 | The rows one step of a teacher-forced run takes at a time (scoring a context against a reference). Every sequence is sized to verify that many rows, so a larger value costs device memory; 0 or 1 sizes nothing for it and forces one row a step. Only the Rust engine reads it. |
| `batching.prefill-chunk-tokens` | `auto` | The rows the workspace holds per pass, the longest prefill chunk it runs. For dense models, `auto` resolves once at start to the largest power of two, at least 512, that the model allows (at most the DFlash2 drafter's window when it drafts, and dividing the prefix cache's checkpoint interval when the cache is on, at most 2048) and whose plan fits the device without moving more weights or cache to the host than the 512 plan does; the log names the choice. On the dense path, a numeric value is kept exactly and refused at start when it is above the drafter's window or the checkpoint interval, when the prefix cache is on and it is not a multiple of 256 or does not divide the interval, when the prompt recurrence is `chunked` (the default) and it is not a multiple of 16, or when its plan does not fit. With the cache on, a prompt's chunks also end at each checkpoint, so they can be shorter than this; the prompt's state is the same however it is cut. When even 512 does not fit, the start fails as an oversize plan does. |
| `memory.host-limit` | automatic | Host memory the engine may use (pinned weights, the expert tier): by default what the machine can spare (90% of the available memory, never closer than 4 GiB to exhaustion, or as `memory.host-margin` says; no runtime reserve is subtracted). A value larger than the memory the machine (or the container's cgroup) can spare now stops the server at start, naming the setting; the same holds for `memory.host-weights-limit`. |
| `memory.host-margin` | the larger of 4 GiB and 10% of the available memory | Host memory kept for the system when the host budget is derived from what the machine can spare; `0` keeps none. It also covers the runtime's own use of host memory: the Rust engine subtracts no separate runtime reserve. Where the engine cannot learn the available memory (Windows today), nothing spills to the host unless `memory.host-limit` or `memory.host-weights-limit` is set, and a plan that needs host memory is refused naming them; the prefix cache keeps its `prefix-cache.size`. |
| `memory.staging-slots` | 4 | Pinned staging slots for weights that stream through host memory; for a Flash-Next plan, the slots of the device ring that staged fixed objects pass through. |
| `memory.disk-window-slots` | twice `memory.staging-slots` | Pinned window slots the artifact is read into for weights that stay on disk. Each holds the largest disk-backed object rounded up to 4 KiB, plus one 4 KiB block for an unaligned start. Must be a whole multiple of `memory.staging-slots` (one times it included); the plan is refused otherwise. |
| `memory.disk-read-piece` | each slot whole | The most bytes one piece of a read of the artifact moves for weights that stay on disk. A direct read keeps one request per piece on the device, so the default reads a slot whole, in one request. A value must be a multiple of 4 KiB and at most 2147479552 bytes (the I/O ring's limit); the plan is refused otherwise, naming the value. |
| `memory.host-weights-limit` | the host limit's pinnable part | Pinned host memory for host-backed weights and the disk window. |
| `memory.gpu-limit` | the free device memory | Device memory the residency plan, dense or Flash-Next, may use, at most what is free. |
| `memory.gpu-reserve` | 700MiB | Device memory a Flash-Next plan leaves free for other programs on the GPU, beside `memory.runtime-reserve`. The dense Qwen3.8 plan does not use it: its budget is the free memory, at most `memory.gpu-limit`. |
| `memory.runtime-headroom` | 320MiB | Device memory the Rust engine's plan keeps above what the workspace, the decode scratch, the first sequence's state and the MTP cache need, for what the driver takes after the plan is admitted: the code and local memory of each kernel family, loaded at its first launch. Counted where that demand raises `memory.runtime-reserve` above its value; below it the reserve's own slack pays. |
| `memory.runtime-reserve` | 1280MiB (1024MiB for a Flash-Next plan, which keeps the setting as its whole runtime reserve and takes no raise from the workspace) | Device memory the plan keeps beside the weights and the cache for the first sequence's GDN state, the execution workspaces, the shared scratch and the kernel modules loaded after the model. For the dense plan a floor: it raises the reserve to what the workspace, the decode scratch, the first sequence's state and the MTP cache need at the given settings (a larger `batching.prefill-chunk-tokens` or a longer context), and logs the raise. |
| `memory.pinned-buffer-pool` | 1/256 of the machine's memory, at least 64 MiB | Released pinned staging buffers kept for reuse. |
| `memory.weight-streaming.*` | 8, 1, 4, 2 | Flash-Next expert streaming: `concurrent-reads` (records read from the artifact at once), `read-split` (parts one record read is split into), `copy-streams` (CUDA streams copying experts to the GPU), `gpu-streams` (device lanes a step spreads over). |
| `memory.weight-streaming.qwen4-expert-routing` | `host` | `device-if-resident` preloads the complete calibrated Qwen4 NVFP4 expert bank before readiness and routes ordinary decode on the GPU. Eligible prompt chunks use grouped expert projections with host routing. Flash uses host routing when placement, model format, or kernel support prevents admission. |
| `host.task-parallelism` | 8 | Ingest sinks of each pool of ready host work: more spread the contention of the workers that publish and take frames. |
| `host.max-batch-size` | auto | Most frames a lattice worker takes from its cache at once (auto is the runtime's default). `1` or `2` makes the workers poll their caches one frame at a time, so other workers can steal what waits behind a heavy frame. |
| `host.copy-chunk-bytes` | 16MiB | The most bytes one read and write of a file copy moves; the quantization tools copy an artifact's content in pieces this size (`package-tokenizer --out`). An in-place `package-tokenizer` cuts the artifact back to its content before it writes the tokenizer section: a run that fails after the cut leaves the artifact without a section, and running the command again writes it. |
| `kernels.graphs.captures-per-view` | 0 | Zero disables capture. A positive value enables one graph per eligible GDN layer for resident Qwen4 decode. Dense sequences share an LRU cache sized by this value times the number of capturable views (decode, verification and draft). |
| `kernels.compile.stack` | 256MiB | Stack of the thread that compiles a kernel module at load; the compiler recurses deeply on the largest modules. Applies when the Rust engine loads its kernels through RustEE, which it does not do yet. |
| `kernels.rms-norm-decode-slices` | auto | Slices of the output pass of a one-row RMS norm (a decode step). `auto` is 40 on every card, the value chosen with the sliced kernel; 1 to 65535, and the output is the same for any count, so try other values on another card. |
| `kernels.fused-verify-from` | auto | The fewest keys at which the fused verifier kernel serves each of 0 to 8 verified rows, as nine comma-separated whole numbers or `never`. `auto` is `never,never,49152,16384,4096,2048,16384,16384,12288`, measured on an RTX 5070 Ti. The fused kernel serves only from 2048 keys, so entries below 2048 have no effect. |
| `kernels.nvfp4-single-term` | none | The NVFP4 linears of a prompt that quantize their activations to one term instead of two, which makes the prefill faster and changes its numerics, so the tokens it generates. `none` selects nothing (two terms everywhere). Otherwise clauses joined by `;`, each `kinds` or `kinds@first-last`: `kinds` joins names with `+` from `gdn_qk`, `gdn_vz`, `gdn_out`, `gdn_ab`, `attn_qk`, `attn_gv`, `attn_out`, `gate_up`, `down`, and the groups `gdn`, `attn`, `mlp` and `all`; `first-last` is an inclusive range of decoder layers (every layer when absent). An example is `mlp@22-63`. Applies to the NVFP4 linears of the decoder layers and to a prompt's rows only: trellis and BF16 linears, decode, verification, the drafters and the head keep their kernels. The server refuses to start on an unknown kind, an empty clause, a range that ends before it starts or beyond the model's layers, a clause that selects none of the artifact's NVFP4 decoder linears (`gdn_ab` is never one), a device without the native NVFP4 route, or a Flash-Next artifact. The prefix cache lives in one process, so the choice holds for every prompt row and for every restored prefix of that process. |
| `kernels.gdn-prompt-recurrence` | `auto` | The kernel of a prompt's Gated DeltaNet recurrence: `auto`, `rows` or `chunked`. `auto` is `chunked`, except for a Flash-Next artifact, where it is `rows`. `chunked` takes one serial step per 16 rows instead of one per row, and its results differ from `rows` in the prompt's numerics, so in the tokens it generates (the drift against `rows` is in `docs/evaluation/QUALITY.md`); the route holds for every prompt of the process. A prompt launch starts on a 16-row grid counted from the prompt's first row, so a prompt's results do not depend on how it is cut, and the server refuses to start with a stated `batching.prefill-chunk-tokens` that is not a multiple of 16 under `chunked`, including `auto` (set a multiple of 16, or `rows`). Decode, verification and the drafters keep the row kernels. `rows` is the row kernel. The server refuses a stated `chunked` for a Flash-Next artifact, which runs only the row recurrence. |
| `kernels.gdn-chunked-warps` | 4 | Warps per block of the chunked recurrence: 1, 2, 4 or 8. It changes where the work runs, never a result, so try other values on another card. Used only when the prompt recurrence is `chunked`. |
| `kernels.trellis.*` | 512, auto, 64, 128 | Trellis kernel thresholds ([TRELLIS.md](quantization/TRELLIS.md#speed)): `tensor-core-max-tokens`, `target-blocks` (auto = 8 per streaming multiprocessor), `whole-k-min-tokens`, `wide-block-min-tokens`. |
| `server.host` | `"::"` | The IP address to listen on, only that address; `::` is every interface (both families where the host has IPv6, else IPv4), `127.0.0.1` accepts local connections only. Quote `::` in YAML (`host: "::"`): unquoted it is a parse error. An IPv4-mapped address (`::ffff:127.0.0.1`) is read as the IPv4 address. The container health check connects to the host (127.0.0.1 for `::` and `0.0.0.0`). A value that is not an IP address stops the server at start. |
| `server.shutdown-timeout` | 10s | How long a stop lets the requests in flight finish and the engine close, counted from the stop request. After it the remaining connections are killed and the engine closes by force. |
| `server.requests.default-max-tokens` | 4096 | Completion length when a request sets none. |
| `server.requests.max-queued` | 16 | Requests waiting while every generation slot is busy; more are refused with 503. |
| `server.requests.max-body-size` | 1MiB | Request body limit (413 beyond). |
| `server.requests.timeout` | 30m | Per-request limit. |
| `server.requests.max-stream-buffer` | auto | Most bytes of a streamed reply the server holds unsent for one client. A client whose stream fills it is dropped: its generation is cancelled and its stream reset. `auto` is no cap (the client's own flow control limits the stream). The server refuses to start with a value below 16KiB, and a single event larger than the value drops its stream. |

For calibrated Qwen4 NVFP4, Flash-Next resolves `batching.prefill-chunk-tokens: auto` at startup. When the full expert
bank fits and both indexed prefill kernels are available, it uses spare device memory for a chunk up to 7,936 rows.
Candidates advance by one 256-token KV page and are bounded by the configured context. The budget accounts for both
GPU reserves, any device expert routing metadata, and the wider chunk’s host staging before increasing the chunk.

Flash-Next uses a numeric `batching.prefill-chunk-tokens` value as the maximum prompt chunk and sizes the workspace
before placing the expert cache. Widths above 4,096 must be multiples of 256 through 7,936 and fit the same wide-prefill
requirements as automatic growth. Startup refuses an unsupported explicit width and names the value.

The machine needs only the NVIDIA driver: each platform's server bundle (`euhedral-server-linux-x64`,
`euhedral-server-windows-x64`) carries the CUDA runtime, NVRTC and the CUDA headers the kernels compile against.

### Artifacts and their tokenizer

An artifact carries the tokenizer of the checkpoint it was made from: `tokenizer.json`, `tokenizer_config.json`, the
chat template, and the `bos_token_id`, `eos_token_id` and `pad_token_id` of `generation_config.json`, in a section after
its weights ([FLASH_NEXT_ARTIFACT.md](flash-next/FLASH_NEXT_ARTIFACT.md#tokenizer-section)). The converters and `quantization
assemble` / `export-drafter` write it. An artifact without one stops the server with the command that adds it, which
writes only that section and leaves every other byte of the artifact as it is:

From the repository root:

```bash
cargo run --release --manifest-path rust/Cargo.toml -p euhedral-inference-quantize -- package-tokenizer --artifact ARTIFACT.edrl --tokenizer CHECKPOINT_DIR
```

`--out COPY.edrl` writes a copy with the section and leaves the artifact alone. Running it again replaces the section.
An interrupted run can leave the artifact unreadable (a Flash-Next artifact reports that its header declares fewer bytes
than its content holds); running the command again repairs it.

### The artifact while the engine runs

The engine holds the artifact it serves (and the artifacts of a composite) from the start of its build until it stops,
and trusts its bytes: it checks no checksum. The server reads the artifact's tokenizer section and checks the file's
existence just before that build, so a change in that short interval is not caught. On Windows another program cannot
write, rename or delete the file while the engine runs. On Linux the engine holds a shared file lock and Euhedral's own
tools (`quantization assemble`, `export-drafter`, `package-tokenizer`) take the exclusive lock on their output and
refuse, naming the path, when an engine holds it. A program that does not use Euhedral's tools is not stopped on Linux
(there is no unprivileged mandatory lock): do not edit a served artifact in place. A delete or rename on Linux only moves
the name, and the engine keeps the file it holds, but a later open by the old name would find nothing or another file.
So the engine checks every open of the artifact it makes while starting (the index reads and the disk tier's handles)
against the file it holds, and refuses a start in which the name has come to name another file, naming the path; it
also refuses at the hold when the name changed between its open and its lock. The Flash-Next start does the same for its index open and its expert reads. A file system that takes no locks stops the engine at start, naming the path and the error. On NFS
the tools open their output for writing to take the lock, as byte-range locks need.

## Starting

On Linux x86-64, the Rust Flash engine reuses compiled CUDA modules across starts of a manifested installation.
It writes under `$XDG_CACHE_HOME/euhedral/flash-kernels/v1`, or `$HOME/.cache/euhedral/flash-kernels/v1`
when `XDG_CACHE_HOME` is unset. Use an absolute, user-owned cache directory without symlinks or group or other write
access. The `euhedral` directory and its cache subdirectories must be private (mode `0700`).
If storage is unavailable or an entry is damaged, startup compiles from the installed sources.
Changes to the sources, headers, compiler, options or GPU target select fresh entries.
You can delete `flash-kernels` while the engine is stopped to reclaim space. A Flash start with the compact expert
companion uses the cache for both ordinary and compact modules.

Before anything loads, the server reads and validates the settings file and unpacks its native files into the native cache, then checks the files
the settings name (the artifact, and the tokenizer it carries), the NVIDIA driver and a GPU it drives. It reports every
problem at once, each with the setting to change, and exits within about a second:

```text
***************************
APPLICATION FAILED TO START
***************************

Description:

The server cannot start:

    model.artifact (EUHEDRAL_MODEL_ARTIFACT): no file at /models/nope.edrl
    the NVIDIA driver is required, with an NVIDIA Blackwell GPU: libcuda.so.1 cannot be loaded; install the driver (nvidia-smi lists the GPU when it works)

Action:

Correct what the messages above name. The settings and their environment variables are listed in docs/OPERATIONS.md.
```

What fails later, while the engine loads, is reported the same way, with the messages of its causes instead of the
chain of wrappers around them: worker CPUs this process may not run on, a context longer than the model's positions
or than the GPU can hold with every weight in host memory, a GPU that is missing or not a Blackwell, a CUDA runtime
the native library cannot load. A port in use is reported after the weights have loaded.

A successful start logs the context and how it fits, the prefix cache, and the time from the process's start to the open
port (the Rust server, RTX 5070 Ti, `qwen3_8_27b_nvfp4_trellis_rco`, the default context; the first start also compiles
the kernels, which is most of the time):

```text
Context 32768 tokens x 1 sequence: 13465 MiB of the 15083 MiB available on the GPU, 0 MiB of weights in host memory
Prefix cache: 4095 MiB pinned, a checkpoint every 2048 tokens
Listening on [::]:1738, serving model qwen3_8_27b_nvfp4_trellis_rco
Started in 128.440 seconds
```

"Available" is the device's free memory, at most `memory.gpu-limit`. A cache that is off logs `Prefix cache: off`.

The port opens only after the engine has loaded, so a server that answers is ready.

## Health

`GET /health` answers `200 {"status":"up","engine":"ready","model":"..."}`, and `503` with `"engine":"closed"` once the
engine has closed. The image's Docker health check calls it.

## Container images

`rust/Dockerfile` builds the server's image in a distroless `cc` base with the default settings file (`/etc/euhedral/config.yaml`, also `EUHEDRAL_CONFIG`), the NVIDIA
environment, the `nonroot` user and a health check. Build it from the repository root; the build compiles
the native library with the pinned toolchains, so it needs network access and takes a while:

```bash
docker build -f rust/Dockerfile -t euhedral-rust .
docker run --rm --gpus all --security-opt seccomp=unconfined -p 1738:1738 \
    -v /path/to/qwen4-35b-a3b-nvfp4.edrl:/models/model.edrl:ro --stop-timeout 45 euhedral-rust
```

The engine reads model files through io_uring, and Docker's default seccomp profile blocks the io_uring system
calls. Without `seccomp=unconfined`, the server stops at startup with `Loading the inference engine failed: the
asynchronous file I/O would not open: Operation not permitted (os error 1)`. A custom profile that is Docker's
default plus `io_uring_setup`, `io_uring_enter` and `io_uring_register` also works. The host's
`kernel.io_uring_disabled` must be 0. If it is 1 or 2, the same error appears, and a container cannot change it.

The image holds the linux-x64 server bundle (`cargo xtask bundle --product linux-x64`, see `rust/README.md`) under
`/opt/euhedral`: `bin/euhedral-server` is the entry point and finds `lib/` beside it. Settings are given as `--config <mounted file>`, or variables (`docker run -e`, `--env-file`). The distroless base has no shell
or curl, so the health check is `bin/euhedral-health-probe`, which asks `GET /health` of the server's `server.host` (127.0.0.1 for `::` and `0.0.0.0`) on `server.port`, read as the server reads them: from the file named by `--config` (an argument of the probe) or `EUHEDRAL_CONFIG`, then `EUHEDRAL_SERVER_HOST`, `EUHEDRAL_SERVER_PORT` and `PORT`, else 1738. It allows two seconds each to connect, to send the request and to read the answer, and exits 1 unless the answer is `200`. A
server started with `--config <file>` on the container's command line needs the same file named in `EUHEDRAL_CONFIG` for the check to follow it.

## Shutting down

On `SIGTERM` or `SIGINT` the server stops accepting connections and waits up to
the shutdown window (30 s, fixed) for the requests in flight, queued ones included, to
finish. What is left after that is answered before the server stops: a request still queued gets 503 (`The server is shutting down.`),
the running generation is stopped at its next quantum and gets an error (in a stream, an `error` event), and the engine
then closes its sessions, its workers and the GPU. A second signal exits at once.

Give the process longer than the window to exit: Docker's default is 10 s, so run the container with
`--stop-timeout 45` (Kubernetes: `terminationGracePeriodSeconds: 45`).

## Metrics

`GET /metrics` serves Prometheus text format. Point a Prometheus scrape job at `http://host:1738/metrics`; no other
management endpoint is exposed. Every series carries `application="euhedral-inference"`.

Nothing is recorded per token: request metrics are recorded once when a request is refused or ends, speculative
counts once per verification step (from the session's timing callbacks), and the engine and prefix-cache values are
read from the engine when the endpoint is scraped.

### Requests

`api` is `chat_completions`, `messages` or `responses`.

| Metric | Type | Meaning |
|---|---|---|
| `euhedral_requests_total{api,outcome}` | counter | `success`; `invalid` (refused while planning: bad or unsupported fields, over the context); `rejected` (capacity or shutdown); `cancelled` (the client left or the request timed out); `failed` (server error or an output that failed its final check) |
| `euhedral_finishes_total{api,reason}` | counter | Answered generations by `end`, `stop_sequence`, `length`, `tool_calls` |
| `euhedral_generations_active` | gauge | 1 while a generation runs |
| `euhedral_generations_queued` | gauge | Requests waiting for the generation slot |
| `euhedral_request_duration_seconds{api}` | histogram | Arrival to the last token |
| `euhedral_queue_wait_seconds{api}` | histogram | Arrival to the start of generation |
| `euhedral_time_to_first_token_seconds{api}` | histogram | Start of generation (prefix restore, prefill) to the first token |
| `euhedral_prefill_tokens_per_second` | histogram | Prefilled prompt tokens over the time to the first token |
| `euhedral_decode_tokens_per_second` | histogram | Tokens after the first over the time after it |
| `euhedral_prompt_tokens_total` | counter | Prompt tokens |
| `euhedral_prompt_cached_tokens_total` | counter | Prompt tokens restored from the prefix cache |
| `euhedral_prompt_prefilled_tokens_total` | counter | Prompt tokens prefilled |
| `euhedral_completion_tokens_total` | counter | Generated tokens, reasoning and terminator included |
| `euhedral_reasoning_tokens_total` | counter | Generated reasoning tokens |
| `euhedral_tool_calls_total{api}` | counter | Tool calls returned |
| `euhedral_schema_rejections_total{api}` | counter | Requests refused because a JSON Schema or grammar cannot be enforced |
| `euhedral_constrained_failures_total{reason}` | counter | Finished outputs that failed their final check (`invalid_tool_call`, `invalid_structured_output`) |

### Speculative decoding

| Metric | Type | Meaning |
|---|---|---|
| `euhedral_speculative_verifications_total` | counter | Verification steps |
| `euhedral_speculative_accepted_total{drafts}` | counter | Steps by the number of drafted tokens accepted (`0` to the artifact's depth): the acceptance histogram |
| `euhedral_speculative_accepted_tokens_total` | counter | Drafted tokens accepted; divided by the verifications, the mean accepted per step |

Only greedy, unconstrained requests speculate ([MTP_SPECULATIVE.md](speculation/MTP_SPECULATIVE.md)).

### Prefix cache

| Metric | Type | Meaning |
|---|---|---|
| `euhedral_prefix_lookups_total`, `euhedral_prefix_hits_total` | counter | Lookups, and those that restored a prefix |
| `euhedral_prefix_restored_tokens_total` | counter | Prompt tokens restored instead of prefilled |
| `euhedral_prefix_restores_total`, `euhedral_prefix_restore_seconds_total` | counter | Restores and the time they took |
| `euhedral_prefix_captures_total`, `euhedral_prefix_capture_seconds_total` | counter | Checkpoints stored and the time they took |
| `euhedral_prefix_skipped_total`, `euhedral_prefix_failed_total` | counter | Skipped checkpoint opportunities and failed copies |
| `euhedral_prefix_evictions_total` | counter | Checkpoints evicted |
| `euhedral_prefix_nodes` | gauge | Checkpoints held |
| `euhedral_prefix_used_bytes`, `euhedral_prefix_capacity_bytes` | gauge | Checkpoint storage in use and its capacity |

Absent when the cache is off ([PREFIX_CACHE.md](PREFIX_CACHE.md)).

### Engine

| Metric | Type | Meaning |
|---|---|---|
| `euhedral_engine_info{artifact,family,model,speculation,speculative_depth}` | gauge | 1. `artifact` is the artifact file name or `unknown`, and `model` is the served model ID. `family` is `dense`, `flash-next`, `qwen4-moe`, or `unknown`. `speculation` is `none`, `mtp`, or `dflash2`. `speculative_depth` is the number of drafted tokens per verification, or `0` when drafting is disabled. |
| `euhedral_engine_context_tokens` | gauge | Longest prompt plus completion |
| `euhedral_engine_workers` | gauge | Worker CPUs |
| `euhedral_engine_device_allocated_bytes` | gauge | Device memory the engine allocated: weights, KV cache, sequence state, workspaces |
| `euhedral_engine_device_free_bytes` | gauge | Free device memory the driver reports |
| `euhedral_engine_host_backed_weight_bytes` | gauge | Weights held in pinned host memory and streamed in |

The process's metrics (`process_uptime_seconds`, `process_start_time_seconds`, `process_cpu_time_ns_total`,
`process_cpu_usage`, `process_files_open_files`, `process_files_max_files`) come from the operating system; a value the
platform cannot report is left out rather than written as zero. On Windows the file limit has no series. The time of
every request (`http_server_requests_seconds`, with `_count`, `_sum` and `_max`) is labelled by route template (`uri`,
for example `/v1/models/{model}`), method, status and outcome; every path that is no route is `uri="/**"`. A request is
timed from the moment the router has it (its head and body already read) to the last byte handed to the connection; a
stream cut after its head is timed to the moment it was cut, as a `200`.

### Examples

```promql
# Prefix-cache hit rate and the share of prompt tokens it saved
rate(euhedral_prefix_hits_total[5m]) / rate(euhedral_prefix_lookups_total[5m])
rate(euhedral_prompt_cached_tokens_total[5m]) / rate(euhedral_prompt_tokens_total[5m])

# Median time to first token
histogram_quantile(0.5, sum by (le) (rate(euhedral_time_to_first_token_seconds_bucket[5m])))

# Mean drafted tokens accepted per verification
rate(euhedral_speculative_accepted_tokens_total[5m]) / rate(euhedral_speculative_verifications_total[5m])
```
