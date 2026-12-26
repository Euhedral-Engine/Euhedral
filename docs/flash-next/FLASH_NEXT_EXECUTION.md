# Flash-Next execution

Qwen3.8-Flash-Next (`qwen4_exp`) runs as a text model on the storage described in [FLASH_NEXT_RESIDENCY.md](FLASH_NEXT_RESIDENCY.md):
the planner decides where every object lives, the expert cache decides which routed experts are on the device, and the
operators below read whatever placement they are given. The behavioral oracle is the upstream `transformers` implementation
([FLASH_NEXT_REFERENCE.md](FLASH_NEXT_REFERENCE.md)); every operator is validated against fixtures captured from it.

```
token -> embedding row -> repeated over 4 residual streams
  -> 48 layers:  [PLE]  hyper-connection mix -> GDN | QSA -> inject -> hyper-connection mix -> MoE -> inject
  -> final hyper-connection mix -> output head -> logits
```

## Kernels and the launcher

Flash-Next's operators are many small kernels that differ in their arguments. They live in one NVRTC module
(`native/src/qwen4/kernels.cu`), launched by the Rust engine through its launch catalog. The native library lists the kernel
names (`euhedral_cuda_qwen4_kernel_name`, from `native/src/host/qwen4_ops.c`) in the same order as the enum `Kernel`. Adding a
kernel is a `.cuh`, an entry in the name table and the enum, and a typed wrapper in `Ops`.

## Numerics contract

Upstream runs BF16 tensors in PyTorch: every elementwise operation computes in FP32 and rounds its result to BF16, matmuls
accumulate in FP32 and round once. The Flash-Next kernels reproduce those roundings step by step (a gate is
`bf16(bf16(sigmoid(x)) * v)`, not `sigmoid(x) * v` rounded once), which is why most elementwise operators agree with the reference
bit for bit. Reductions (norms, dot products) accumulate in FP32 in a fixed tree, so they differ from PyTorch's order by a few
FP32 ulps, which is visible only where a result sits on a BF16 rounding boundary.

NVFP4 linears are the engine's: from nine rows the activations are quantized to two FP4 terms for the block-scaled tensor
cores, which makes prefill linears approximate; one to eight rows run BF16-activation kernels. The reference therefore has
two comparison modes. In *exact numerics* (`ExecutionGpu.selectExactNumerics`, the scalar references) the engine computes what
the reference computes, BF16 activations times exactly expanded weights, and agrees to a few BF16 roundings. In *production*
numerics the prefill linears add the activation quantization error. Tests run both and bound each separately.

| tensor family | exact numerics (relative RMS) | production numerics |
|---|---|---|
| hyper-connection norm, mix, injection | 0 to 2e-3 | same (BF16 kernels) |
| PLE rows and embedding | 0 (bit exact) | 0 |
| PLE projections, gate, convolution, output | 2e-5 to 7e-5 | 1e-3 to 3e-3 |

Relative RMS is `sqrt(mean((engine - reference)^2) / mean(reference^2))`; one BF16 rounding of a tensor is about 1.1e-3.

## Four-stream gated residual

The residual state of a token is four rows of 2560 values, `[stream][2560]`, started as the embedding repeated four times and
never collapsed into one. Before the attention block and before the MoE block `HyperConnection.mix` normalizes each
stream (grouped RMSNorm with `1 + weight`), projects the 10,240 values to a rank-320 vector, applies `silu(x / 4)`, projects
back and gates the normalized streams with `sigmoid`; the block's input is the mean over streams. A third projection yields four
injection weights, `2 * sigmoid(x / 4)`; after the block, `inject` adds the block's result to every stream scaled by its weight.
The final mixer after layer 47 has no injection projection: it only mixes. A mix leaves the normalized streams and the raw
injection weights in its scratch for the injection that follows.

## Per-layer embedding and n-gram state

Layer 1 adds per-layer embeddings before its hyper-connection. The ids come from `NgramIds`: for each token the 2-gram and
3-gram heads hash the token with its one or two predecessors (64-bit multiplies by the artifact's multipliers, XOR, modulus of
the head's prime vocabulary, plus the head's offset), a predecessor beyond an end-of-sequence token or the start of the
sequence reads as end-of-sequence. The two tokens before the next position are the state a sequence carries between prefill
chunks and decode steps. `NgramStore` gathers only the rows those ids name, as 96-byte records (the 90-byte row, padding, the
shard's global scale), through a pinned staging buffer; `euhedral_q4_ngram_expand_bf16` expands 16 records per token into the
2560-wide embedding. The table never reaches the device whole. The key and value projections are NVFP4; the gate is
`sigmoid(signed sqrt(key . query / sqrt(2560)))` per stream; the dilated depthwise convolution (4 taps, dilation 3) runs over
the normalized gated values with nine rows of history, which a sequence carries as `[9][10240]` BF16.

## Gated DeltaNet

A GDN layer (36 of the 48) projects the mixed input to `qkv` (NVFP4, 10,240), `z` (6,144), and the BF16 `a` and `b` (48 each); a
causal depthwise convolution (4 taps) with SiLU runs over `qkv` and keeps three rows of history; the decay `exp(-exp(A_log) *
softplus(a + dt_bias))` and `beta = sigmoid(b)` feed the dense engine's delta-rule recurrence (FP32 state `[48][128][128]`, key
heads shared by three value heads); the output is RMS-normalized per head, gated by `sigmoid(z)` (the dense engine gates by SiLU)
and projected back. The convolution, control and gated norm are Flash-Next kernels because upstream rounds to BF16 at different
places and fuses the QKV projection. Rows run in order with the state carried, so any chunking gives one result.

## Sparse attention (QSA)

Every fourth layer (12 in all) is a sparse-attention layer: grouped-query attention (24 query heads, 2 KV heads of 256, partial
RoPE of 64 values, per-head Q/K RMSNorm, a sigmoid output gate) over a *selected* part of the history. An indexer chooses the
part: a BF16 projection gives four indexer queries and one raw key of 128 values per token; keys are pooled in blocks of four
tokens (mean of the raw keys, `k_layernorm`, RoPE at the block's first position), a query scores every complete block it sees
with `sum over heads of relu(q . key) / sqrt(128)`, and the top 512 blocks (2,048 tokens) plus the incomplete trailing block
are attended. While the history holds at most 512 blocks every block is selected and attention is dense over the visible
tokens; beyond that the selection is purely score-ranked, so a query whose own block is not among the best 512 does not attend
to itself (upstream's behavior, reproduced).

The sequence keeps the NVFP4 key/value pages (576 bytes per token) and one pooled BF16 key per block (64 bytes per token); the up
to three raw keys of an incomplete block are carried between chunks, so a block key is computed once, when it completes, and any
chunking of a sequence gives the same result. Selection scores a tile of rows at a time (at most 16 MiB of FP32 scores) and
selects with a digit search over the scores; ties go to the lower block. The attention kernel reads the selected blocks and the
tail directly from the pages: no dense matrix and no expanded token list. Arithmetic, tolerances and timings:
[FLASH_NEXT_QSA.md](FLASH_NEXT_QSA.md).

## Mixture of experts

```
router logits (BF16 [512]) -> softmax(FP32) -> top 10 (ties: lower expert) -> renormalize -> BF16 weights
shared expert (NVFP4 MLP, 640) * sigmoid(gate)                                          every token
routed experts (NVFP4 records in the expert cache), BF16 products, summed in ascending expert order
out = routed + gated shared
```

The router and the shared expert branch from the layer block. The router copies its selection to the host. After
that copy completes, the plan groups the token-expert pairs by expert and uploads their work description. Each
active expert has its own fetch and compute stages. Experts submit independently as their leases become available.
The combine stage follows the shared expert and all routed branches. It accumulates each row's routed contributions
in ascending expert order.

A fetch receives a lease when the expert is resident or when its copy has been submitted with a marker. The compute
stream waits for that marker when present. After successful submission, the expert stage releases the lease with its last-use marker so a refill on the
copy stream follows those reads on the device. See [Flash-Next on the lattice](FLASH_NEXT_LATTICE.md).

**Exactness.** The expert kernels read NVFP4 weights in place and take BF16 activations at every row count (no FP4 activation
quantization): the bits of a (token, expert) pair depend only on the token's own activations, never on how many other tokens
the expert saw, when the expert was scheduled or what was in the cache. Layer 0 was run with the
20-slot minimum cache (every chunk evicts) and with 520 slots, with identical bits; no automated check repeats that. The expert
launches are checked against a host reference in `rust/crates/engine/tests/device/flash/moe.rs`.

Kernel contract and measurements of the expert kernels: [FLASH_NEXT_EXPERTS.md](FLASH_NEXT_EXPERTS.md).

## Execution plan, sequence state, prefill and decode

A Flash-Next step is a quantum on the stage graph for its row bucket. Prefill chunks and one-row decode use
the same topology at different capacities. The loaded model owns the shared workspace for the embedding, streams,
layer blocks, and MoE scratch. The output head supplies the last row when selection is needed. The device can select
an unconstrained greedy token, or the engine can copy the logits to the host for sampling or constraints.

**Sequence state** holds the GDN recurrent and convolution history, attention KV and indexer pages, layer embedding
history, n-gram context, and position. The expert cache belongs to the model. A successful quantum publishes its
rows at retirement. The sequence owner discards the pending rows of a canceled or failed quantum.

**Prefill** divides the prompt into chunks sized by the residency plan. GDN consumes the chunk's rows in order,
attention selects keys for each row, and the MoE plan groups routed pairs across the chunk. **Decode** advances the
same sequence one token at a time.

**Dynamic boundaries.** The step runs uncaptured. For the performance work that follows, the parts that change from step to step
are: the experts each layer needs (a host decision after the routing readback, and the slot addresses of the leases it obtains),
the position (kernel arguments of the attention and RoPE kernels, and the block counts that size the selection), and the KV
pages the position reaches. The stable parts are the layer kernels' shapes and the addresses of every workspace buffer. A captured
decode step would therefore split at each MoE block into a graph of the layer's attention part and a graph of its expert part
whose slot addresses come from a device-side table the host fills; the cache's slot addresses are stable, so the table can be
written per layer without changing the graph, and fences stay device-ordered either way.

## Engine and API

The artifact family selects Flash-Next during backend startup. It shares the server's planning, admission, and
answer lifecycle with the dense engine. The Flash-Next sequence owner starts one quantum, receives its retirement
through the mailbox, and uses its result to produce output or advance to the next quantum. It reports the terminal
outcome after releasing the claim. Cancellation stops new stage work and submitted CUDA work still follows its
retirement and storage ownership rules. See [request lifecycle](../architecture/02-request-lifecycle.md) and
[Flash generation](../../rust/crates/engine/src/flash/generate.rs).

## End-to-end agreement

The engine's greedy continuation was compared with the reference's, both reading the KV
cache through the NVFP4 codec (`tools/flash_next_reference/cli.py greedy`, fixture `rust/resources/fixtures/qwen4/greedy-reference.json`).
Teacher-forced (the engine fed the reference's tokens) and free-running (the engine fed its own), 72 of 72 positions agree, and the
engine's tokenisation of every prompt matches the reference tokenizer's. A position where the reference's top two logits are within
the BF16 noise of the comparison (1.0 logit) is not counted as a disagreement; none of the 72 needed it. No automated check repeats this comparison: the fixture file is not read by a test, and
`rust/crates/engine/src/flash/engine/tests.rs` checks only that a short prompt generates the same tokens twice.

## Measured performance

Measured (`euhedral-bench run` reports the same figures) on a
16 GB GPU with the artifact on a file-backed expert store (52 MiB pinned host memory), a 5120-token context plan, 3547 of 24576
expert slots resident (9366 MiB), 4190 MiB of fixed weights, and the step uncaptured. The decode figures are at 64 and at 4096
tokens of context; 16K and 32K were not measured.

| Phase | Result |
| --- | --- |
| Prefill, 512 tokens (one chunk) | 5.3 s, 97 tokens/s |
| Prefill, 4096 tokens (8 chunks of 512) | 42.8 s, 96 tokens/s |
| Decode at 64 tokens of context | 99.8 ms/token, 10.0 tokens/s |
| Decode at 4096 tokens of context | 99.9 ms/token, 10.0 tokens/s |
| Device memory, allocated / peak | 13,704 MiB / 13,849 MiB |

Expert traffic. Prefill: every chunk of 512 rows touches 314 of 512 experts per layer on average (211 to 429 depending on the
layer), so the cache never hits (0.0%) and each token moves 29.4 expert misses, 81.5 MB host to device. Decode: 10 experts per layer per
token, 72.9% hit rate at 4096 tokens of context, 129.8 misses and 359.5 MB per token (75.6% and 324.9 MB at 64 tokens). The
hit rate rises with depth (33% in layer 0, 93% in layer 47). After the 4096-token prefill and both decodes the cache had served
29,206 hits, 533,081 misses and 529,534 evictions.

Component time, 1-row step at 4096 tokens of context (ms per step): embedding 0.07, per-layer embedding 0.35, gated residual
10.62, GDN 4.14, QSA 1.84, MoE 104.50 (of which routing readback 13.7 and expert acquisition 77.8), output head 1.63. A
512-row step: embedding 0.35, per-layer embedding 719.68, gated residual 115.74, GDN 25.51, QSA 20.07, MoE 4298.18, output head 1.62.
The per-layer embedding figure of a 512-row step is the n-gram record gather from the mapped file.

The chunking experiment measured 7% to 10% relative RMS difference in logits between chunk sizes, with the same
greedy token. The reference's chunk-to-chunk difference was 9%. The measured implementation switched its NVFP4 linear
route at nine rows.

## Bottlenecks in the measured implementation

- **Expert transfers.** Every number above is bound by the PCIe copy of experts the cache does not hold: decode moves
  about 3.6 GB/s into 2.64 MiB slots (360 MB per 100 ms step) and prefill about 7.8 GB/s, with the lease wait serial per layer.
- **Serial routing.** Each layer reads its routing back, then acquires its experts; the next layer's attention does not start before
  that. About 91 ms of the 100 ms decode step is routing wait plus acquisition.
- **Prefill shape.** A 512-row chunk uses most experts of every layer, so the cache is a stream, not a cache; the cost per token is
  the transfer of the layer's experts divided by the chunk size.
- **Small launches.** The gated residual (four-stream mix and its low-rank gates) takes 10.6 ms of a decode step as many small
  launches; the step is uncaptured.
- **Per-layer embedding.** 720 ms of a 512-row prefill step is the host gather of n-gram records.
- **Planner workspace.** The planner reserves 130 MiB for the plan's workspace; the plan measures about 260 MiB at 512
  rows, so the plan's bound is too small by that much (the runtime reserve absorbs it).

## Optimization directions from the measurements

1. Pipelined expert acquisition: start the next wave's leases while the current wave computes, and prefetch a layer's likely
   experts from the previous layer's routing.
2. Larger prefill chunks, so the transfer of a layer's experts is shared by more tokens.
3. Capture a decode step as graphs split at the MoE blocks (see the dynamic boundaries above), with the slot table written per layer.
4. A replacement policy that uses the measured per-layer reuse (layer 47 reuses 93% of its experts, layer 0 33%).
5. Overlap the n-gram record gather with the previous chunk.
6. Fuse the gated residual's launches; tighten the planner's workspace bound with the measured figure.
7. Measure 16K and 32K contexts once 1 to 4 have landed.
