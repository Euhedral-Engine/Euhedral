# Measuring quality

> Commands in this document run from the repository root. The engine loads the CUDA library from `build/native/linux-x64/lib/libeuhedral_cuda.so` by default (build it with `(cd rust && cargo xtask native --product linux-x64)`); pass `--cuda-library FILE` to use another.

Four different quantities are measured, because they answer different questions and add up to no single score.

| Quantity | Question | Tool |
|---|---|---|
| Model/quantization error | How far is the artifact from the BF16 checkpoint? | teacher-forced NLL and KL against a BF16 reference |
| Compression-induced error | What does the compressed form cost over the uncompressed one? | teacher-forced reports of the two artifacts, compared |
| Route drift | How far does a candidate route (for example weights streamed from host memory) move a given artifact from the all-GPU route on the same weights? | `euhedral-bench drift` |
| Exact speculative verifier | Does MTP decoding produce exactly the tokens and state that ordinary greedy decoding produces? | the engine's speculative device tests |

All teacher-forced measurements use the same 2560 tokens: `rust/resources/bench/chat-corpus-v1-document.md`
tokenized with the Qwen tokenizer. A report is the model's BF16 logits at 1279 forced positions (a 1281-token prefill, then
one decode step per token).

## Model and quantization error

The reference is the BF16 checkpoint run in llama.cpp on the CPU (`llama-perplexity`, built without CUDA), which writes the
reference log-probabilities of the second half of a 2560-token chunk:

```bash
llama-perplexity -m Qwen3.8-27B-BF16.gguf -f chat-corpus-v1-document.md -c 2560 -b 512 --chunks 1 \
    --kl-divergence-base bf16.kld
```

An artifact converted from another checkpoint is measured against that checkpoint's BF16 reference: for Swift-1.5, convert it
with llama.cpp's `convert_hf_to_gguf.py --outtype bf16` and run the same command on the result.

Each artifact is teacher-forced over the same positions (prefix 1281, 1279 steps) by the `score`
command of the quantization tool (`rust/crates/quantize`):

```bash
cargo run --release --manifest-path rust/Cargo.toml -p euhedral-inference-quantize -- score --artifact /models/qwen3_8_27b_q3.edrl --results results.txt \
    --reference bf16.kld --name q3-t1
```

`score` prints the mean NLL of the forced tokens, the paired NLL difference to the reference with its standard
error, the mean KL(reference || artifact) and the top-1 agreement. The reference's log-probabilities are stored in 16 bits over
the 16 nats below each position's maximum, which bounds the KL resolution at about 1e-4. Entries further down are clamped to
one floor value, about 2% of the probability mass over a 248K vocabulary, so the KL sums only the entries above
log-probability -16, as llama.cpp's `--kl-divergence` does: a model's tail lies below that floor, and summing the clamped
entries adds about 0.13 nats to every artifact's KL. The engine's reports hold BF16 logits, whose rounding adds about 0.02.

## Holdout texts

One 1279-token document resolves about 0.02 nats on NVFP4 artifacts and 0.05 on Q3 ones, so changes of that size need the
holdout: four texts of 25 chunks of 2560 tokens each (the second half of every chunk scored, about 32K scored tokens per
text), every artifact scored against the BF16 checkpoint it was converted from.

| Text | Content | Built by |
|---|---|---|
| T1 | `chat-corpus-v1-document.md`, one chunk | (the repository) |
| T2 | wikitext-2 `wiki.test.raw`, the text public KL figures for this model use | `tools/holdout/texts.py` |
| T3 | source code from CPython, the Go standard library, serde_json and cJSON at pinned tags, about 16K tokens each | `tools/holdout/texts.py` |
| T4 | Swift-1.5's own answers, thinking and chat-template tokens included, to 150 public training-split prompts (GSM8K, MBPP, Hermes function calling) | `tools/holdout/t4_prompts.py`, `tools/holdout/t4_generate.py` |

T4 is generated greedily by Swift-1.5 at Q8_0 (54 GB of BF16 does not fit the desktop's memory), through `llama-server`
with `--jinja`; its documents are scored with `--parse-special`, so template tokens stay single tokens.

T1–T4 inform research decisions. A held-out [release test](RELEASE_TEST.md), kept outside the repository and scored
only at release checkpoints, confirms them.

**References** run in llama.cpp's CUDA build with the BF16 weights in host memory, streamed through the GPU (`-ngl 0`; a
2560-token chunk takes about 10 seconds, against 196 on the CPU). On T1 the GPU and CPU references differ by a mean KL of
3e-5 and agree on the top-1 token at 99.8% of positions.

```bash
llama-perplexity -m Swift-1.5-BF16.gguf -f t2.txt -c 2560 -b 2560 -ub 2560 --chunks 25 -ngl 0 --kl-divergence-base swift_t2.kld
cargo run --release --manifest-path rust/Cargo.toml -p euhedral-inference-quantize -- score --artifact qwen3_8_27b_nvfp4_compressed.edrl --results results.txt \
    --reference swift_t2.kld --name nvfp4c-t2
```

`score` forces every chunk of the reference on a fresh sequence, three chunks at a time, scores each logits row on the
GPU where the engine left it, and reports chunk-level standard errors (tokens within a document are correlated), KL
percentiles and delta-p. It forces 8 tokens per speculative verification (`--rows`, 1 for one-row decode):
verification is row-exact, so its rows are bit for bit those of one-row decode. A 25-chunk text takes about 200
seconds on the 16 GB card; T1 about 9.

The BF16 references stream the weights from the page cache, so they need the 54 GB GGUF to stay cached: with nothing else
holding memory a chunk takes about 10 seconds; beside a 29 GB process it took about 40.

Swift-1.5 artifacts, each scored against Swift-1.5 BF16 (`dNLL ± chunk-level SE / mean KL / top-1`):

| Artifact | T1 (1 chunk) | T2 wikitext (25) | T3 code (24) | T4 own generations (25) |
|---|---|---|---|---|
| nvfp4-compressed | +0.033 ± 0.007 / 0.028 / 90.3% | +0.002 ± 0.005 / 0.032 / 93.2% | +0.038 ± 0.005 / 0.059 / 96.8% | +0.093 ± 0.021 / 0.149 / 93.9% |
| nvfp4 | +0.024 ± 0.008 / 0.028 / 90.9% | +0.012 ± 0.005 / 0.032 / 93.1% | +0.035 ± 0.005 / 0.059 / 96.9% | +0.079 ± 0.027 / 0.148 / 93.4% |
| q3 | +0.088 ± 0.014 / 0.086 / 84.6% | +0.040 ± 0.005 / 0.080 / 89.2% | +0.130 ± 0.015 / 0.183 / 93.6% | +0.081 ± 0.035 / 0.263 / 90.6% |
| q3-compressed | +0.101 ± 0.017 / 0.106 / 84.0% | +0.022 ± 0.013 / 0.102 / 87.8% | +0.165 ± 0.021 / 0.225 / 92.7% | +0.070 ± 0.031 / 0.292 / 90.0% |

On T4 the chunk-level NLL errors are large (0.03 to 0.11 nats): its chunks mix near-deterministic answer text with
open-ended thinking, so mean KL and top-1 agreement resolve it better than dNLL.

**Large files on a shared exFAT drive are read, never memory-mapped.** Page faults on big mappings of such a drive hung the
kernel of the development machine (Linux 7.0) three times. The converter, `score` and
`dequantize_gguf.py` use positioned reads; llama.cpp, which maps its models, reads them from a local ext4 disk (the BF16
GGUFs and `weight_only.sh`'s work directory).

## GPTQ

Every artifact's decoder layers, LM head and draft head are rounded by GPTQ (the `quantization` module, Frantar et al., 2022):
each linear's columns are rounded in order, and each column's rounding error is carried into the columns not yet
rounded through the Cholesky factor of the inverse Hessian H = XᵀX of the linear's inputs, so the rounding minimizes
the output error on the calibration activations rather than the weight error. Scales are chosen as the converter
chooses them (group scales by weighted search within the codes the layout stores, -3..3 for `q3-compressed`'s
P2E2 tensors; block scales by weighted search; the SD4 table by its error DP), weighted by diag(H), on the
error-updated weights; the codes go into the converter with `--codes-from`, and the token embedding is rounded by the
converter (`--imatrix`). `q3` is rounded in act-order (columns by decreasing diag(H), each group's scale chosen when
its first column comes up) with its MTP layer rounded by GPTQ too, on the rows the engine feeds it; the other three
artifacts round their columns in order and leave the MTP layer to the converter. Act-order with the MTP layer was
measured on all four recipes (KL T1 / T2 / T3 / T4): `q3` 0.086 / 0.080 / 0.183 / 0.263, adopted; `q3-compressed`
0.105 / 0.096 / 0.220 / 0.307, `nvfp4-compressed` 0.028 / 0.029 / 0.058 / 0.151 and `nvfp4` 0.029 / 0.032 / 0.061 /
0.158, not adopted (no clear gain over the table above, T4 worse). A calibration set of 384 sequences (737 answers)
gave `nvfp4-compressed` KL 0.035 on T2 and was rejected. A wider NVFP4 block-scale search (`calibrate --nvfp4-above N --nvfp4-scale-max M`: up to N E4M3 codes above
the nearest scale, global scale `amax / (6 M)`) was measured with act-order and the MTP layer: `nvfp4-compressed` at
5 / 256 gave KL 0.028 / 0.030 / 0.058 / 0.156 and at 6 / 448 0.028 / 0.031 / 0.058 / 0.153 (the SD4 table already takes
the wider reach); `nvfp4` at 5 / 256 gave 0.026 / 0.031 / 0.057 / 0.157. Neither beats the shipped artifacts on T4, so
the search stays at 2 codes above the nearest scale with E4M3's 448. Block-wise training of `q3` (`quantization train-blocks`: every layer in turn trains
its group scales and norms, codes fixed, so that it maps the quantized model's hidden states onto the BF16 layer's
outputs; 200 calibration sequences, 2 epochs) cut each block's held-out output error by about 36% on its own (layers 10
and 11) and gave KL 0.088 / 0.080 / 0.202 / 0.225 on T1-T4: the model's own generations improve, code gets worse, so
`q3` keeps its GPTQ scales. End-to-end distillation from there (`quantization train-model`: the same scales and norms
trained through all 64 layers at once against the BF16 model's top-64 log-probabilities plus one bucket for the rest of
the vocabulary; 200 sequences, Adam over 8 sequences per update, 1 epoch) lowered the held-out calibration KL from 0.173
to 0.165 and gave KL 0.087 / 0.081 / 0.194 / 0.310 on T1-T4: the model's own generations get much worse, so it is not
adopted either. The LM head stays NVFP4: rounded by GPTQ in Q5G64 instead (`calibrate --output-head Q5G64_F16S`,
the converter's `--output-head`; 0.12 GiB more), it gave KL 0.084 / 0.079 / 0.183 / 0.264 for `q3` and 0.027 / 0.031 /
0.061 / 0.159 for `nvfp4` on T1-T4. The pre-calibration recipes, converted from Swift-1.5 with the converter of
October 10, give KL 0.193 / 0.199 / 0.254 / 0.466 (`q3`) and 0.037 / 0.047 / 0.073 / 0.228 (`nvfp4-compressed`). On
the 118 T4 prompts, Swift-1.5 thinks 248.6 tokens on average before answering; greedy, `q3` thinks 269.9 (the
pre-calibration `q3` 366.6) and `nvfp4-compressed` 261.5 (282.3). MTP tokens per verification at 4K / 32K: `q3` 2.431
/ 2.466 (2.454 / 2.454), `nvfp4-compressed` 2.936 / 3.006 (2.953 / 3.117). A residual-stream rotation (`quantization rotate`: Q = diag(s) (H_20 ⊗ H_256) /
sqrt(5120), norm weights folded into the linears they feed, the MTP layer left unrotated so the artifact does not
draft), then GPTQ in the rotated basis, gave KL 0.080 / 0.077 / 0.178 / 0.255 for `q3` (dNLL T2 +0.022) and 0.031 /
0.030 / 0.058 / 0.154 for `nvfp4` (dNLL T4 +0.180). Rotation makes every weight family's groups of 64 Gaussian (excess
kurtosis -0.09, the value for 64 Gaussian samples); before it, only the attention key/value and GDN a/b projections
had heavier tails (0.5 to 1.2).

**Calibration set**: 222 sequences of 2048 tokens. 158 are the first 2048 tokens of conversations generated the way
the held-out release test's are ([RELEASE_TEST.md](RELEASE_TEST.md)): BF16 Swift-1.5 served by the engine, multi-turn,
the checkpoint's native tool calls answered from fixtures, half of the conversation, coding and multilingual domains
sampled at the published settings (`tools/gptq/conversations.py`: UltraChat 200k, Magicoder-OSS-Instruct and
coding-agent sessions over pallets projects, Hermes function-calling conversations, Aya prompts in Spanish, Chinese,
Japanese, Arabic and Hindi, and code-switching prompts; no prompt shared with T4 or the release test by an n-gram
check). The other 64 are 32 windows of wikitext-2 train and 32 of CPython, Go, serde_json and cJSON source files other
than T3's (`tools/gptq/calibration.py tokens --conversations`). Every GPTQ and trellis artifact is calibrated on it.
The earlier set (90 single-turn greedy answers to GSM8K, MBPP and Hermes training prompts generated by the engine
serving `nvfp4-compressed`, 64 wikitext-2 and 64 source windows) is retired: on the release test it gave KL 0.051
(`nvfp4-compressed`), 0.053 (`nvfp4`), 0.124 (`q3`) and 0.152 (`q3-compressed`). T1-T4 were built the way it was and
score it lower: they do not choose between calibration sets.

**Calibration** (`rust/crates/quantize/README.md`) runs the sequences through the BF16 checkpoint on the engine's own kernels
one layer at a time: the Hessians accumulate on the GPU while the sequences pass through the layer, the layer's
objects are rounded (cuSOLVER for the Cholesky factor, the module's kernels for the column runs), and the sequences
pass through the rounded layer to give the next layer its inputs. The hidden states stay in pinned host memory. It
takes about 13 minutes per artifact on the 16 GB card, with damping 0.01.

**Engine checks** of the GPTQ artifacts, `nvfp4-compressed` (`nvfp4`): 2.94 (2.99) tokens per verification at 4K and
3.01 (3.17) at 32K over the benchmark's chat prompts, 118 (102) tok/s at 4K and 103 (105) at 32K. Acceptance varies by
up to 0.75 tokens per verification between the four prompts of each length. Rounding the draft head by the converter
instead gave 2.95 at 32K, so the draft head stays rounded by GPTQ. `q3` (`q3-compressed`): 2.43 (2.47) tokens per
verification at 4K and 2.47 (2.50) at 32K, 127 (107) tok/s at 4K and 112 (97) at 32K.

## Trellis (EXL3) quantization

`quantization calibrate --format trellis --bits B` writes Swift-1.5 (Qwen3.8) as an exllamav3 1.6.1 checkpoint: QTIP-style
trellis rounding of each linear (256-weight tiles, a 16-bit state, the mul1
codebook, signed 128-point Hadamard rotations of both sides, LDLQ error feedback through the Viterbi search, fp16
row and column scales refit in the Hessian metric), with rates from 2 to 6 bits and half-bit steps allocated per linear
to the average. The Hessians come from a calibration set (here the earlier 218-sequence set; the shipped artifacts use
the set above) run through the
BF16 layers one at a time; the LM head is stored as F16 (BF16 source), the MTP layer is rounded at 4 bits without a
Hessian, the vision tower is copied. The rows below were scored with exllamav3 against the same Swift-1.5 BF16
references as above (`dNLL ± chunk-level SE / mean KL / top-1`; exllamav3's scores carry no standard errors), and the
engine's trellis artifacts (docs/quantization/TRELLIS.md) with `score`.

| Quantizer | T1 | T2 wikitext | T3 code | T4 own generations |
|---|---|---|---|---|
| exllamav3 converter, default calibration, 3.0 bpw | +0.0372 ± — / 0.0447 / 89.2% | -0.0126 ± — / 0.0535 / 91.3% | +0.1035 ± — / 0.1531 / 94.3% | -0.1041 ± — / 0.2988 / 90.0% |
| exllamav3 converter, Swift trace, 3.0 bpw | +0.0466 ± — / 0.0444 / 88.6% | +0.0222 ± — / 0.0485 / 92.2% | +0.0691 ± — / 0.1140 / 95.3% | +0.1217 ± — / 0.1906 / 92.7% |
| exllamav3 converter, Swift trace, 2.5 bpw | +0.0779 ± — / 0.1009 / 84.4% | +0.0213 ± — / 0.0889 / 88.4% | +0.1398 ± — / 0.2041 / 93.2% | +0.1390 ± — / 0.2982 / 90.5% |
| `quantization calibrate --format trellis`, Swift trace, 3.5 bpw | +0.0290 ± 0.0070 / 0.0226 / 92.0% | -0.0017 ± 0.0047 / 0.0258 / 94.5% | +0.0392 ± 0.0056 / 0.0608 / 96.8% | +0.0821 ± 0.0241 / 0.1231 / 94.0% |
| Engine artifact `trellis` 3.0 bpw (Q3 embedding, NVFP4 heads, NVFP4 caches) | +0.0344 ± 0.0100 / 0.0500 / 88.7% | +0.0366 ± 0.0098 / 0.0559 / 91.0% | +0.0785 ± 0.0097 / 0.1190 / 95.2% | +0.1496 ± 0.0334 / 0.2206 / 92.2% |
| Engine artifact `trellis` 3.5 bpw (Q3 embedding, NVFP4 heads, NVFP4 caches) | +0.0360 ± 0.0085 / 0.0321 / 89.6% | -0.0014 ± 0.0054 / 0.0386 / 92.7% | +0.0507 ± 0.0070 / 0.0731 / 96.4% | +0.1084 ± 0.0318 / 0.1719 / 93.2% |

The module converted at 3.5 bits per weight in 3267 s on a 16 GB RTX 50-series card with 2 rounding lanes: per layer
about 6.5 s of Hessian capture, 39.6 s of rounding and 4.3 s of propagation. Over the 192 linears of that run, the
per-linear proxy error `tr(E H Eᵀ) / tr(W H Wᵀ)` matched exllamav3's converter on the same weights and Hessians
(median ratio 1.001).

## Weight-only error

`tools/holdout/weight_only.sh` writes an artifact's dequantized weights into a copy of the BF16 GGUF
(`tools/holdout/dequantize_gguf.py`; tensors matching `--keep` stay BF16) and scores it with
`llama-perplexity --kl-divergence` against the same reference. That isolates what the weights cost from what the engine's
execution adds, and keeping one tensor family at BF16 measures how much of the error that family carries. On T2 against
Swift-1.5 BF16 (25 chunks; token-level standard errors), measured on artifacts rounded by calibrated scale search
throughout (before GPTQ):

| Weights | dNLL | Mean KL | KL p99 | Top-1 |
|---|---|---|---|---|
| `nvfp4` | +0.010 ± 0.002 | 0.042 | 0.36 | 91.6% |
| `nvfp4-compressed` | +0.018 ± 0.002 | 0.043 | 0.36 | 91.6% |
| `q3` | +0.052 ± 0.003 | 0.116 | 1.12 | 86.3% |
| `q3-compressed` (MLP down row-split, docs/quantization/COMPRESSED_Q3.md) | +0.066 ± 0.004 | 0.142 | 1.46 | 84.9% |

llama.cpp's own types, quantized from the same BF16 GGUF with the same importance matrix (`llama-quantize --imatrix`;
IQ3_XXS needs an importance entry for every tensor, so its MTP layer is pruned) and requantized to BF16 for scoring:

| Weights | File | dNLL | Mean KL | KL p99 | Top-1 |
|---|---|---|---|---|---|
| IQ3_XXS (LM head Q5_K, embedding IQ3_S, attention Q and K IQ2_S, attention V and GDN QKV Q4_K) | 11.19 GB | +0.066 ± 0.003 | 0.109 | 1.11 | 86.6% |
| IQ3_S (LM head Q6_K, attention V and GDN QKV Q4_K) | 12.60 GB | +0.036 ± 0.003 | 0.072 | 0.72 | 90.0% |
| Q3_K_M (LM head Q6_K, MLP down Q4_K/Q5_K, attention output, attention V and GDN QKV Q4_K) | 13.50 GB | +0.033 ± 0.003 | 0.062 | 0.63 | 90.3% |

`q3` is 12.54 GB. IQ3_S, at about its size, stores the LM head in Q6_K and every other matrix but the Q4_K ones in a
lattice codebook of 3.44 bits per weight.

The LM head of the Q3 artifacts is NVFP4. Measured before the group scales were signed (tools/README.md), with every matrix in
Q3 as the rest of `q3` stores it, the LM head included, the weights' KL is 0.193; the head's format alone moves it:

| LM head | Head size | dNLL | Mean KL | KL p99 | Top-1 |
|---|---|---|---|---|---|
| Q3G64 | 0.50 GB | +0.112 ± 0.004 | 0.193 | 1.45 | 79.2% |
| Q4G64 (rejected: the engine runs it only through new head dispatch, for more KL than NVFP4) | 0.67 GB | +0.071 ± 0.004 | 0.144 | 1.36 | 83.5% |
| NVFP4 (shipped) | 0.71 GB | +0.066 ± 0.004 | 0.140 | 1.35 | 84.2% |
| Q5G64 (rejected: new head dispatch and 0.12 GB more for 0.004 KL) | 0.83 GB | +0.067 ± 0.004 | 0.135 | 1.35 | 84.7% |
| BF16 | 2.54 GB | +0.063 ± 0.004 | 0.132 | 1.34 | 85.0% |

With the head in Q3 and unsigned scales, one family kept at BF16 (in parentheses, the family's share of the main model's 26.9B matrix weights):

| Kept at BF16 | dNLL | Mean KL | KL p99 | Top-1 |
|---|---|---|---|---|
| LM head (`output`, 4.7%) | +0.063 ± 0.004 | 0.132 | 1.34 | 85.0% |
| MLP gate and up (42.5%) | +0.122 ± 0.004 | 0.151 | 1.09 | 81.6% |
| MLP down (21.2%) | +0.099 ± 0.004 | 0.157 | 1.18 | 81.1% |
| full-attention projections (6.2%) | +0.098 ± 0.004 | 0.184 | 1.35 | 79.5% |
| GDN output (`ssm_out`, 5.6%) | +0.082 ± 0.004 | 0.186 | 1.37 | 79.5% |
| GDN input projections (`attn_qkv`, `attn_gate`, 15.0%) | +0.114 ± 0.004 | 0.191 | 1.42 | 79.4% |
| token embedding (4.7%) | +0.115 ± 0.004 | 0.193 | 1.46 | 79.4% |
| full-attention Q, K and V only (Q4/Q5, 4.4%) | +0.105 ± 0.004 | 0.192 | 1.45 | 79.3% |

**Bits per family.** The Q3 artifacts store the GDN value_z projections in Q4 and the MLP down projections in Q4 in the
first and last six layers (Q3 elsewhere). Probes on `q3` with signed scales (weight-only KL 0.127 on T2), each changing
one family's format:

| Change | Mean KL | Bytes | |
|---|---|---|---|
| value_z Q5 to Q4 | 0.127 | -0.38 GB | kept |
| MLP down Q4 in layers 0-7 and 56-63 | 0.114 | +0.18 GB | kept, as layers 0-5 and 58-63 |
| MLP down Q4 in every layer | 0.102 | +0.71 GB | rejected: the bytes |
| GDN and attention outputs Q3 to Q4 | 0.118 | +0.25 GB | rejected: on T4 (the model's own generations) dNLL +0.18 in the engine |
| query_key Q4 to Q3 | 0.135 | -0.20 GB | rejected |

The engine adds little on top of its weights: with those scale-search weights its mean KL on T2 was 0.046 for `nvfp4`
and 0.119 for `q3`, against 0.042 and 0.116 for the weights alone in llama.cpp.

The LM head carries a third of the KL in 4.7% of the weights. The Q4 and Q5 families (GDN input projections and
full-attention Q, K and V) carry about 0.004 together, and the token embedding almost none. Per-token KL and top-1 order the families consistently; dNLL does not (quantization noise moves the forced token's
probability either way), so allocation decisions use KL.

## Compression-induced error

`compare_teacher_forced.py` compares reports with one another. P2E2 is lossless, so a `q3-compressed` report is byte for byte the
report of the row-split artifact with the same values (`q3_p2e2 expand`, docs/quantization/COMPRESSED_Q3.md); `nvfp4-compressed` (SD4) is
compared with `nvfp4`:

```bash
python3 tools/compare_teacher_forced.py q3_compressed_expanded.bin q3_compressed.bin
python3 tools/compare_teacher_forced.py nvfp4.bin nvfp4_compressed.bin
```

## Route drift

`euhedral-bench drift` decodes the same forced tokens of the corpus document twice, once on the engine's default settings
(every layer on the GPU) and once on the settings of `--config` (`--candidate host-tier`), on the same settings again
(`--candidate identical`, whose rows must agree bitwise), or on the same settings with the exact reference kernels for
the first run and the production kernels for the second (`--candidate exact-numerics`: the check that a relaxed
kernel's accumulation order stays within the model's sensitivity floor; it runs on the CUDA library only, loads the
engine twice, and is bounded, not bitwise, because the relaxed kernels differ by design). It reports per-step hidden-state error, KL and top-1 agreement
against the first run:

```bash
cargo run --release --manifest-path rust/Cargo.toml -p euhedral-inference-bench -- drift --artifact /models/qwen3_8_27b_q3.edrl \
    --prefix 512 --steps 512 --candidate host-tier --config host-tier.yaml
```

Each prefix line ends with the forced-token likelihood, read from the same rows as the KL (step 0, the prefill's row,
is left out): `NLL first` and `NLL second` are the mean negative log likelihood (nats per token, `log Z - logit` of the
forced token) under the first and the second run, and `dNLL +d +- e` is the mean of the per-step difference second
minus first with its standard error (the sample standard deviation of the differences over the square root of the
number of steps; not a number below two steps). A positive dNLL means the second run finds the forced text less likely.
The steps of one prefix are neighbours in one document, so the error is a guide to the size of a difference, not a
confidence interval. These columns are reported only: they take no part in the exit status.

It exits 1 when the mean KL reaches 1e-2, when more than 2% of the steps flip the top-1 token
where the first run's top-1 logit led the second run's choice by more than 0.25 (flips within that lead, two BF16
steps, are near-ties: 3 to 17 per 256 positions on the NVFP4 artifacts, depending on the weights), or when the median
of the peak 32-step hidden-state error reaches 12% or of its late/early ratio exceeds 1.5.

### Chunked GDN recurrence

The chunked recurrence of a prompt (`kernels.gdn-prompt-recurrence`, the default) takes one serial step per 16 rows and
differs from the row route in its numerics. Drift of `chunked` against `rows`, 27B NVFP4 DFlash2 artifact, FP8 KV cache,
`kernels.nvfp4-single-term: mlp@22-63`, chat corpus document, teacher-forced, 512 forced steps:

```bash
euhedral-bench drift --artifact /models/qwen3_8_27b_nvfp4_dflash2.edrl --prefix 4096 --steps 512 \
    --candidate host-tier --reference-config rows.yaml --config chunked.yaml
```

`rows.yaml` and `chunked.yaml` differ only in `kernels.gdn-prompt-recurrence`. The reference line is the exact-numerics
check at 4096 on the same settings (`--candidate exact-numerics`).

| Prefix | Run | Mean KL | Top-1 flips beyond 0.25 lead | Median peak hidden error | Late/early | NLL first / second | dNLL |
|---|---|---|---|---|---|---|---|
| 4096 | exact-numerics | 3.57e-3 | 1 | 0.1108 | 1.437 | 1.7037 / 1.7082 | +0.0045 +- 0.0045 |
| 4096 | chunked | 4.23e-3 | 2 | 0.1222 | 1.389 | 1.7082 / 1.7070 | -0.0012 +- 0.0050 |
| 32768 | chunked | 4.09e-3 | 1 | 0.1011 | 1.358 | 1.4583 / 1.4681 | +0.0098 +- 0.0049 |
| 59000 | chunked | 4.90e-3 | 1 | 0.3915 | 1.022 | 0.0225 / 0.0251 | +0.0027 +- 0.0043 |

## KV cache

The cache stores each key and value row after the H256 rotation as 4-bit codes with an E4M3 scale per 16 elements,
144 bytes per 256-element row (`native/src/attention/nvfp4_kv.cuh`). The codes are an INT4 midrise grid: magnitudes m + 0.5
for m below 8 (0.5 to 7.5, no zero), the nearest magnitude with integers going to the larger, and the scale chosen from the
group's largest value over 7.5. The other grids measured in the same rows are rejected: E2M1 codes (magnitudes 0, 0.5, 1,
1.5, 2, 3, 4, 6, the scale over 6) and the INT3 and INT2 midrise grids (m below 4 and 2), each scored with every kernel, the
exact twins included, decoding that grid. The Flash-Next module keeps E2M1.

NVFP4-Trellis-RCO on the held-out set (dNLL / KL / top-1, one scorer and reference): INT4 midrise +0.0497 / 0.0700 / 92.97%,
E2M1 +0.0509 / 0.0722 / 92.86%.

T2 is also scored at a 32K context: four 32768-token chunks of the wikitext test text, the second half of each scored
(65,532 positions 16K to 32K deep), against Swift-1.5 BF16 in llama.cpp with an F16 cache (`llama-perplexity -c 32768
-b 4096 -ub 4096 --chunks 4 -ngl 0`, 14 minutes; the logits file is 32.5 GB). Mean KL / top-1 agreement:

| Artifact, cache | T1 | T2 | T2 at 32K |
|---|---|---|---|
| `nvfp4-compressed`, E2M1 | 0.0279 / 90.3% | 0.0315 / 93.2% | 0.0288 / 93.4% |
| `nvfp4-compressed`, INT4 midrise | 0.0254 / 90.7% | 0.0300 / 93.3% | 0.0269 / 93.6% |
| `nvfp4-compressed`, INT3 midrise | 0.0369 / 89.7% | 0.0366 / 92.5% | 0.0357 / 92.6% |
| `nvfp4-compressed`, INT2 midrise | 0.1253 / 82.7% | 0.0839 / 88.3% | 0.0765 / 88.7% |
| `q3`, E2M1 | 0.0897 / 85.2% | 0.0798 / 89.2% | 0.0808 / 89.2% |
| `q3`, INT4 midrise | 0.0891 / 84.9% | 0.0793 / 89.3% | 0.0804 / 89.2% |
| `q3`, INT3 midrise | 0.1021 / 84.4% | 0.0845 / 88.9% | 0.0875 / 88.6% |
| `q3`, INT2 midrise | 0.1912 / 79.6% | 0.1284 / 88.6% | 0.1188 / 86.1% |

The `nvfp4-compressed` weights alone (dequantized into a BF16 GGUF, F16 cache in llama.cpp) score 0.0273 / 93.7% on T2
and 0.0240 / 94.0% on T2 at 32K, so the cache, the FP4 prefill and the relaxed kernels together add 0.004 to 0.005 KL at
both depths. KL at 32K is no higher than at 2,560 tokens with any grid: neither the cache nor the GDN state accumulates
error with depth on this text. INT2 is rejected (2.5 to 4.5 times the KL). INT3 stays within 0.01 KL and 1 top-1 point
of E2M1 at 32K on both artifacts; a 3-bit cache would still need long-context retrieval and a reasoning task.

### FP8 cache

`context.kv-cache-format: fp8` stores each row after the H256 rotation as 256 E4M3 codes with a power-of-two scale per 16
elements (272 bytes per row). Its error against the BF16 cache is measured with `euhedral-bench drift --candidate
host-tier --reference-config bf16.yaml --config fp8.yaml` (`--reference-config` names the first run's settings; the
second run's settings differ from it only in the cache format). Both runs decode the forced tokens of the chat document,
so the measurement is teacher-forced. Each row below is the mean over eight 64-step windows (512 steps from the stated
prefix), with 2048-token prefill chunks and single-term MLP linears of layers 22 to 63:

| Prefix | Peak hidden error | Mean KL | Mean of window p99 KL | Largest window p99 KL | Top-1 of 64 |
|---|---|---|---|---|---|
| 4096 | 0.0842 | 5.84e-3 | 6.5e-2 | 0.22 | 60.6 |
| 32768 | 0.0999 | 7.16e-3 | 8.0e-2 | 0.15 | 61.9 |
| 59000 | 0.2796 | 4.87e-3 | 0.26 | 0.66 | 63.9 |

A window's p99 over 64 steps is its worst step or two, so it varies from window to window.

## Exact speculative verifier

Speculative decoding verifies drafts with the base model in row-exact mode: every row of a verification is bit for bit what a
one-row decode at that position computes. The engine's device tests check the logits and the KV and GDN state
against one-row decode, and that generated tokens and final state equal those of
ordinary greedy decoding, across prompts that exercise accepted, partly accepted and rejected drafts.
