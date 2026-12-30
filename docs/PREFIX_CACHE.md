# Prefix cache

A request that starts with tokens an earlier request already processed can prefill only what follows them. The dense engine
keeps the sequence state that prefill produced in a pinned host arena, finds it again by the token prefix it covers,
and copies it back into a fresh sequence before the first prefill quantum. Nothing in the HTTP API changes, and the
cache takes no device memory: the context length and the weight residency are those of an engine without it.

## Settings

| Property | Default | Meaning |
|---|---|---|
| `prefix-cache.size` | 4GiB | Pinned host memory for the cache. 0 turns it off. Memory that cannot be pinned turns it off with a warning, and the engine serves as before. |
| `prefix-cache.checkpoint-tokens` | 2048 | Prompt tokens between stored checkpoints. A positive multiple of 256, the checkpoint granule, and of the prefill chunk. |
| `prefix-cache.copy-piece-bytes` | 16MiB | The most bytes one copy between a sequence and the arena moves. A checkpoint is copied in groups of pieces, each group holding at most this many bytes and running in its own frame chained behind the one before (a single piece larger than this is a group of its own), so one long copy never holds a transfer lane for its whole length; only the last group reports to the cache. Only the Rust engine reads it. |

The Qwen4 MoE server can enable one resident checkpoint with `prefix-cache.flash: single-tenant` (default `off`).
Enable it only when all users of that server may share prompt history. A checkpoint belongs to that server and the
loaded model. A separate server, model reload or restart starts without its checkpoints. Request fields and headers
cannot grant access.

For Qwen4 MoE sharing, `prefix-cache.size` limits the device checkpoint capacity. Explicit `single-tenant` and size
`0` conflict. The first prefill chunk determines the checkpoint width. During automatic prefill growth, startup
chooses the widest supported chunk whose workspace and checkpoint both fit after accounting for the loaded model
and its context. Startup refuses sharing if the checkpoint at the base width or an explicit
`batching.prefill-chunk-tokens` exceeds the capacity or available memory. The `prefix-cache.checkpoint-tokens` and
`prefix-cache.copy-piece-bytes` settings apply to the dense cache. An eligible
prompt has a full first chunk and at least one later prompt token. The server checks exact processed token IDs and
reports cached tokens only after the device has restored the checkpoint.

## Dense cache

The arena is one allocation, 2 MiB aligned with `MADV_HUGEPAGE` and `MADV_COLLAPSE`, registered with `cudaHostRegister`:
the routine that allocates the host-backed weight arena ([NVFP4_RESIDENCY.md](quantization/NVFP4_RESIDENCY.md)), because per-tensor
pinning falls to 4 KiB pages.

## What is stored

A checkpoint is the complete state of a sequence at a token position `p`, and `p` is always a multiple of 256, the
checkpoint granule:

- the KV pages of the 16 full-attention layers (NVFP4, 18 KiB per token, 256-token pages);
- the GDN convolution and recurrent buffers of the 48 linear layers (146.8 MiB, whatever the position);
- for a prompt that speculates, the MTP layer's cache for rows `[0, p - 1)` and the base hidden row of position
  `p - 1` (below).

Checkpoints form a radix tree over token ids (`PrefixTree`). A node covers the tokens between its parent's position and
its own and owns only the KV pages of that span, so prompts that share a prefix store it once. A lookup walks down the
nodes whose tokens equal the prompt's, comparing the tokens themselves, and takes the deepest match that leaves at least
one prompt token to prefill: the logits of the last token have to be computed. Nodes are evicted least recently used
first, only when they have no children and no restore is reading them.

A prefill takes a checkpoint after every `prefix-cache.checkpoint-tokens`, and at the last multiple of 256 before the
prompt ends. A prompt's chunks end at each of them (`PromptCheckpoints::chunk_rows`), so a chunk may be shorter than
`batching.prefill-chunk-tokens`. The second is what lets a follow-up that repeats or extends the prompt prefill only
its last 256 tokens or fewer, whatever the prompt's length.

## Why a restore is exact

Prefill state does not depend on how the prompt is cut into chunks, as long as each chunk starts on the 256-token
grid. A restored sequence prefills the rest of the prompt in other chunks than a cold run (from the restored position,
ending at its own checkpoints), and it still ends with the cold run's state, bit for bit, and samples its tokens. On
one engine, every part of a prompt's prefill gives a row the same bits whatever the chunk's rows and start:

- attention folds each query row's keys in fixed pieces of 4096 keys aligned to position 0, merged in piece order
  (`nvfp4_prefill_fa2_fold.cuh`), at any rows;
- the NVFP4 linears of a prompt take the tile kernel at any rows, never the skinny split-K or the decode kernels, with
  the activation terms (`kernels.nvfp4-single-term`) that the linear's kind and layer fix for the life of the process;
- the trellis linears of a prompt take one route at any rows, chosen by the engine's chunk (the prefill route above
  `kernels.trellis.tensor-core-max-tokens`, else the tensor-core route on 64-row whole-K blocks);
- the residual norm and the GDN recurrence of a prompt take their many-row kernels at any rows; under the chunked recurrence (`kernels.gdn-prompt-recurrence`, the default) a prompt launch starts on a 16-row grid counted from the prompt's first row, so a stated `batching.prefill-chunk-tokens` is a multiple of 16.

Decode and verification keep their own kernels. Two engines with different chunks, or different trellis thresholds, can
give different bits; the cache belongs to one engine. `rust/crates/engine/tests/device/cut_invariance.rs` checks the
state and the tokens under several cuts, and `prefix_restore.rs`, `prefix_mtp.rs` and `prefix_dflash2.rs` check that
a restored run samples a cold run's tokens at the engine's own chunk.

The state at the end of a generation is decode state, not prefill state, so it is never stored. The last multiple of
256 before a prompt's end stands in for the prompt's end.

## Capture and restore

The tree belongs to the cache's owner. Every lookup, reservation, publication, abort and release is a frame built with
the owner's `idHash` (`PrefixCache.HASH`) that stays ordered on it, so these frames run one at a time and the tree takes
no lock; statistics read volatile snapshots. Each call tells the session what happened (`PrefixCache.Steps`) and then
throws the frame the session gave it, the step's Select, so a prefix step is one more step of the generation's chain.

Both directions queue their copies asynchronously on the cache's own stream, in pieces of at most 16 MiB
(`PrefixCopies`): a piece queues its copies and throws the next piece, so no worker holds a long copy. The pieces carry
the owner's `idHash` but are randomized, so they run on any worker. They queue in list order, because a restore copies
the pages of a chain ancestor first and a later node overwrites the page it shares with its parent. The last piece arms a
device-completion boundary; its driver callback publishes the frame that confirms it. Copies run between quanta, because
GDN state changes with every quantum, so a checkpoint is copied before the next chunk is admitted.

A capture's owner frame reserves its bytes first (evicting for room) and queues the copies. Once they complete, the
capture concludes in the sequence's order, and an owner frame publishes the node, or aborts it and gives the bytes
back. A failed copy does not stop the generation. A restore allocates the sequence's state on the cache's stream, as a
first quantum does, so those allocations and uploads come before its copies. It then copies the chain's KV pages and the
last node's GDN state in, publishes the position in the sequence's order, and releases the hit on the owner.

A plain prompt takes its checkpoints inside its prompt graph, the one graph of all its chunks. Before the prompt is
admitted, an owner frame reserves a node at each wanted chunk boundary (`reserveCheckpoints`), chained one under the
next. After each chunk that ends at a reserved node, one stage of the graph queues the copies of the sequence's state
into the node's extent, on its lane. That stage follows every stage of its chunk and touches every layer's carried
state, so the next chunk updates the GDN state only after the copy; the KV rows it copies are append-only. The copies
complete before the prompt's retirement, and an owner frame then publishes the nodes, or gives their bytes back if
the prompt failed (`settleCheckpoints`). A speculative prompt still captures between its chunks.

A capture is work on the sequence, admitted like a quantum, and so is a restore. A cancellation that arrives
mid-capture therefore only flags the sequence, and its buffers are released after the copies' device completion. A
sequence already cancelled is not captured. (Without this, a client that left during prefill released the buffers
under the copy, and the process crashed in `cuMemcpyDtoH`.) A cancelled generation takes no checkpoint at its end, and
a generation cancelled while restoring ends with the sequence released.

## Speculative prompts

A greedy, unconstrained prompt speculates with MTP, and the MTP layer has a KV cache of its own. After a prefill chunk
that ended at `p`, its catch-up has appended row `p - 1`, which pairs the base hidden of position `p - 1` with the token at
`p`, a token that belongs to whichever prompt resumes from there. A checkpoint therefore stores MTP rows below `p - 1` and
the hidden row, and a restore recomputes row `p - 1` with the resuming prompt's next token before it prefills. Rows
before `p - 1` do not depend on what follows.

The recomputed row runs in a one-row catch-up under the prompt's routes, so it has the bits a cold run gives it inside a
chunk's catch-up: a restored sequence's MTP cache is a cold run's, row for row. `prefix_mtp.rs` compares every whole MTP
page with a cold run's after restores that recompute the row.

A prompt that does not speculate (sampling, a constrained output) stores checkpoints without MTP state; a speculating
prompt restores through nodes that have it and stops at the first that does not. A span stored both ways keeps both
nodes.

## Measured

RTX 5070 Ti, i9-14900K, `qwen3_8_27b_nvfp4_compressed`, one worker, greedy with MTP (depth 3), 4 GiB cache, 2026-10-04.
One fork; its iterations agree within about 2%. Each row is the same prompt sent three times, cold (the cache holds
nothing of it) and then warm:

| Prompt tokens | Time to first token, cold | Time to first token, warm | Restored | Prefilled | Restore |
|---|---|---|---|---|---|
| 4096 | 1403 ms | 245-246 ms | 3584 | 512 | 10-12 ms |
| 16384 | 5430 ms | 597-599 ms | 15872 | 512 | 23 ms |
| 32000 | 12517 ms | 930-950 ms | 31744 | 256 | 40 ms |

The cold times are those of the cache-off run (4096: 1371 ms, 16384: 5430 ms, 32000: 12523 ms); the cache-on run's
first iteration of 4096 took 1404 ms. The scenarios of one run share their prompt text, so the cold iteration of the
16384 prompt restored the 4096 prompt's checkpoint at 4096 (4410 ms, 12288 tokens prefilled), and the 32000 prompt's
restored 16384 of its tokens (7564 ms): a prompt that shares only a prefix reuses it.

Capturing: a cold 16384-token prefill took 4970 ms without a cache and 5019 ms taking nine checkpoints (eight on the
interval and one at the last chunk boundary): about 5 ms each, GDN state included. From the layout, those nine
checkpoints are 9 x 147 MiB of GDN state and 18 KiB of KV per token, about 1.6 GiB of the arena (not read back from it).

At the default size the arena holds the GDN state of at most 27 checkpoints, so a deployment with many distinct long
prefixes evicts; the interval and the size are settings for that reason.

## Seeing it work

- Each response reports the prompt tokens restored instead of prefilled: `usage.prompt_tokens_details.cached_tokens`
  (Chat Completions), `usage.input_tokens_details.cached_tokens` (Responses), `usage.cache_read_input_tokens`
  (Messages, whose `input_tokens` then counts only the prefilled ones).
- The server logs one line per answered request under the `euhedral.requests` logger: prompt tokens, how many the
  cache restored, tokens generated, time to the first token and decode rate.
- `/metrics` exports lookups, hits, restored tokens, captures, restores and their times, evictions, checkpoints held
  and arena bytes ([OPERATIONS.md](OPERATIONS.md)).

All three API surfaces render a conversation through the same template, so the same conversation sent through any of
them is the same prompt and shares checkpoints; a request's prompt is encoded once, by the planner. Reasoning settings,
replayed reasoning and tool definitions are part of the rendered prompt, so requests that differ in them share cached
state only up to the first token where their prompts differ.

## Limits

- A prompt of 256 tokens or fewer has no checkpoint and is not looked up; a longer one reuses at most its last
  multiple of 256 before its end.
- The GDN state of a checkpoint is 147 MiB regardless of the position, so a short span costs far more in GDN state than
  in KV. A smaller interval stores more checkpoints in the same arena at a lower reuse per checkpoint.
- Only the first prompt of a session uses the cache. The server opens a session per request.
- Q3, Q4 and Q5 linears still choose their kernel by the chunk's rows, so on an artifact with those formats a restored
  run is not bit-exact with a cold one and can sample other tokens.
- The cache stays off, with a warning in the log, when the folded prefill attention does not serve the model or the
  numerics: exact numerics, or more than 6 query heads per KV head. Without the fold, prompt attention depends on where
  the chunks are cut, so a restore would not be a cold run's.

## Rejected

- Checkpoints at positions off the 256-token grid (the end of a prompt or of a generation): a chunk that starts off the
  grid has no exactness guarantee, and the state after a generation is not prefill state.
- Cutting prompts only on the chunk grid, so that a restored run cuts as a cold run does: it ties checkpoints to the
  chunk and lets the cache's history choose the bits. Prefill gives the same bits under any cut on the grid instead
  (above).
- A hash of the token prefix as the key: the tree compares tokens, which is exact and needs no hash to collide.
- Keeping the last sequence on the device: the device holds the weights, one sequence's KV and its working set; a second
  sequence would come out of the context length or the weights' residency.
