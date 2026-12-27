# Flash-Next on the lattice

Flash-Next uses the engine's RustEE host runtime for generation, stage frames, and asynchronous I/O. The sequence owner starts one prefill or decode quantum at a time. Each quantum uses a stage graph sized for its row bucket. Its retirement posts the outcome to the owner, which commits successful rows and makes the next step eligible. See [the frame lifecycle](../architecture/FRAME_MODEL.md#nfa-frame-lifecycle).

## Layer execution

```mermaid
flowchart TB
    Block[Attention or GDN block] --> Route[Route and copy selection to host]
    Block --> Shared[Shared expert]
    Route -->|Device completion| Plan[Group routed work and upload its description]
    Plan --> FetchA[Fetch routed expert A]
    Plan --> FetchB[Fetch routed expert B]
    FetchA -->|Lease with copy marker| ExpertA[Run expert A]
    FetchB -->|Lease with copy marker| ExpertB[Run expert B]
    Plan -->|Submission edge| ExpertA
    Plan -->|Submission edge| ExpertB
    ExpertA --> Combine[Combine results in expert index order]
    ExpertB --> Combine
    Shared --> Combine
    Combine --> Next[Inject result and advance to next layer]
```

The router's device-completion edge makes its selection safe to read on the host. The plan groups work by expert and submits a copy of its description. On the cache-backed path each active expert has a fetch and a compute stage. An expert can submit as soon as it has its lease and its graph dependencies are satisfied. Its stream waits for any required copy marker and the plan's upload. The combine stage follows the shared and routed expert stages. The order of additions within the combine kernel is independent of the order in which branches supplied their results.

If the previous quantum is still in flight, the embedding waits on its final device marker before writing shared
workspace. The n-gram ID stage uses quantum-private state. For resident Qwen4 prompt chunks of at least
512 rows, each gather part issues its reads on its own host frame. This lets the parts submit reads concurrently.
Other chunks issue reads when the ID stage opens each gather gate. A part holds its gate until it publishes its
pinned records or reports a failure. The per-layer embedding uploads the parts in row order after all succeed.

## Resident Qwen4 prefill

With `device-if-resident`, startup can publish the complete calibrated expert bank and hold its leases until the
model drains. When the native grouped kernels and indexed pack are available, the largest prompt bucket uses a
single expert stage per layer for chunks above 16 rows. Smaller chunks, verification, and exact arithmetic retain
their existing graphs. A partial bank keeps the cache-backed path.

The host still groups the router choices by expert. Each tile names the logical expert and a span in the compact
pair list. The expert stage waits for the descriptor upload, the packed input rows, and the shared branch. It
checks the bank addresses before the projections, applies each pair's routing weight once, and accumulates in
ascending expert order. The last layer copies all status words into the unused staging slots even when the
prompt chunk skips scoring. Retirement checks every layer before publishing the rows. A canceled or failed
chunk publishes no rows, and its storage stays live until the queued work retires.

## Resident Qwen4 decode

The default `kernels.graphs.captures-per-view: 0` keeps the separate block, expert and injection stages.
With a positive setting an ordinary one-row decode can submit each GDN block, its resident experts and
the final injection as one home-lane stage. The sequence owns one graph slot per GDN layer. The first use runs directly, the second
records, and subsequent uses replay with the same addresses and launch arguments. Each replay reads current
state and router choices from device memory. Sparse attention keeps its position-dependent stages. The head
copies status into the current quantum's staging, and retirement checks it before the owner publishes a token.

The device runtime reserve covers the executable pool. Startup admits the host recordings only after the
bank and prompt workspace fit. With a smaller runtime reserve, insufficient host space, exact numerics or
verification, the three original stages stay separate. A recording refusal can leave the work running directly.
The quantum holds each submission's resources through retirement, including after cancellation or failure.

## Expert loads

A mailbox claim gives the cache owner exclusive access to its device-slot and host-tier bookkeeping. Requests, lease releases, read completions, submissions, and retirements post messages to that owner. A request waits there when its required slot, staging buffer, or read allowance is unavailable. A change to that resource makes the waiting work eligible for another attempt.

On a miss the cache reserves the resources for the load. File reads can fan out into parts and join when every part settles. A host-tier hit copies the record from RAM into staging. After the load's source data is ready, the cache offers the copy frame. The lease can be delivered once the copy is submitted, with its marker attached. Expert compute waits on that marker on the device. A confirmed copy retirement returns the pinned staging buffer. After successful submission, the expert stage releases its lease with a marker that a subsequent refill must follow. A stopped stage can release an unused lease immediately. A retry retains the lease for its next attempt. If submission fails or unwinds after it may have queued device reads, the quantum holds the lease for retirement.

## Cancellation and shutdown

Cancellation stops further work for the request and lets submitted device work retire. The sequence owner discards the canceled quantum's rows and releases its request at settlement. An expert copy already submitted can still hold both source and destination after a failed or canceled request.

Graceful shutdown waits for the generation and expert cache before closing the host runtime. Forced shutdown can end host progress first. The model stays allocated when its generation or cache still has work in flight or an expert copy cannot be confirmed. See [shared shutdown](../architecture/08-concurrency-and-ownership.md#shutdown).

## Implementation anchors

- [Flash generation](../../rust/crates/engine/src/flash/generate.rs), [row buckets and workspace dependencies](../../rust/crates/engine/src/flash/step.rs), and [stage topology](../../rust/crates/engine/src/flash/plan.rs).
- [Expert fetch](../../rust/crates/engine/src/flash/moe/fetch.rs), [expert computation](../../rust/crates/engine/src/flash/moe/expert.rs), and [cache owner](../../rust/crates/engine/src/residency/expert_cache/owner.rs).
- [Expert file reads](../../rust/crates/engine/src/residency/experts/source.rs), [Flash-Next shutdown](../../rust/crates/engine/src/flash/startup.rs), and [Flash-Next residency](FLASH_NEXT_RESIDENCY.md).
