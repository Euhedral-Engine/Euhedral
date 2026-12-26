# Concurrency and ownership

A mailbox claim gives one worker at a time access to an owner's mutable state. Workers can drive the owner on different turns. Routing determines where an eligible frame runs. The mailbox, dependency edges, and ordered completion determine which work can proceed and when its result becomes visible.

```mermaid
flowchart TB
    Input[Request or device completion] --> Inbox[Post to owner inbox]
    Inbox --> Claim[Claim state and decide the next work]
    Claim --> Effects[Release claim and hand off eligible work]
    Effects --> Frame[Worker executes a frame]
    Frame -->|Host result| Final[Finalizer offers eligible successor]
    Final --> Frame
    Frame -->|Submission| GPU[CUDA stream or cross-stream event]
    GPU -->|Confirmed completion| Retire[Retire work and settle its ownership]
    Retire --> Commit[Ordered sequence publication]
    Commit --> Inbox
```

| Resource or state | Owner and ordering rule |
|---|---|
| Request admission and answers | The admission inbox preserves waiting-request order. Each answer owns its commands and terminal response. It cancels the generation while holding the claim so closing cannot overtake cancellation. Other effects leave after the claim is released. |
| Workspace and pass assembly | The workspace owner tracks users of each slot. Each sequence uses a fixed slot. Independent slots can have work in flight together. |
| Persistent sequence state | The sequence owner controls the reserved, submitted, and committed frontiers. The sequence's ordered completion publishes results in admission order. |
| Graphs, device buffers, and DMA loans | A frame or retirement parcel holds them through the last use. Device stream ordering governs device access. A confirmed completion governs host reuse and publication. |
| Disk windows and durable files | A window slot is returned when its uses settle. Durable indexes and reference counts follow data sync. The reference count advances only over completed contiguous chunks. |

An executed host frame can stage its next action and publish it from its finalizer. A native I/O completion supplies the eligible frame after the operation has finished. Refused and discarded work settle the branch that owns it. When device completion cannot be established, its outstanding loans remain withheld from reuse.

The engine's teardown is shared by its close callers. The first graceful caller owns the deadline. Graceful close waits for each layer to drain before starting the next, from disk reads and engine layers through task admission, I/O, dead letters, and the lattice. Forced close can take over. It closes the host and lattice, then releases the remaining engine layers in reverse order. Every caller receives the same terminal close result. If disk reads remain unconfirmed, their window storage stays owned.

The server's forced stop waits for transport cleanup before interrupting admission. Its acknowledgment follows interruption delivery to the entries, which latch the cut and post it to their owners. A generation can still hold its slot while launch finishes and cancellation reaches the backend.

## Implementation anchors

- [Engine mailbox](../../rust/crates/engine/src/generation/mailbox.rs) and [workspace owner](../../rust/crates/engine/src/generation/order.rs).
- [Sequence conclusions](../../rust/crates/engine/src/generation/conclusion.rs) and [prefix copy settlement](../../rust/crates/engine/src/prefix/copy.rs).
- [Engine teardown](../../rust/crates/engine/src/runtime.rs) and [host runtime](../../rust/crates/runtime/src/host.rs).
- [API shutdown](../../rust/crates/api-server/src/server.rs) and [reference publication](../../rust/crates/eval/src/reference/run.rs).
