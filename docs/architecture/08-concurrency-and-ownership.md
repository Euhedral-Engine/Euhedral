# Concurrency and ownership

A mailbox claim gives one worker at a time access to an owner's mutable state. Workers can drive the owner on different turns. Frame routing determines where eligible work runs. Causal handoffs, device dependencies, and explicit completion orders determine when work can proceed and when results become visible.

```mermaid
flowchart TB
    Input[Request or completion] --> Inbox[Post to owner inbox]
    Inbox --> Claim[Claim state and decide the next work]
    Claim --> Effects[Release claim and hand off work]
    Effects --> Frame[Worker executes eligible frame]
    Frame --> Final[Finalizer settles the step]
    Final -->|Causal handoff| Frame
    Frame -->|Enqueue work| GPU[CUDA stream and event waits]
    GPU -->|Completion or fault| Retire[Settle retirement]
    Retire -->|Confirmed last use| Reuse[Permit storage reuse]
    Retire -->|Sequence result| Commit[Publish in admission order]
    Commit --> Inbox
```

| Resource or state | Owner and ordering rule |
|---|---|
| Request admission | The admission inbox preserves waiting-request order. A released slot lets the oldest eligible request start. |
| Answers | Each answer processes its commands under one claim. It cancels the generation while holding that claim so closing cannot overtake cancellation. Other effects leave after release. |
| Workspace and pass assembly | The workspace owner tracks users of each slot. Each sequence uses a fixed slot. Independent slots can have work in flight together. |
| Persistent sequence state | The sequence owner controls the reserved, submitted, and committed frontiers. Its ordered completion publishes results in admission order. |
| Graphs, device buffers, and DMA loans | The graph run, frame, or retirement parcel holds storage through its last use. Device stream ordering governs accesses. Confirmed completion governs host reuse. |
| Disk windows and durable files | A submitted copy gives its disk window slot back when the copy is confirmed. Durable reference publication advances its saved count over the contiguous prefix of synced chunks. |

Within a dependency chain, the predecessor's `do_finally` offers eligible successors. An asynchronous I/O completion supplies the next frame when its operation finishes. Reserve ordered frames for independently eligible work that requires a relative execution order. An explicit sequencer orders publication when execution itself can proceed independently. Failed or unrun work settles the responsibility it holds.

## Shutdown

The first graceful engine teardown caller owns the deadline. Later callers wait for the shared terminal outcome. The graceful drain advances by completion events, from disk reads and engine layers through task admission, I/O, dead letters, and the lattice. Forced shutdown can take over. It closes the host and lattice before releasing the remaining engine layers in reverse order, with the task pool last.

Shutdown keeps storage that can still be accessed by an unconfirmed operation. A pending disk read can still write into the host window. A submitted disk or expert copy needs confirmed retirement before the engine can release the affected storage. A device fault can wake a waiter to settle failure without proving that those buffers are safe to free.

The server's forced stop interrupts admission when the transport reports cleanup. If the transport drops its report unrun, admission is still interrupted and the stop acknowledgment is withheld. A delivered acknowledgment confirms transport cleanup and delivery of interruptions to the entries. A generation can still hold its slot while launch finishes and cancellation reaches the backend.

## Implementation anchors

- [Engine mailbox](../../rust/crates/engine/src/generation/mailbox.rs), [workspace owner](../../rust/crates/engine/src/generation/order.rs), and [sequence conclusions](../../rust/crates/engine/src/generation/conclusion.rs).
- [Prefix copy settlement](../../rust/crates/engine/src/prefix/copy.rs), [confirmed completion](../../rust/crates/engine/src/context.rs), and [disk staging](../../rust/crates/engine/src/stages/transfer.rs).
- [Engine teardown](../../rust/crates/engine/src/runtime.rs), [Flash-Next storage release](../../rust/crates/engine/src/flash/startup.rs), and [host shutdown](../../rust/crates/runtime/src/closing.rs).
- [API shutdown](../../rust/crates/api-server/src/server.rs) and [reference publication](../../rust/crates/eval/src/reference/run.rs).
