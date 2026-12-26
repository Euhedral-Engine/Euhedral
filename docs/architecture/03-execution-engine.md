# Execution engine

A dense quantum carries the invocation data for one prefill, decode, verification, or draft pass. A pass may include ready parts of several sequences that share a workspace slot. The execution plan describes stages, their buffer slots, and their dependencies. Each quantum binds the plan to its sequence state and the reusable storage for its workspace slot.

```mermaid
flowchart TB
    Plan[Execution plan] --> Bind[Bind reusable stage graph]
    Seq[Sequence mailbox] --> Admit[Workspace admission mailbox]
    Slots[Independent workspace slots] --> Admit
    Admit --> Bind
    Bind --> Roots[Publish eligible root stages]
    Roots --> Submit[Worker submits a stage]
    Submit --> Finalize[Stage finalizer]
    Finalize -->|Submission edge| Ready[Offer eligible successors]
    Ready --> Submit
    Submit --> Device[CUDA streams and event waits]
    Device -->|Confirmed completion edge| Ready
    Finalize -->|Graph work settles| Retire[Settle graph retirement]
    Device -->|Completion or fault| Retire
    Retire -->|Last use confirmed| Reuse[Permit storage reuse]
    Retire --> Commit[Publish sequence results in admission order]
    Commit --> Seq
```

The workspace owner claims its mailbox to assemble passes and bind graphs. Admission uses the order of the workspace slot and the sequence. A quantum can have a dependency on the prior quantum that used its workspace slot and on the prior quantum of its own sequence. Those can be the same predecessor. A job that only uses sequence state takes only that sequence's dependency. Different workspace slots progress independently.

A stage submission can make another stage eligible when the latter only needs its device work queued. The stage finalizer releases the submission edge, and CUDA stream order or a cross-stream event wait orders the device accesses. A consumer that needs data on the host, or permission to reuse a buffer, follows a confirmed completion marker. File I/O similarly supplies the continuation with the completed read, write, or sync.

The sequence's ordered completion drains the contiguous prefix of admitted work even when its quanta finish out of order. A split prefix-cache copy settles its submission and every copy group before publishing one aggregate result to that completion order. Disk-backed stages wait for the required window slot and asynchronous read before submitting transfers. A submitted copy gives its window slot back only after the copy is confirmed.

## Implementation anchors

- [Plan](../../rust/crates/engine/src/plan/mod.rs) and [pass assembly](../../rust/crates/engine/src/pass_assembler.rs).
- [Workspace admission](../../rust/crates/engine/src/generation/order.rs) and [sequence conclusions](../../rust/crates/engine/src/generation/conclusion.rs).
- [Stage graphs](../../rust/crates/engine/src/quantum/mod.rs), [prefix copy groups](../../rust/crates/engine/src/prefix/copy.rs), and [disk windows](../../rust/crates/engine/src/residency/disk.rs).
- [Frame model](FRAME_MODEL.md), [memory](04-memory-architecture.md), and [CUDA graphs](../kernels/CUDA_GRAPHS.md).
