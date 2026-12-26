# Architecture

The server, host frame lifecycle, and dense execution contracts follow the implementation at `b025205e`. Flash-Next shares the serving layer and uses a separate execution plan and expert storage hierarchy.

| Topic | Scope |
|---|---|
| [System architecture](01-system-architecture.md) | Serving, model runtimes, and artifact creation |
| [Request lifecycle](02-request-lifecycle.md) | Planning, admission, generation, and responses |
| [Execution engine](03-execution-engine.md) | Dense quanta, stage graphs, and shared workspaces |
| [Memory architecture](04-memory-architecture.md) | Device, pinned host, and disk residency |
| [Speculative decoding](05-speculative-decoding.md) | Proposals, target verification, and committed state |
| [Quantization](06-quantization.md) | Calibration, format allocation, and conversion |
| [CUDA execution](07-cuda-execution.md) | Format dispatch, stream dependencies, and device completion |
| [Concurrency and ownership](08-concurrency-and-ownership.md) | State ownership, ordering, resource reuse, and shutdown |
| [Qwen execution model](FRAME_MODEL.md) | NFA frame lifecycle, causal handoffs, and device lanes |
| [Multi-sequence execution](MULTI_SEQUENCE.md) | Sequence independence, shared passes, and workspace admission |

Flash-Next details live under [execution](../flash-next/FLASH_NEXT_EXECUTION.md), [residency](../flash-next/FLASH_NEXT_RESIDENCY.md), [lattice](../flash-next/FLASH_NEXT_LATTICE.md), and [disk](../flash-next/FLASH_NEXT_DISK.md). The [documentation index](../README.md) includes user guides and operations.
