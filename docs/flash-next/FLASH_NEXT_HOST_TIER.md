# Flash-Next host expert tier

## Qwen4 placement

A complete native device bank takes precedence over a supplied compact companion. Either complete bank
keeps the expert records on the device. The n-gram tables remain file-backed.

A partial native bank can use a second cache in ordinary RAM. It starts empty even when the budget covers
all records. A device miss first checks the RAM directory. A hit copies the record to pinned staging.
A miss reads the artifact and can fill a free or admitted slot. The owner publishes the slot only after a
successful fill. A failed read leaves no usable record. A lost write keeps its backing memory and charge
alive while the operating system may still own it.

## Memory planning

Startup checks both stated limits before loading CUDA and again after opening the lanes. A stated limit
above available memory stops startup. Automatic placement leaves the configured host margin, by default
10% of available memory with a 4 GiB minimum.

The pinned allowance covers mapped weights, expert staging, the upload ring and concurrent pinned workspace.
A compact upload and the following fixed-weight upload share one ring. A ring whose minimum piece size
would exceed the available bytes cannot start. When the embedding cannot be mapped, its device allocation
reduces the space available for experts.

The host budget also covers ordinary workspace, optional checkpoint metadata and the expert directory.
A zero host limit disables the ordinary cache but still permits mandatory transport. The cache gets
page-aligned slots only if it can hold more records than the device cache. Its reservation follows
the directory and every live arena lease.

## The tier is sharded with the device cache, and owned the same way

An expert is a `(bank, expert)` key, and the key's hash chooses its shard. The device cache and the tier use the same hash, so the
tier shard with index *i* holds the records of the experts that device shard *i* serves. Both belong to the cache's owner
(`ExpertCacheOwner`): their directories, slot states, pins and recency lists are plain arrays changed only while a worker polls the
owner, a source of the lattice that applies the records posted to it (a request, a release, a retirement); the lattice never polls a
source twice at a time, so there is no lock and no atomic on the path.

When a miss becomes a load the owner's fetch asks the tier what the load does, and gives the answer to the load's frames in its
`TierDirective`:

| Directive | The load's frames |
| --- | --- |
| `HIT` | copy the record from its slot into the staging buffer; the slot is pinned until the copy retires |
| `FILL` | read the artifact into the reserved slot and copy each part to staging; the slot is pinned until the copy retires |
| `BYPASS` | read the artifact into the staging buffer alone (the record is being filled, every slot is pinned, or admission refused it) |

The read and copy frames touch only memory the directive names. The slot's state changes in the owner's frames, once the copy
retired (`filled` or `used`) or the record could not be read (`abandoned`, which returns the slot). A slot that is filling or
pinned is never a victim.

The fetch reserves everything a load needs before it asks the tier: the device slot, a staging buffer and, for a record the tier does not hold, one of the disk's reads in flight. A fetch that finds any
of them taken waits in the owner and leaves the tier as it was: planning a fill takes a slot and evicts its record, and a fetch
that waits for the disk would otherwise evict a record on every try.

## Replacement

The tier replaces by frequency: the victim is the least requested of 32 sampled ready slots, the least recent among equals
(`RamTierShard`, [FLASH_NEXT_CACHE.md](FLASH_NEXT_CACHE.md)). The model visits layer 0 to 47 and starts again, so the reuse
distance of an expert is a whole pass and a global LRU evicts exactly what the next pass needs. Rejected: the global LRU, and
per-layer quotas of a shard's slots in proportion to each layer's experts (a layer borrowing the slots of layers not using
theirs, a victim from the layer furthest over its quota, otherwise the layer's own least recently used record): the quotas keep a
share of every pass on a cyclic trace that the global LRU thrashes. The frequency policy decodes at 26.8-26.9 tok/s warm at
4096 tokens; the quotas, at 22.8 tok/s, are rejected ([FLASH_NEXT_CACHE.md](FLASH_NEXT_CACHE.md)).

## Admission

A prefill visits nearly every expert of a layer once per chunk, so recency alone replaces each record just before the next chunk
needs it. With admission, a prefill's record that finds no free slot replaces the victim only if it was asked for more often than
the victim was; otherwise it is read around the tier (`BYPASS`). The request counts are halved every ten requests per slot, so a
record that was hot long ago does not keep its slot. Repeated sweeps through 8 slots: recency alone served none of them, admission
half; a tier without admission is rejected.

## Startup fill

Qwen4 reads individual records on demand. There is no startup run of consecutive records to coalesce.
The separate preload API accepts explicitly assigned records. Each chain starts another record after
its outstanding reads complete. A read that ends during submission releases its leases before the
chain advances. After the first error the remaining chains drain before reporting that error.

## Reads in parts

Every record of the artifact is 4096-aligned in offset and length, so the artifact is opened with `O_DIRECT`
(reading through the page cache is rejected): the reads go from the device to the slot or buffer, and
the page cache keeps the memory-mapped n-gram rows instead of records the tier already holds. At most
`memory.weight-streaming.concurrent-reads` records (8) are read at once: the owner's fetch takes a read, and the frame
that has the record gives it back on whichever worker runs it, before the device copy, so the disk is offered the next
record as soon as one is in. The drive reads fastest with a few records in flight and slows past about 30 MB
(docs/flash-next/FLASH_NEXT_DISK.md).

A record the tier does not hold is read in page-aligned parts, each straight into its destination (the tier slot of a
fill, or the staging buffer), and no worker waits for the disk: each part's frame submits its read to the kernel
(io_uring, through `AsyncReads`) and ends, and the read's completion is a frame that the workers find when they poll the
reads' sink. A fill's completion then copies its range into the staging buffer. Whichever part runs first takes the
staging buffer, and the others use it; the parts join (`Join`, a fan-in edge whose arrivals are decided at run time)
into the frame that submits the device copy. The artifact sees up to the read bound of records in flight. A record is
one part by default (`memory.weight-streaming.read-split`): the drive reads a whole record at 6.9 GB/s and a quarter
record at 5.2 GB/s at most. A source that cannot read ranges is read whole, and a machine without io_uring reads each
part on the worker that runs it.

## Device cache replacement

The device cache replaces by S3-FIFO (`ExpertCacheShard`, [FLASH_NEXT_CACHE.md](FLASH_NEXT_CACHE.md)). The layer quotas and the
global recency order are rejected: on the model's decode the two keep the same experts (a few popular experts per layer dominate,
and no cyclic pass evicts them), and S3-FIFO keeps records asked for again through a sweep of records asked for once
(`what_was_asked_for_again_survives_what_was_loaded_once` in
`rust/crates/engine/src/residency/expert_cache/shard_tests.rs`).

## Telemetry

`Qwen4Model.hierarchyStats()` keeps the tiers apart: the GPU cache, the RAM tier by layer (hits, misses, bypasses, evictions,
resident experts and bytes, preload throughput), artifact reads (records, bytes, read time, concurrent-read high-water mark), the
staging copies (records staged, RAM-to-pinned bytes and time, staging buffers pinned) and H2D (bytes, time, copies). The cache's
owner also times its loads (`ExpertCacheOwner.Timings`): from the fetch to the first frame, the read or copy, the hop to the
owner's submit, the copy itself, and the hop from its retirement callback to its frame; and it counts the fetches that found the
cache full. The performance record prints them per load and per token. The tier's counters are written by the shard's owner and read from anywhere, so a
reading under load is approximate.
