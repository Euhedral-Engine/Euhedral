//! The attention cache: pages of key and value rows per full-attention layer, in the sequence's [`KvFormat`].
//!
//! A page holds 256 token rows of every KV head, a K plane then a V plane, and never moves. A layer's page table is a
//! device array of raw page addresses (the K planes, then the V planes), grown by doubling; the attention kernels
//! read the pages through it. Reservation runs inside the owning quantum on its lane: it allocates pages in stream
//! order and uploads a rewritten table from pinned staging by a queued copy, so it never waits for the device.
//! The staging is handed back in a [`KvRetained`] for the caller to keep until the lane has reached the quantum's
//! marker.
//!
//! Pages and tables are shared with the quanta that read them. A quantum takes a [`KvView`] at admission, which holds
//! the cache's pages and page tables of that moment (a [`PageStore`] behind an `Arc`); growing the cache after that
//! makes a copy of the store, so the view keeps the old tables and pages alive. A page or a table is freed when the
//! last holder lets go, a quantum after its retirement or the cache itself: its [`SharedBuffer`] hands the buffer to
//! the cache's [`ReleasedBuffers`] for the stream-ordered free, never the synchronizing one; the generation's owner
//! frees what has been handed over on each of its turns. The host region and arena are allocated at startup and freed
//! with the cache (the owner drops the cache after its last quantum has retired); a view holds them too, so they are
//! never freed under a reader.
//!
//! Rows move through three frontiers. `reserved` rows are backed by pages. `submitted` rows are written by work
//! queued on the owning quantum's lane; later stages of that quantum may read them, because the lane's order puts
//! those reads after the writes. `committed` rows are published once the quantum's device work retired; nothing
//! beyond them is visible to other quanta. One cache has one set of frontiers: its layers append in lockstep.
//!
//! With host pages, only the first `device_pages` pages of each layer are device memory. The pages past them live in
//! one pinned host arena, and the page tables address them in one device region shared by the layers: before a layer
//! reads, [`KvCache::stage_in`] copies its host pages into the region, and afterwards [`KvCache::stage_out`] copies
//! the pages it wrote back, both on the quantum's lane.

use std::sync::Arc;

use euhedral_graph::{LanePool, Marker};
use euhedral_inference_cuda::{
    AllocationId, CudaError, CudaLibrary, DeviceBuffer, DevicePtr, HostWeightsArena, KernelOps, LaneOps, PinnedPool,
    PooledPinned,
};
use euhedral_inference_settings::KvFormat;
use thiserror::Error;

use crate::residency::layout::{PAGE_TOKENS, plane_page_bytes};
use euhedral_inference_cuda::released::ReleasedBuffers;

/// Rows of the quanta whose host page copies depend only on the reservation: decode, verification and draft quanta,
/// which append at the end of the reserved rows and touch at most its last two pages.
pub const STAGED_TAIL_ROWS: u64 = 8;

/// Why a cache refused a request.
#[derive(Debug, Error)]
pub enum KvError {
    #[error("a KV append must continue the submitted frontier at {submitted}, not {start}, with at least one row")]
    NotContiguous { start: u64, submitted: u64 },
    #[error("an attention cache of {required} rows is longer than the {planned} rows planned for it")]
    TooLong { required: u64, planned: u64 },
    #[error("a KV append of {rows} rows at {start} reaches past the largest row count")]
    RowsOverflow { start: u64, rows: u64 },
    #[error("{what}: {rows} rows exceed the {limit} rows available")]
    Frontier { what: &'static str, rows: u64, limit: u64 },
    #[error("a KV cache is truncated between quanta, but an append is in flight")]
    AppendInFlight,
    #[error("the KV cache holds {heads} wide rows; it needs complete 256-value heads")]
    Width { heads: u64 },
    #[error(transparent)]
    Cuda(#[from] CudaError),
}

/// The sources and destinations of queued table uploads. The caller holds these through the owner lane's
/// retirement, including failed reservations. Published tables outlive this hold through the cache and its views.
#[derive(Debug, Default)]
pub struct KvRetained {
    pub staging: Vec<PooledPinned>,
    tables: Vec<Arc<SharedBuffer>>,
}

impl KvRetained {
    /// Whether nothing is held.
    pub fn is_empty(&self) -> bool {
        self.staging.is_empty() && self.tables.is_empty()
    }
}

/// A stream-ordered device buffer (a page or a page table) shared by the cache and the views of the quanta that
/// read it. The last holder to let go hands it to the cache's [`ReleasedBuffers`], to be freed in stream order by the
/// generation's owner; it is never freed by the synchronizing `cudaFree`. By then every quantum that held it has
/// retired, so no reader is left.
#[derive(Debug)]
pub struct SharedBuffer {
    buffer: Option<DeviceBuffer>,
    released: Arc<ReleasedBuffers>,
}

impl SharedBuffer {
    fn new(buffer: DeviceBuffer, released: &Arc<ReleasedBuffers>) -> Arc<SharedBuffer> {
        Arc::new(SharedBuffer {
            buffer: Some(buffer),
            released: Arc::clone(released),
        })
    }

    /// The device address.
    pub fn ptr(&self) -> DevicePtr {
        self.buffer.as_ref().map_or(DevicePtr::NULL, DeviceBuffer::ptr)
    }

    /// The allocation's serial.
    pub fn generation(&self) -> AllocationId {
        self.buffer.as_ref().map_or(AllocationId(0), DeviceBuffer::generation)
    }

    /// The size in bytes.
    pub fn bytes(&self) -> usize {
        self.buffer.as_ref().map_or(0, DeviceBuffer::bytes)
    }
}

impl Drop for SharedBuffer {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.released.give(buffer);
        }
    }
}

/// The pages past the device share: one pinned arena for every layer and the device region they share.
#[derive(Debug)]
struct HostPages {
    /// Declared first: it is freed before the region the tables address. Shared with the views of the quanta that
    /// copy pages to and from it.
    arena: Arc<HostWeightsArena>,
    region: Arc<DeviceBuffer>,
    device_pages: u64,
    /// Bytes of one layer's host pages.
    layer_bytes: u64,
}

#[derive(Clone, Debug, Default)]
struct LayerPages {
    pages: Vec<Arc<SharedBuffer>>,
    table: Option<Arc<SharedBuffer>>,
}

/// The pages and page tables of every layer: what a view keeps alive. Cloning it copies the handles, not the memory.
#[derive(Clone, Debug, Default)]
pub struct PageStore {
    layers: Vec<LayerPages>,
}

/// The pages of the attention layers of one sequence.
#[derive(Debug)]
pub struct KvCache {
    format: KvFormat,
    plane_page_bytes: u64,
    /// Pages a layer may hold, device and host.
    max_pages: u64,
    store: Arc<PageStore>,
    released: Arc<ReleasedBuffers>,
    host: Option<HostPages>,
    table_slots: u64,
    reserved: u64,
    /// The rows that were reserved when the latest [`KvCache::reserve`] call began: what that call had to grow from.
    reserved_before: u64,
    /// How many times [`KvCache::reserve`] has been called: stamped into the views taken after it.
    epoch: u64,
    submitted: u64,
    committed: u64,
}

impl KvCache {
    /// A cache of `layers` layers of rows `kv_width` wide, for up to `device_tokens + host_tokens` positions. The
    /// tokens past `device_tokens` live in pinned host memory (`host_tokens` of 0: every page on the device). This
    /// allocates the host arena and the device region with the waiting allocators: startup only. Pages and tables
    /// are allocated on demand, by [`KvCache::reserve`], and freed through `released` when their last holder lets go.
    pub fn new(
        library: &Arc<CudaLibrary>,
        released: &Arc<ReleasedBuffers>,
        layers: usize,
        kv_width: u64,
        format: KvFormat,
        device_tokens: u64,
        host_tokens: u64,
    ) -> Result<KvCache, KvError> {
        if kv_width == 0 || !kv_width.is_multiple_of(256) {
            return Err(KvError::Width { heads: kv_width });
        }
        let plane = plane_page_bytes(kv_width, format);
        let device_pages = device_tokens.div_ceil(PAGE_TOKENS);
        let host_pages = host_tokens.div_ceil(PAGE_TOKENS);
        let host = if host_pages > 0 && layers > 0 {
            let region_bytes = host_pages * 2 * plane;
            let layer_bytes = region_bytes;
            Some(HostPages {
                arena: Arc::new(HostWeightsArena::alloc(
                    library,
                    (layer_bytes * layers as u64) as usize,
                )?),
                region: Arc::new(DeviceBuffer::alloc(library, region_bytes as usize)?),
                device_pages,
                layer_bytes,
            })
        } else {
            None
        };
        Ok(KvCache {
            format,
            plane_page_bytes: plane,
            max_pages: device_pages + if host.is_some() { host_pages } else { 0 },
            store: Arc::new(PageStore {
                layers: (0..layers).map(|_| LayerPages::default()).collect(),
            }),
            released: Arc::clone(released),
            host,
            table_slots: 0,
            reserved: 0,
            reserved_before: 0,
            epoch: 0,
            submitted: 0,
            committed: 0,
        })
    }

    /// The format of the rows.
    pub fn format(&self) -> KvFormat {
        self.format
    }

    /// Layers in the cache.
    pub fn layers(&self) -> usize {
        self.store.layers.len()
    }

    /// Bytes of one plane (K or V) of one page.
    pub fn plane_page_bytes(&self) -> u64 {
        self.plane_page_bytes
    }

    /// The rows the cache can hold at most.
    pub fn planned_rows(&self) -> u64 {
        self.max_pages * PAGE_TOKENS
    }

    /// Rows backed by pages.
    pub fn reserved(&self) -> u64 {
        self.reserved
    }

    /// Rows whose writes are queued on the owning quantum's lane.
    pub fn submitted(&self) -> u64 {
        self.submitted
    }

    /// Rows published to every reader.
    pub fn committed(&self) -> u64 {
        self.committed
    }

    /// Pages each layer holds on the device now.
    pub fn device_pages(&self) -> usize {
        self.store.layers.first().map_or(0, |layer| layer.pages.len())
    }

    /// The device bytes the cache holds: every page, every table, and the host pages' region.
    pub fn device_bytes(&self) -> u64 {
        let pages: u64 = self.store.layers.iter().map(|layer| layer.pages.len() as u64).sum();
        let tables: u64 = self
            .store
            .layers
            .iter()
            .filter_map(|layer| layer.table.as_ref())
            .map(|table| table.bytes() as u64)
            .sum();
        pages * 2 * self.plane_page_bytes + tables + self.host.as_ref().map_or(0, |host| host.region.bytes() as u64)
    }

    /// Allocates, in `pool`, the pinned staging every reservation of this cache can take, so that
    /// [`KvCache::reserve`] never allocates: for each size of page table the cache can grow to, `copies` sets of one
    /// buffer per layer (a reservation holds one set until the caller retires it behind its marker). The allocation
    /// waits: startup only.
    pub fn prime_staging(&self, pool: &Arc<PinnedPool>, copies: usize) -> Result<(), CudaError> {
        let mut slots = 1u64;
        loop {
            let loans = (0..copies * self.store.layers.len())
                .map(|_| pool.acquire((slots * 16) as usize))
                .collect::<Result<Vec<_>, _>>()?;
            drop(loans);
            if slots >= self.max_pages {
                return Ok(());
            }
            slots *= 2;
        }
    }

    /// Whether appending `rows` rows at `start` fits the reserved pages, so that reserving neither allocates nor
    /// uploads a page table.
    pub fn reserves(&self, start: u64, rows: u64) -> bool {
        start.checked_add(rows).is_some_and(|end| end <= self.reserved)
    }

    /// Counts a reservation of `rows` rows at `start`: the pages a layer must hold for it when that is more than the
    /// reserved rows, `None` when the reserved rows already hold it. Refuses a request that does not continue the
    /// submitted frontier, one whose end overflows, and one beyond the pages planned.
    fn pages_to_reserve(&mut self, start: u64, rows: u64) -> Result<Option<u64>, KvError> {
        if start != self.submitted || rows == 0 {
            return Err(KvError::NotContiguous {
                start,
                submitted: self.submitted,
            });
        }
        self.reserved_before = self.reserved;
        self.epoch += 1;
        let required = start.checked_add(rows).ok_or(KvError::RowsOverflow { start, rows })?;
        if required <= self.reserved {
            return Ok(None);
        }
        let count = required.div_ceil(PAGE_TOKENS);
        if count > self.max_pages {
            return Err(KvError::TooLong {
                required,
                planned: self.planned_rows(),
            });
        }
        Ok(Some(count))
    }

    /// Reserves `rows` contiguous append rows at `start`, without publishing them. The rows continue the submitted
    /// frontier. This queues stream-ordered allocations and table uploads on `lane` and waits for nothing. Each
    /// upload's source and destination are added to `retained` before enqueue. No table geometry is published until
    /// every layer accepted its upload.
    ///
    /// The pages and the table are allocated in stream order on `lane`, and the upload is queued through the same
    /// `lane`: an upload queued on another stream could run before that allocation has completed, and write the table
    /// before it exists. One [`LaneOps`] does both, so they cannot differ.
    pub fn reserve(
        &mut self,
        lane: &mut dyn LaneOps,
        pool: &Arc<PinnedPool>,
        start: u64,
        rows: u64,
        retained: &mut KvRetained,
    ) -> Result<(), KvError> {
        let Some(count) = self.pages_to_reserve(start, rows)? else {
            return Ok(());
        };
        let device = self.host.as_ref().map_or(count, |host| count.min(host.device_pages));
        let published_slots = self.table_slots;
        let mut slots = published_slots.max(1);
        while slots < count {
            slots *= 2;
        }
        let table_bytes = slots * 2 * 8;
        let plane = self.plane_page_bytes;
        let region = self.host.as_ref().map(|host| host.region.ptr());
        publish_reservation(
            &mut self.store,
            &mut self.table_slots,
            &mut self.reserved,
            slots,
            count,
            |store| {
                for layer in &mut store.layers {
                    while (layer.pages.len() as u64) < device {
                        layer.pages.push(SharedBuffer::new(
                            lane.alloc_async((2 * plane) as usize)?,
                            &self.released,
                        ));
                    }
                    let next = if slots == published_slots {
                        None
                    } else {
                        Some(SharedBuffer::new(
                            lane.alloc_async(table_bytes as usize)?,
                            &self.released,
                        ))
                    };
                    let mut staging = pool.acquire(table_bytes as usize)?;
                    let entries = staging.buffer_mut().as_mut_slice();
                    write_tables(&mut entries[..table_bytes as usize], slots, count, plane, |page| {
                        if page < device {
                            layer.pages[page as usize].ptr()
                        } else {
                            region.unwrap_or(DevicePtr::NULL).offset((page - device) * 2 * plane)
                        }
                    });
                    let table = next.as_ref().or(layer.table.as_ref());
                    let target = table.map_or(DevicePtr::NULL, |table| {
                        retained.tables.push(Arc::clone(table));
                        table.ptr()
                    });
                    // The staging is retained from here on: the queued copy reads it even if a later call fails.
                    retained.staging.push(staging);
                    let staged = retained.staging[retained.staging.len() - 1].buffer();
                    // SAFETY: the staging stays alive and unmodified in `retained` until the caller retires it behind the
                    // lane's marker, which is after the copy has run.
                    unsafe { lane.copy_upload_to_device(target, staged, 0, table_bytes as usize) }?;
                    if let Some(next) = next {
                        // The table it replaces stays with the views that hold it.
                        layer.table = Some(next);
                    }
                }
                Ok(())
            },
        )
    }

    /// Records that the writes for `rows` reserved rows after the submitted frontier were queued on the owning
    /// quantum's lane (a prompt's chunks, one after another).
    pub fn appended(&mut self, rows: u64) -> Result<(), KvError> {
        let end = self.submitted.saturating_add(rows);
        if rows == 0 || end > self.reserved {
            return Err(KvError::Frontier {
                what: "a KV append exceeds the reserved rows",
                rows: end,
                limit: self.reserved,
            });
        }
        self.submitted = end;
        Ok(())
    }

    /// Publishes the whole submitted frontier. Called only after the quantum's device work retired.
    pub fn commit_submitted(&mut self) {
        self.committed = self.submitted;
    }

    /// Publishes the `rows` rows a quantum appended, every one of them, once its device work retired. Rows a later
    /// quantum appended meanwhile stay submitted.
    pub fn commit(&mut self, rows: u64) -> Result<(), KvError> {
        let end = self.committed.saturating_add(rows);
        if end > self.submitted {
            return Err(KvError::Frontier {
                what: "committed rows exceed the submitted frontier",
                rows: end,
                limit: self.submitted,
            });
        }
        self.committed = end;
        Ok(())
    }

    /// Publishes only the first `rows` submitted rows (a speculative verification's accepted prefix); the rest are
    /// dropped, and the next append overwrites them.
    pub fn commit_prefix(&mut self, rows: u64) -> Result<(), KvError> {
        self.commit(rows)?;
        self.submitted = self.committed;
        Ok(())
    }

    /// Drops a submitted frontier that must not become visible, such as a failed quantum's.
    pub fn discard(&mut self) {
        self.submitted = self.committed;
    }

    /// Drops committed rows from `rows` on (speculative draft rows), between quanta. The rows stay in their pages
    /// until the next append overwrites them; no reader sees past the frontier.
    pub fn truncate(&mut self, rows: u64) -> Result<(), KvError> {
        if self.submitted != self.committed {
            return Err(KvError::AppendInFlight);
        }
        if rows > self.committed {
            return Err(KvError::Frontier {
                what: "a cache can only truncate committed rows",
                rows,
                limit: self.committed,
            });
        }
        self.committed = rows;
        self.submitted = rows;
        Ok(())
    }

    /// The device address of layer `layer`'s K page-address table; the V table follows at
    /// [`KvCache::value_table`].
    pub fn key_table(&self, layer: usize) -> Option<DevicePtr> {
        self.store.layers.get(layer)?.table.as_ref().map(|table| table.ptr())
    }

    /// The device address of layer `layer`'s V page-address table.
    pub fn value_table(&self, layer: usize) -> Option<DevicePtr> {
        self.key_table(layer)
            .map(|key| value_table_address(key, self.table_slots))
    }

    /// The allocation behind layer `layer`'s page table, for the capture key of a graph that reads it.
    pub fn table_generation(&self, layer: usize) -> Option<AllocationId> {
        self.store
            .layers
            .get(layer)?
            .table
            .as_ref()
            .map(|table| table.generation())
    }

    /// The number of [`KvCache::reserve`] calls so far.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// The pinned arena that holds the host pages, one run of pages per layer, when the cache has host pages.
    pub fn host_arena(&self) -> Option<&HostWeightsArena> {
        self.host.as_ref().map(|host| &*host.arena)
    }

    /// The device region the host pages are read and written through, when the cache has host pages.
    #[cfg(feature = "test-oracles")]
    pub fn host_region(&self) -> Option<&DeviceBuffer> {
        self.host.as_ref().map(|host| &*host.region)
    }

    /// The arena, for writing, while no quantum's view holds it.
    #[cfg(feature = "test-oracles")]
    pub fn host_arena_mut(&mut self) -> Option<&mut HostWeightsArena> {
        self.host.as_mut().and_then(|host| Arc::get_mut(&mut host.arena))
    }

    /// The device pages of layer `layer`, each its K plane then its V plane.
    pub fn pages(&self, layer: usize) -> impl Iterator<Item = DevicePtr> + '_ {
        self.store
            .layers
            .get(layer)
            .into_iter()
            .flat_map(|layer| layer.pages.iter().map(|page| page.ptr()))
    }

    /// The device address of the pair of planes of a resident page.
    pub fn resident_page(&self, layer: usize, page: usize) -> Option<DevicePtr> {
        self.store.layers.get(layer)?.pages.get(page).map(|page| page.ptr())
    }

    /// Host pages the reserved rows reach (0 without host pages).
    pub fn reserved_host_pages(&self) -> u64 {
        self.host.as_ref().map_or(0, |host| {
            (self.reserved / PAGE_TOKENS).saturating_sub(host.device_pages)
        })
    }

    /// What the stages of a quantum read of this cache, as it is now: copy it into the quantum at admission, after
    /// the reservation. The cache itself stays with its owner.
    pub fn view(&self) -> KvView {
        let slots = self.table_slots;
        KvView {
            format: self.format,
            plane_page_bytes: self.plane_page_bytes,
            reserved: self.reserved,
            reserved_before: self.reserved_before,
            epoch: self.epoch,
            ready: None,
            tables: self
                .store
                .layers
                .iter()
                .map(|layer| {
                    layer.table.as_ref().map(|table| LayerTable {
                        key: table.ptr(),
                        value: table.ptr().offset(slots * 8),
                        generation: table.generation(),
                    })
                })
                .collect(),
            host: self.host.as_ref().map(|host| HostView {
                arena: Arc::clone(&host.arena),
                _region: Arc::clone(&host.region),
                region: host.region.ptr(),
                device_pages: host.device_pages,
                layer_bytes: host.layer_bytes,
                reserved_host_pages: self.reserved_host_pages(),
            }),
            store: Arc::clone(&self.store),
        }
    }

    /// As [`KvView::stage_in`], for the cache as it is now.
    pub fn stage_in(&self, kernels: &mut dyn KernelOps, layer: usize, start: u64, rows: u64) -> Result<(), KvError> {
        self.view().stage_in(kernels, layer, start, rows)
    }

    /// As [`KvView::stage_out`], for the cache as it is now.
    pub fn stage_out(&self, kernels: &mut dyn KernelOps, layer: usize, start: u64, rows: u64) -> Result<(), KvError> {
        self.view().stage_out(kernels, layer, start, rows)
    }
}

/// The page tables of one layer as a view holds them.
#[derive(Clone, Copy, Debug)]
struct LayerTable {
    key: DevicePtr,
    value: DevicePtr,
    generation: AllocationId,
}

/// The pinned arena and device region of a cache's host pages, as a view holds them.
#[derive(Clone, Debug)]
struct HostView {
    arena: Arc<HostWeightsArena>,
    /// Keeps the region alive; `region` is its address.
    _region: Arc<DeviceBuffer>,
    region: DevicePtr,
    device_pages: u64,
    layer_bytes: u64,
    reserved_host_pages: u64,
}

/// What a quantum's stages read of an attention cache: its format, the device addresses of each layer's page tables
/// and their allocation serials, the rows reserved when the quantum was admitted, and what the copies of host pages
/// need. It is a value copied at admission, so no stage touches the cache the owner reserves and commits.
///
/// The view keeps alive what it names: the pages and page tables of that moment (a [`PageStore`] behind an `Arc`),
/// and the host arena and region. A page table the cache outgrows afterwards is freed only when the last view that
/// holds it is dropped, through the cache's released buffers (see [`SharedBuffer`]). Drop a quantum, and so its view,
/// only after its device work has retired.
///
/// Pages are allocated in stream order on the lane that reserved them. A stage on another lane must be ordered
/// behind that allocation: the owner passes the marker of the reserving submission with
/// [`KvView::ready_after`], and the cache stages wait for it on the device (`Launch::waits`). The owner passes it
/// as long as the reservation has not completed.
#[derive(Clone, Debug)]
pub struct KvView {
    format: KvFormat,
    plane_page_bytes: u64,
    reserved: u64,
    reserved_before: u64,
    epoch: u64,
    ready: Option<Marker>,
    tables: Vec<Option<LayerTable>>,
    host: Option<HostView>,
    store: Arc<PageStore>,
}

impl KvView {
    /// The format of the rows.
    pub fn format(&self) -> KvFormat {
        self.format
    }

    /// Bytes of one plane (K or V) of one page.
    pub fn plane_page_bytes(&self) -> u64 {
        self.plane_page_bytes
    }

    /// The device address of page `page` of layer `layer` (K plane, then V plane), when that page is on the device:
    /// a page of the host region has none.
    pub fn page(&self, layer: usize, page: usize) -> Option<DevicePtr> {
        self.store.layers.get(layer)?.pages.get(page).map(|page| page.ptr())
    }

    /// The marker of the work that reserved the rows this view reads, which the stages that read them wait for.
    pub fn ready(&self) -> Option<Marker> {
        self.ready
    }

    /// The view with the reserving submission's marker: the stages that read the cache wait for it on the device.
    pub fn ready_after(mut self, marker: Marker) -> Self {
        self.ready = Some(marker);
        self
    }

    /// The view with the reserving submission's marker, unless its work has completed (`lanes` has reached it): then
    /// nothing needs ordering and the view stays as it is. A marker older than its lane's ring is safe to wait for: the
    /// lanes treat it as done.
    pub fn ordered_after(self, marker: Marker, lanes: &LanePool) -> Self {
        if lanes.reached(marker) {
            self
        } else {
            self.ready_after(marker)
        }
    }

    /// Rows backed by pages when the view was taken.
    pub fn reserved(&self) -> u64 {
        self.reserved
    }

    /// The reservation this view followed: the number of [`KvCache::reserve`] calls the cache had had when the view
    /// was taken. Two views of consecutive quanta differ by exactly one.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Whether the reservation that backed an append of `rows` rows at `start` had to allocate pages or upload a page
    /// table: the latest [`KvCache::reserve`] before the view was taken began with fewer rows than the append needs.
    /// A graph cannot repeat such a reservation, so the quantum runs stage by stage. Call `reserve` once for every
    /// quantum, whether or not it grows.
    pub fn grew_for(&self, start: u64, rows: u64) -> bool {
        start.saturating_add(rows) > self.reserved_before
    }

    /// The allocation serial of every page table of the view and of the device region host pages pass through, in
    /// layer order: what a captured graph that reads them is keyed on.
    pub fn generations(&self, out: &mut Vec<AllocationId>) {
        out.extend(self.tables.iter().flatten().map(|table| table.generation));
        if let Some(host) = &self.host {
            out.push(host._region.generation());
        }
    }

    /// Host pages the reserved rows reach: the pages `stage_in` and `stage_out` copy, which a graph captures the sizes
    /// of.
    pub fn reserved_host_pages(&self) -> u64 {
        self.host.as_ref().map_or(0, |host| host.reserved_host_pages)
    }

    /// Whether appending `rows` rows at `start` fits the reserved pages.
    pub fn reserves(&self, start: u64, rows: u64) -> bool {
        start + rows <= self.reserved
    }

    /// The device address of layer `layer`'s K page-address table.
    pub fn key_table(&self, layer: usize) -> Option<DevicePtr> {
        self.tables.get(layer)?.as_ref().map(|table| table.key)
    }

    /// The device address of layer `layer`'s V page-address table.
    pub fn value_table(&self, layer: usize) -> Option<DevicePtr> {
        self.tables.get(layer)?.as_ref().map(|table| table.value)
    }

    /// The allocation behind layer `layer`'s page table, for the capture key of a graph that reads it.
    pub fn table_generation(&self, layer: usize) -> Option<AllocationId> {
        self.tables.get(layer)?.as_ref().map(|table| table.generation)
    }

    /// Queues on `kernels` the copy of layer `layer`'s host pages that an append of `rows` rows at `start`
    /// and the attention after it read into the device region: every reserved one for a quantum of at most
    /// [`STAGED_TAIL_ROWS`] rows, otherwise those holding the rows before `start + rows`. Nothing without host
    /// pages.
    pub fn stage_in(&self, kernels: &mut dyn KernelOps, layer: usize, start: u64, rows: u64) -> Result<(), KvError> {
        let Some(host) = &self.host else { return Ok(()) };
        let reserved = host.reserved_host_pages;
        if reserved == 0 {
            return Ok(());
        }
        let pages = if rows <= STAGED_TAIL_ROWS {
            reserved
        } else {
            reserved.min((start + rows).div_ceil(PAGE_TOKENS).saturating_sub(host.device_pages))
        };
        if pages == 0 {
            return Ok(());
        }
        let offset = layer as u64 * host.layer_bytes;
        // SAFETY: the arena lives as long as the view (it is shared); the host pages of a layer are written only by
        // the copy `stage_out` queues on the same lane, which the lane orders before this one.
        unsafe {
            kernels.copy_host_weights_to_device(
                host.region,
                &host.arena,
                offset as usize,
                (pages * 2 * self.plane_page_bytes) as usize,
            )
        }?;
        Ok(())
    }

    /// Queues on `kernels` the copy back to host memory of the host pages that an append of `rows` rows at
    /// `start` wrote: the last two reserved ones for a quantum of at most [`STAGED_TAIL_ROWS`] rows (an append at the
    /// end of the reservation touches no other), otherwise exactly those holding its rows.
    pub fn stage_out(&self, kernels: &mut dyn KernelOps, layer: usize, start: u64, rows: u64) -> Result<(), KvError> {
        let Some(host) = &self.host else { return Ok(()) };
        let reserved = host.reserved_host_pages;
        if reserved == 0 {
            return Ok(());
        }
        let (first, end) = if rows <= STAGED_TAIL_ROWS {
            (reserved.saturating_sub(2), reserved)
        } else {
            (
                (start / PAGE_TOKENS).saturating_sub(host.device_pages),
                reserved.min((start + rows).div_ceil(PAGE_TOKENS).saturating_sub(host.device_pages)),
            )
        };
        if end <= first {
            return Ok(());
        }
        let page = 2 * self.plane_page_bytes;
        let offset = layer as u64 * host.layer_bytes + first * page;
        // SAFETY: as `stage_in`: the arena outlives the copy, and no other copy writes these pages meanwhile.
        unsafe {
            kernels.copy_device_to_host_weights(
                &host.arena,
                offset as usize,
                host.region.offset(first * page),
                ((end - first) * page) as usize,
            )
        }?;
        Ok(())
    }
}

/// Publishes one width and one reservation for all layers only after their table uploads have queued.
fn publish_reservation<S: Clone>(
    store: &mut Arc<S>,
    slots: &mut u64,
    reserved: &mut u64,
    next_slots: u64,
    next_pages: u64,
    grow: impl FnOnce(&mut S) -> Result<(), KvError>,
) -> Result<(), KvError> {
    let mut candidate = (**store).clone();
    grow(&mut candidate)?;
    *store = Arc::new(candidate);
    *slots = next_slots;
    *reserved = next_pages * PAGE_TOKENS;
    Ok(())
}

fn value_table_address(key: DevicePtr, slots: u64) -> DevicePtr {
    key.offset(slots * 8)
}

fn write_tables(entries: &mut [u8], slots: u64, pages: u64, plane: u64, mut address: impl FnMut(u64) -> DevicePtr) {
    entries.fill(0);
    for page in 0..pages {
        let key = address(page);
        write_entry(entries, page, key.get());
        write_entry(entries, slots + page, key.offset(plane).get());
    }
}

fn write_entry(entries: &mut [u8], index: u64, address: u64) {
    let at = (index * 8) as usize;
    entries[at..at + 8].copy_from_slice(&address.to_ne_bytes());
}

#[cfg(test)]
#[path = "../../tests/unit/state/kv.rs"]
mod tests;
