//! RustEE lanes and the kernels loaded on them, for the device tests that run stages the way the runtime does.

#![allow(dead_code, reason = "each test file uses some of these helpers")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper: a failed unwrap is the failure"
)]

use std::num::NonZeroUsize;
use std::sync::Arc;

use crate::common::kernel_images;
use test_host::host_settings;

use euhedral_gpu::cuda::{CudaGpu, CudaQueue};
use euhedral_gpu::{StreamOptions, open_shared_lanes};
use euhedral_graph::{Clock, DEFAULT_RETRY_BACKSTOP, GraphRuntime, LaneId, LanePool, RetryCounts};
use euhedral_inference_cuda::lanes::{open_device, open_lane_set};
use euhedral_inference_cuda::launch::load::load;
use euhedral_inference_cuda::{CudaLibrary, DeviceBuffer, DevicePtr, PinnedBuffer};
use euhedral_inference_engine::runtime::GraphSeat;
use euhedral_inference_engine::stages::LaneTable;
use euhedral_inference_model::kernels::kernel_sources;
use euhedral_inference_runtime::HostRuntime;
use euhedral_inference_settings::{ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

/// A host runtime whose lattice runs the frames of the graphs a test builds, and whose dead letters drop theirs.
pub fn host() -> Arc<HostRuntime> {
    let settings = host_settings();
    Arc::new(
        HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _reason| drop(frame))
            .expect("the host starts"),
    )
}

/// The lanes of a test: `compute` lanes with ids from 0, then the owner's lane, which graphs are not
/// homed on, and the kernels loaded on the device.
pub struct Typed {
    pub gpu: Arc<CudaGpu>,
    pub table: LaneTable,
    /// The lanes as queues, for the graph runtime.
    pub queues: Arc<LanePool>,
    pub library: Arc<CudaLibrary>,
}

impl Typed {
    /// Opens the device `library` bound, loads the kernels and opens the lanes, each with `ring` markers.
    pub fn open(library: &Arc<CudaLibrary>, compute: usize, ring: usize) -> Typed {
        Typed::open_in(library, compute, ring, &Settings::with_model(ModelSettings::default()))
    }

    /// As `open`, with the kernels loaded under `settings`.
    pub fn open_in(library: &Arc<CudaLibrary>, compute: usize, ring: usize, settings: &Settings) -> Typed {
        let gpu = open_device(library).expect("the device opens through RustEE");
        let sources = kernel_sources(library, settings, kernel_images()).expect("kernel sources");
        let kernels = Arc::new(load(&gpu, &sources).expect("the kernels load"));
        let set = open_lane_set(&gpu, compute, ring, 1, 4).expect("the lanes open").lanes;
        Typed {
            table: LaneTable::new(set.pool, kernels, Arc::clone(library)).expect("the lanes are distinct queues"),
            queues: set.queues,
            gpu,
            library: Arc::clone(library),
        }
    }

    /// Opens `total` lanes of `ring` markers each, none reserved, with ids from 0: for a test that picks each lane's use.
    pub fn plain(library: &Arc<CudaLibrary>, total: usize, ring: usize) -> Typed {
        Typed::plain_in(library, total, ring, &Settings::with_model(ModelSettings::default()))
    }

    /// As `plain`, with the kernels loaded under `settings`.
    pub fn plain_in(library: &Arc<CudaLibrary>, total: usize, ring: usize, settings: &Settings) -> Typed {
        let gpu = open_device(library).expect("the device opens through RustEE");
        let sources = kernel_sources(library, settings, kernel_images()).expect("kernel sources");
        let kernels = Arc::new(load(&gpu, &sources).expect("the kernels load"));
        let options = StreamOptions {
            markers: ring as u32,
            spans: 0,
            ..StreamOptions::default()
        };
        let specs: Vec<(&str, StreamOptions)> = (0..total).map(|_| ("test", options)).collect();
        let shared = open_shared_lanes(&gpu, &specs).expect("the lanes open");
        Typed {
            table: LaneTable::new(shared.pool, kernels, Arc::clone(library)).expect("the lanes are distinct queues"),
            queues: shared.queues,
            gpu,
            library: Arc::clone(library),
        }
    }

    /// What a graph on these lanes shares: the lanes, a wall clock and the retry counts.
    pub fn runtime(&self) -> GraphRuntime {
        GraphRuntime {
            lanes: Arc::clone(&self.queues),
            clock: Clock::wall(),
            retries: Arc::new(RetryCounts::default()),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        }
    }

    /// Where the graphs of an executor run: these lanes, on the lattice of `host`, one partition, a healthy device.
    pub fn seat(&self, host: &HostRuntime) -> GraphSeat {
        GraphSeat::over(self.runtime(), Arc::clone(host.lattice()), NonZeroUsize::MIN, || false)
    }

    /// The lane `id`.
    pub fn lane(&self, id: u16) -> &Arc<CudaQueue> {
        self.table.get(LaneId(id)).expect("the lane exists")
    }

    /// Waits for all the work queued on the device.
    pub fn sync(&self) {
        self.library.synchronize().unwrap();
    }
}

impl Typed {
    /// `bytes` bytes at `ptr`, read back on lane 0 and waited for.
    pub fn download(&self, ptr: DevicePtr, bytes: usize) -> Vec<u8> {
        readback(&self.table, self.lane(0), ptr, bytes)
    }
}

/// Writes a buffer range on the test lane and keeps the pinned bytes alive through the host wait.
pub fn upload_to(table: &LaneTable, lane: &CudaQueue, buffer: &DeviceBuffer, offset: usize, bytes: &[u8]) {
    let destination = buffer_range(buffer, offset, bytes.len());
    let mut pinned = PinnedBuffer::alloc(table.library(), bytes.len().max(1)).unwrap();
    pinned.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
    let submitted = table.submit_ops(lane, false, |ops| {
        // SAFETY: the buffer range is valid and the upload source stays live and immutable through the host wait.
        unsafe { ops.copy_upload_to_device(destination, &pinned, 0, bytes.len()) }
    });
    table.library().synchronize().unwrap();
    submitted.unwrap();
}

/// Reads a buffer range on the test lane after its previous submissions.
pub fn download_from(
    table: &LaneTable,
    lane: &CudaQueue,
    buffer: &DeviceBuffer,
    offset: usize,
    bytes: usize,
) -> Vec<u8> {
    readback(table, lane, buffer_range(buffer, offset, bytes), bytes)
}

fn buffer_range(buffer: &DeviceBuffer, offset: usize, bytes: usize) -> DevicePtr {
    assert!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes()));
    buffer.ptr().offset(offset as u64)
}

fn readback(table: &LaneTable, lane: &CudaQueue, source: DevicePtr, bytes: usize) -> Vec<u8> {
    let mut pinned = PinnedBuffer::alloc(table.library(), bytes.max(1)).unwrap();
    let submitted = table.submit_ops(lane, false, |ops| {
        // SAFETY: the caller keeps the device allocation live, and the host waits before reading or dropping pinned.
        unsafe { ops.copy_device_to_readback(&mut pinned, 0, source, bytes) }
    });
    table.library().synchronize().unwrap();
    submitted.unwrap();
    pinned.as_slice()[..bytes].to_vec()
}
