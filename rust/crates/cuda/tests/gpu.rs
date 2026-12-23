//! Tests that run on a GPU. They are `#[ignore]`d and run locally in a memory-capped scope:
//! `systemd-run --user --scope -p MemoryMax=8G cargo test -p euhedral-inference-cuda -- --ignored`.
//!
//! The library comes from the `euhedral.cuda.library` property (`EUHEDRAL_TEST_CUDA_LIBRARY` in the environment, in `~/.config/euhedral/test.properties`, or
//! `gradle.properties`); a test skips with a message when it is absent.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, waiting calls: a test copies synchronously to check results"
)]
#![allow(
    clippy::disallowed_types,
    reason = "a test lock keeps the tests that count device buffers apart"
)]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use euhedral_graph::LaneId;
use euhedral_inference_cuda::lanes::{LaneTable, open_device, open_lane_set};
use euhedral_inference_cuda::launch::images::KernelImages;
use euhedral_inference_cuda::launch::load::{KernelSources, load};
use euhedral_inference_cuda::{CudaLibrary, DeviceBuffer, HostWeightsArena, PinnedBuffer, PinnedPool, ProcessMemory};

/// Held by each test that allocates device buffers: `DeviceBuffer::live_bytes` counts the whole process, so no other test
/// of this binary may allocate or free one while a test reads it.
static DEVICE_BUFFERS: Mutex<()> = Mutex::new(());

/// The sources beside the library, with the prebuilt kernel images the build provides (`euhedral.kernel.images`) when
/// it does: a test that is not about compiling loads them instead.
fn sources(library: &CudaLibrary) -> KernelSources {
    let sources = KernelSources::beside(library).expect("the product directory");
    match test_support::test_setting("euhedral.kernel.images") {
        Some(manifest) => sources.with_images(KernelImages::read(Path::new(&manifest)).expect("the kernel images")),
        None => sources,
    }
}

fn exclusive_device_buffers() -> MutexGuard<'static, ()> {
    DEVICE_BUFFERS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The loaded library. The tests run in parallel on one device.
fn library() -> Option<Arc<CudaLibrary>> {
    let path = test_support::require_property("euhedral.cuda.library")?;
    Some(CudaLibrary::load(&PathBuf::from(path)).expect("the CUDA library loads"))
}

fn download(buffer: &DeviceBuffer) -> Vec<u8> {
    let mut host = vec![0u8; buffer.bytes()];
    buffer.copy_to_host(0, &mut host).expect("download");
    host
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn alloc_copy_roundtrip() {
    let Some(library) = library() else { return };
    let _only = exclusive_device_buffers();
    let device = library.device();
    assert!(device.sm_count > 0, "{device}");
    assert!(device.compute_capability.0 >= 5, "{device}");
    assert!(library.free_bytes().expect("free bytes") <= device.total_bytes);

    let pattern: Vec<u8> = (0..1 << 20).map(|index| (index * 31 % 251) as u8).collect();
    let buffer = DeviceBuffer::alloc(&library, pattern.len()).expect("device allocation");
    buffer.copy_from_host(0, &pattern).expect("upload");
    assert_eq!(download(&buffer), pattern);

    let second = DeviceBuffer::alloc(&library, 4096).expect("second allocation");
    assert!(second.generation() > buffer.generation(), "serials only grow");
    assert!(
        buffer.copy_from_host(buffer.bytes() - 1, &[1, 2]).is_err(),
        "a copy past the end is refused"
    );

    let mut pinned = PinnedBuffer::alloc(&library, 4096).expect("pinned allocation");
    pinned.as_mut_slice().fill(7);
    second.copy_from_host(0, pinned.as_slice()).expect("upload from pinned");
    assert!(download(&second).iter().all(|&byte| byte == 7));

    let mut arena = HostWeightsArena::alloc(&library, 3 << 20).expect("host weights arena");
    arena.as_mut_slice()[..4].copy_from_slice(&[1, 2, 3, 4]);
    assert_eq!(arena.as_ptr() as usize % (2 << 20), 0, "2 MiB aligned");
    // SAFETY: no kernel reads the arena.
    assert_ne!(unsafe { arena.device_address() }.expect("mapped").get(), 0);
}

#[test]
#[ignore = "needs a GPU, the native library and NVRTC"]
fn live_bytes_follow_this_process_buffers_from_allocation_to_free() {
    const SIZE: usize = 4 << 20;
    let Some(library) = library() else { return };
    let _only = exclusive_device_buffers();
    let base = DeviceBuffer::live_bytes();

    let plain = DeviceBuffer::alloc(&library, SIZE).expect("device allocation");
    assert_eq!(
        DeviceBuffer::live_bytes(),
        base + SIZE as u64,
        "a plain allocation raises the count"
    );
    drop(plain);
    assert_eq!(DeviceBuffer::live_bytes(), base, "its drop lowers the count");

    let beyond = usize::try_from(library.device().total_bytes).expect("a size") * 2;
    assert!(
        DeviceBuffer::alloc(&library, beyond).is_err(),
        "an allocation beyond the device is refused"
    );
    assert_eq!(
        DeviceBuffer::live_bytes(),
        base,
        "a refused allocation leaves the count"
    );

    let gpu = open_device(&library).expect("the device opens through RustEE");
    let sources = sources(&library);
    let kernels = Arc::new(load(&gpu, &sources).expect("every module compiles and loads"));
    let lanes = open_lane_set(&gpu, 1, 8, 1, 4).expect("the lanes open").lanes;
    let queue = Arc::clone(lanes.pool.lane(LaneId(0)).expect("lane 0"));
    let table = LaneTable::new(lanes.pool, kernels, Arc::clone(&library)).expect("distinct queues");
    let (ordered, _) = table
        .submit_ops(&queue, false, |ops| ops.alloc_async(SIZE))
        .expect("the lane takes the allocation");
    assert_eq!(
        DeviceBuffer::live_bytes(),
        base + SIZE as u64,
        "a stream-ordered allocation raises the count"
    );
    table
        .submit_ops(&queue, false, |ops| ops.free_async(ordered))
        .expect("the lane takes the free");
    library.synchronize().expect("the lane's work ends");
    assert_eq!(
        DeviceBuffer::live_bytes(),
        base,
        "the stream-ordered free returns the count to where it was"
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the driver's NVML"]
fn process_memory_follows_this_process_allocations_from_allocation_to_free() {
    const SIZE: usize = 64 << 20;
    let Some(library) = library() else { return };
    let _only = exclusive_device_buffers();
    let memory = ProcessMemory::open().expect("NVML opens");
    let plain = DeviceBuffer::alloc(&library, SIZE).expect("device allocation");
    let held = memory
        .device_bytes()
        .expect("this process is listed once it has a context");
    assert!(held >= SIZE as u64, "the process holds its buffer: {held} bytes");

    let second = DeviceBuffer::alloc(&library, SIZE).expect("device allocation");
    let raised = memory.device_bytes().expect("listed");
    assert!(
        raised >= held + SIZE as u64,
        "a second buffer raises the process's bytes by its size: {held} to {raised}"
    );
    drop(second);
    let lowered = memory.device_bytes().expect("listed");
    assert!(
        lowered + SIZE as u64 <= raised,
        "freeing it lowers them by its size: {raised} to {lowered}"
    );
    drop(plain);
}

#[test]
#[ignore = "needs a GPU and the native library"]
#[cfg(feature = "test-oracles")]
fn exact_numerics_switch_returns_the_previous_selection() {
    let Some(library) = library() else { return };
    assert!(!library.exact_numerics_for_tests(true), "relaxed is the default");
    assert!(library.exact_numerics_for_tests(false));
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn pinned_pool_reuses_released_buffers_even_past_its_limit() {
    let Some(library) = library() else { return };
    let pool = PinnedPool::new(&library, 1 << 20);
    let first = pool.acquire(10_000).expect("a pooled buffer");
    assert_eq!(first.len(), 10_000);
    assert_eq!(first.buffer().len(), 16384, "the size class");
    let address = first.buffer().as_ptr();
    drop(first);
    assert_eq!(pool.held_bytes(), 16384);
    let second = pool.acquire(12_000).expect("the same class");
    assert_eq!(second.buffer().as_ptr(), address, "a released buffer is reused");
    assert_eq!(pool.held_bytes(), 0);
    drop(second);
    assert_eq!(pool.overflows(), 0, "the pool held less than its limit");

    // Past the limit: the buffers stay in their classes and are reused; only trim frees them.
    let tight_over = PinnedPool::new(&library, 8192);
    let (a, b) = (
        tight_over.acquire(5000).expect("a"),
        tight_over.acquire(5000).expect("b"),
    );
    let addresses_over = [a.buffer().as_ptr(), b.buffer().as_ptr()];
    drop((a, b));
    assert_eq!(tight_over.over_limit_bytes(), 8192);
    assert_eq!(
        tight_over.overflows(),
        1,
        "the second new buffer left the pool over its limit"
    );
    let (c, d) = (
        tight_over.acquire(5000).expect("c"),
        tight_over.acquire(5000).expect("d"),
    );
    let mut reused = [c.buffer().as_ptr(), d.buffer().as_ptr()];
    reused.sort();
    let mut expected = addresses_over;
    expected.sort();
    assert_eq!(
        reused, expected,
        "buffers released past the limit are reused by the next acquires"
    );
    drop((c, d));
    assert_eq!(
        tight_over.overflows(),
        1,
        "releasing reused buffers over the limit counts nothing"
    );
    assert_eq!(tight_over.trim(), 1, "trim frees down to the limit");
    assert_eq!(tight_over.held_bytes(), 8192);
}
