//! This process's own device memory, as the driver accounts it through NVML.

use std::ffi::{c_int, c_uint, c_ulonglong, c_void};
use std::fmt;

use libloading::Library;

use crate::error::CudaError;

#[cfg(not(windows))]
const NVML: &str = "libnvidia-ml.so.1";
#[cfg(windows)]
const NVML: &str = "nvml.dll";

/// `NVML_ERROR_INSUFFICIENT_SIZE`: the list holds more processes than the buffer.
const INSUFFICIENT_SIZE: c_int = 7;

/// `NVML_VALUE_NOT_AVAILABLE`: the driver does not report the process's memory.
const NOT_AVAILABLE: c_ulonglong = c_ulonglong::MAX;

/// Reads of the process list that grew between the size query and the fill, before the read is refused.
const ATTEMPTS: usize = 4;

/// Entries the buffer holds beyond the count the driver last reported, for processes that start between two reads.
const SLACK: usize = 16;

/// `nvmlProcessInfo_v2_t`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ProcessInfo {
    pid: c_uint,
    used_gpu_memory: c_ulonglong,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

type Init = unsafe extern "C" fn() -> c_int;
type Shutdown = unsafe extern "C" fn() -> c_int;
type DeviceCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
type DeviceHandle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
type Processes = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcessInfo) -> c_int;

/// What this process holds on the card, read from the driver: its context, loaded modules, the driver's local memory
/// for launches, memory pools, graph memory and library workspaces as well as its device buffers. Memory of other
/// processes on a shared card never moves it, which `CudaLibrary::free_bytes` (device-wide) cannot promise.
///
/// The driver lists a process by the pid of the reader's own pid namespace, so inside a container the reader finds
/// itself by `std::process::id()`. Thread-safe.
pub struct ProcessMemory {
    // Keeps the entry points below loaded.
    _library: Library,
    shutdown: Shutdown,
    device_count: DeviceCount,
    device_handle: DeviceHandle,
    processes: Processes,
}

impl fmt::Debug for ProcessMemory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("ProcessMemory").finish_non_exhaustive()
    }
}

impl ProcessMemory {
    /// Opens NVML. Fails when the platform has no NVML, the driver's NVML library is not loadable (in a container it
    /// belongs beside the driver's other libraries), or it lacks an entry point the reads need.
    pub fn open() -> Result<Self, CudaError> {
        // SAFETY: loading a shared library runs its initializers; this is the NVIDIA driver's own NVML library, whose
        // initializers do not depend on this process's state.
        let library = unsafe { Library::new(NVML) }.map_err(|source| CudaError::Load {
            path: NVML.into(),
            source,
        })?;
        let init: Init = symbol(&library, "nvmlInit_v2")?;
        let shutdown = symbol(&library, "nvmlShutdown")?;
        let device_count = symbol(&library, "nvmlDeviceGetCount_v2")?;
        let device_handle = symbol(&library, "nvmlDeviceGetHandleByIndex_v2")?;
        let processes = symbol(&library, "nvmlDeviceGetComputeRunningProcesses_v3")?;
        // SAFETY: the entry point takes no arguments.
        status("nvmlInit_v2", unsafe { init() })?;
        Ok(Self {
            _library: library,
            shutdown,
            device_count,
            device_handle,
            processes,
        })
    }

    /// The bytes this process holds on the card now, summed over every device that lists it. Fails when no device
    /// lists the process (it has no context, or the driver shows it under another pid) and when the driver does not
    /// report its memory, never as zero.
    pub fn device_bytes(&self) -> Result<u64, CudaError> {
        let pid = std::process::id();
        let mut count: c_uint = 0;
        // SAFETY: the pointer refers to a live local.
        status("nvmlDeviceGetCount_v2", unsafe { (self.device_count)(&mut count) })?;
        let mut total = 0u64;
        let mut listed = false;
        for index in 0..count {
            let mut handle: *mut c_void = std::ptr::null_mut();
            // SAFETY: the pointer refers to a live local.
            status("nvmlDeviceGetHandleByIndex_v2", unsafe {
                (self.device_handle)(index, &mut handle)
            })?;
            for entry in self.list(handle)? {
                if entry.pid != pid {
                    continue;
                }
                if entry.used_gpu_memory == NOT_AVAILABLE {
                    return Err(CudaError::ProcessMemoryUnavailable { pid });
                }
                listed = true;
                total = total.saturating_add(entry.used_gpu_memory);
            }
        }
        if !listed {
            return Err(CudaError::ProcessNotListed { pid });
        }
        Ok(total)
    }

    fn list(&self, handle: *mut c_void) -> Result<Vec<ProcessInfo>, CudaError> {
        let mut entries = vec![ProcessInfo::default(); SLACK];
        for _ in 0..ATTEMPTS {
            let mut count = c_uint::try_from(entries.len()).unwrap_or(c_uint::MAX);
            // SAFETY: `entries` holds `count` initialized records, and the driver writes at most that many.
            let code = unsafe { (self.processes)(handle, &mut count, entries.as_mut_ptr()) };
            let listed = usize::try_from(count).unwrap_or(usize::MAX);
            if code == INSUFFICIENT_SIZE {
                entries.resize(listed.saturating_add(SLACK), ProcessInfo::default());
                continue;
            }
            status("nvmlDeviceGetComputeRunningProcesses_v3", code)?;
            entries.truncate(listed);
            return Ok(entries);
        }
        Err(CudaError::Library {
            call: "nvmlDeviceGetComputeRunningProcesses_v3",
            status: INSUFFICIENT_SIZE,
        })
    }
}

impl Drop for ProcessMemory {
    fn drop(&mut self) {
        // SAFETY: the entry point takes no arguments, and `library` stays loaded until the fields drop after this
        // call. A failed shutdown leaves nothing to undo.
        let _ = unsafe { (self.shutdown)() };
    }
}

fn symbol<T: Copy>(library: &Library, name: &'static str) -> Result<T, CudaError> {
    // SAFETY: `T` is the function pointer type of the entry point in NVML's header, and the pointer is used only
    // while the library, which the caller keeps, stays loaded.
    let symbol = unsafe { library.get::<T>(name.as_bytes()) };
    symbol
        .map(|symbol| *symbol)
        .map_err(|_| CudaError::Argument(format!("NVML has no entry point {name}")))
}

/// `Ok` for status 0, else the failed call.
fn status(call: &'static str, status: c_int) -> Result<(), CudaError> {
    if status == 0 {
        Ok(())
    } else {
        Err(CudaError::Library { call, status })
    }
}
