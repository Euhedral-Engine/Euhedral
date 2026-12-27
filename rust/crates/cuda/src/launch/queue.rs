//! Enqueueing a planned launch on a RustEE lane.
//!
//! [`enqueue`] takes the catalog's [`Launch`] (kernel, geometry, shared bytes and arguments as sized words) and the
//! [`KernelTable`] that [`load`](super::load::load) made, converts the words into RustEE's argument buffer and launches
//! on whatever [`LaneEnqueue`] it is given: the handle a lane's `submit` lends, a recording's, a shared lane's. Each
//! thread keeps one argument buffer and rewrites it in place, so after a thread's first launch nothing allocates.

use std::cell::RefCell;
use std::iter::repeat_n;

use euhedral_gpu::cuda::CudaKernel;
use euhedral_gpu::{
    Args, Dim3, GpuError, Interleave, Kernel, L2Promotion, LaneEnqueue, Launch as Geometry, MAX_ALIGN, MAX_RANK,
    MapDataType, OobFill, Swizzle, TensorMap, TiledMap,
};
use thiserror::Error;

use crate::launch::catalog::{
    Launch, MAX_ARGUMENTS, MAX_TENSOR_MAPS, TENSOR_MAP_BYTES, TensorMapPlan, TensorMapSwizzle,
};
use crate::launch::load::{KernelTable, Slot, TensorMapCache, Unavailable};

thread_local! {
    /// The calling thread's argument buffer, rewritten for each launch.
    static ARGUMENTS: RefCell<Args> = RefCell::new(Args::new());
}

/// Why a planned launch was not enqueued.
#[derive(Debug, Error)]
pub enum EnqueueError {
    /// The kernel cannot be launched on this device.
    #[error("{name} is unavailable: {reason}")]
    Unavailable { name: &'static str, reason: Unavailable },
    #[error("{name} is launched with {count} arguments, the most is {MAX_ARGUMENTS}")]
    TooManyArguments { name: &'static str, count: usize },
    #[error("{name} is launched with {count} tensor maps, the most is {MAX_TENSOR_MAPS}")]
    TooManyTensorMaps { name: &'static str, count: usize },
    #[error("{name} is launched with an empty grid or block")]
    EmptyGeometry { name: &'static str },
    /// A word of a size other than 4 or 8 bytes.
    #[error("{name} argument {index} is {size} bytes wide, a word is 4 or 8")]
    WordSize { name: &'static str, index: usize, size: u8 },
    /// The driver reports no parameter sizes for the kernel, so the plan's arguments cannot be checked against it.
    #[error("{name}: the driver reports no parameter sizes to check the arguments against")]
    NoParameterSizes { name: &'static str },
    /// The plan's argument sizes (a tensor map is 128 bytes) differ from the kernel's parameters.
    #[error("{name} takes parameters of sizes {driver:?}, the plan passes {planned:?}")]
    ParameterSizes {
        name: &'static str,
        planned: Vec<u8>,
        driver: Vec<u32>,
    },
    /// RustEE refused the launch (arguments that do not fit the kernel's parameters, a poisoned device, a driver error).
    #[error("{name}: {source}")]
    Gpu {
        name: &'static str,
        #[source]
        source: GpuError,
    },
}

/// Enqueues `launch` on `queue`.
///
/// # Safety
/// The arguments are the kernel's, and every device address among them is valid for the kernel's accesses until the work
/// retires (the contract of [`LaneEnqueue::launch`]).
pub unsafe fn enqueue<Q>(queue: &mut Q, table: &KernelTable, launch: &Launch) -> Result<(), EnqueueError>
where
    Q: LaneEnqueue<Kernel = CudaKernel>,
{
    // SAFETY: the caller's contract.
    unsafe { enqueue_overlapping(queue, table, launch, launch.programmatic) }
}

/// Enqueues `launch` on `queue`, as a programmatic dependent launch only when `programmatic` says so: a submission
/// that does not overlap its launches passes false for kernels the catalog marks.
///
/// # Safety
/// As [`enqueue`].
pub unsafe fn enqueue_overlapping<Q>(
    queue: &mut Q,
    table: &KernelTable,
    launch: &Launch,
    programmatic: bool,
) -> Result<(), EnqueueError>
where
    Q: LaneEnqueue<Kernel = CudaKernel>,
{
    // SAFETY: the caller's contract.
    unsafe { enqueue_with_kernel(queue, table, launch, programmatic, None) }
}

/// Enqueues with an optional binary-compatible kernel from the same module.
pub(super) unsafe fn enqueue_with_kernel<Q>(
    queue: &mut Q,
    table: &KernelTable,
    launch: &Launch,
    programmatic: bool,
    selected: Option<&CudaKernel>,
) -> Result<(), EnqueueError>
where
    Q: LaneEnqueue<Kernel = CudaKernel>,
{
    let name = launch.kernel.name();
    let resolved = match table.get(launch.kernel) {
        Slot::Ready(resolved) => resolved,
        Slot::Unavailable(reason) => {
            return Err(EnqueueError::Unavailable {
                name,
                reason: reason.clone(),
            });
        }
    };
    if launch.args.count() > MAX_ARGUMENTS {
        return Err(EnqueueError::TooManyArguments {
            name,
            count: launch.args.count(),
        });
    }
    if launch.grid.contains(&0) || launch.block.contains(&0) {
        return Err(EnqueueError::EmptyGeometry { name });
    }
    if launch.args.map_count() > MAX_TENSOR_MAPS {
        return Err(EnqueueError::TooManyTensorMaps {
            name,
            count: launch.args.map_count(),
        });
    }
    let kernel = selected.unwrap_or_else(|| resolved.kernel());
    check_parameter_sizes(
        name,
        launch.args.map_count(),
        launch.args.sizes(),
        kernel.parameter_sizes(),
    )?;
    let geometry = Geometry {
        programmatic,
        ..geometry(launch)
    };
    ARGUMENTS.with_borrow_mut(|arguments| {
        fill_cached(arguments, launch, table.tensor_maps(), |plan| {
            resolved.tensor_map(&tiled_map(plan))
        })?;
        // SAFETY: the caller's contract; the arguments were checked against the kernel's parameter sizes above.
        unsafe { queue.launch(kernel, geometry, arguments) }.map_err(|source| EnqueueError::Gpu { name, source })
    })
}

/// The launch's geometry; every launch the catalog marks is programmatic (it may overlap its predecessor's tail).
fn geometry(launch: &Launch) -> Geometry {
    Geometry {
        grid: dim(launch.grid),
        block: dim(launch.block),
        shared_bytes: launch.shared_bytes,
        programmatic: launch.programmatic,
    }
}

/// Empties `arguments` with the bytes the launch will occupy set to zero, in the storage it already has.
///
/// Argument equality compares the bytes between arguments as well, and a reused buffer keeps the previous launch's
/// there. Writing zero words over the extent the launch can reach and forgetting them again leaves the gaps
/// deterministic; nothing allocates once the storage has held as much.
fn zero_gaps(arguments: &mut Args, launch: &Launch) {
    let words = launch.args.words().len();
    let maps = launch.args.maps().count();
    let reach = words * 2 * size_of::<u64>() + maps * (usize::from(TENSOR_MAP_BYTES) + 2 * MAX_ALIGN);
    arguments.clear();
    for _ in 0..reach.div_ceil(size_of::<u64>()) {
        arguments.push(0u64);
    }
    arguments.clear();
}

/// [`fill_arguments`] with each map taken from `maps` and encoded by `encode` only when the thread has not seen it.
fn fill_cached(
    arguments: &mut Args,
    launch: &Launch,
    maps: &TensorMapCache,
    mut encode: impl FnMut(&TensorMapPlan) -> Result<TensorMap, GpuError>,
) -> Result<(), EnqueueError> {
    fill_arguments(arguments, launch, |map| maps.get_or_encode(map, &mut encode))
}

/// Rewrites `arguments` as the launch's: the tensor maps first (the kernel's leading parameters, each from
/// `encode`, which the queue backs with the table's cache of encoded maps), then the words.
fn fill_arguments(
    arguments: &mut Args,
    launch: &Launch,
    mut encode: impl FnMut(&TensorMapPlan) -> Result<TensorMap, GpuError>,
) -> Result<(), EnqueueError> {
    let name = launch.kernel.name();
    zero_gaps(arguments, launch);
    for map in launch.args.maps() {
        arguments.push(encode(map).map_err(|source| EnqueueError::Gpu { name, source })?);
    }
    for (index, (&word, &size)) in launch.args.words().iter().zip(launch.args.sizes()).enumerate() {
        match size {
            4 => arguments.push(word as u32),
            8 => arguments.push(word),
            size => return Err(EnqueueError::WordSize { name, index, size }),
        };
    }
    Ok(())
}

/// The description `cuTensorMapEncodeTiled` is given for a planned map: bytes, unit element strides, no interleave, 128-byte L2 promotion, no out-of-bounds fill.
pub(crate) fn tiled_map(plan: &TensorMapPlan) -> TiledMap {
    let mut dims = [1; MAX_RANK];
    let mut strides = [0; MAX_RANK - 1];
    let mut box_dims = [1; MAX_RANK];
    for (target, source) in dims.iter_mut().zip(plan.dims()) {
        *target = *source;
    }
    for (target, source) in strides.iter_mut().zip(plan.strides()) {
        *target = *source;
    }
    for (target, source) in box_dims.iter_mut().zip(plan.box_dims()) {
        *target = *source;
    }
    TiledMap {
        address: plan.address,
        data_type: MapDataType::U8,
        rank: plan.rank,
        dims,
        strides,
        box_dims,
        element_strides: [1; MAX_RANK],
        interleave: Interleave::None,
        swizzle: match plan.swizzle {
            TensorMapSwizzle::None => Swizzle::None,
            TensorMapSwizzle::B64 => Swizzle::B64,
        },
        l2_promotion: L2Promotion::B128,
        oob_fill: OobFill::Zero,
    }
}

fn dim(extent: [u32; 3]) -> Dim3 {
    Dim3::new(extent[0], extent[1], extent[2])
}

/// Refuses a plan whose argument sizes (`maps` tensor maps of 128 bytes, then the words) are not the sizes of the
/// parameters the driver reports for the kernel, and a kernel for which the driver reports none.
fn check_parameter_sizes(
    name: &'static str,
    maps: usize,
    planned: &[u8],
    driver: Option<&[u32]>,
) -> Result<(), EnqueueError> {
    let driver = driver.ok_or(EnqueueError::NoParameterSizes { name })?;
    let sizes = || repeat_n(TENSOR_MAP_BYTES, maps).chain(planned.iter().copied());
    let same = sizes().count() == driver.len() && sizes().zip(driver).all(|(plan, &size)| u32::from(plan) == size);
    if same {
        Ok(())
    } else {
        Err(EnqueueError::ParameterSizes {
            name,
            planned: sizes().collect(),
            driver: driver.to_vec(),
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/launch/queue.rs"]
mod tests;
