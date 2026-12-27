//! [`KernelOps`] over a RustEE lane: each call is planned by its family's planner and the planned launches are enqueued,
//! in order, on the lane's enqueue handle.
//!
//! [`RusteeOps`] is what a stage launches through when the kernels run on RustEE: the handle a lane's `submit` lends, the
//! [`KernelTable`] that [`load`](super::load::load) made, and the [`Modes`] the native library keeps per thread
//! (row-exact, exact numerics). A planner's refusal is a status
//! ([`CudaError::Call`] with the library's code, so a caller that treats `ROUTE_UNAVAILABLE` as "take another route"
//! still can); a kernel the device lacks, or a launch RustEE refuses, is [`CudaError::Argument`] with the reason. Neither
//! falls back to the native library.
//!
//! Copies and the memset are the lane's own operations. A pitched 2D copy is RustEE's pitched copy on the lane (a single copy when both pitches equal the row).

use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

use euhedral_gpu::cuda::CudaKernel;
use euhedral_gpu::{Args, GpuError, LaneEnqueue, LaneStream, Launch as GpuLaunch, RawStream};
use euhedral_graph::Marker;

use crate::error::{CudaError, check};
use crate::launch::attention::{
    AppendShape, CacheFormat, CausalShape, RopeShape, plan_causal_with, plan_kv_append, plan_qk_norm_rope,
};
use crate::launch::catalog::{Launch, linear_table, lookup};
use crate::launch::dflash::{
    AttentionShape, BlockQkShape, ContextKvShape, ConvShape, LinearShape, RmsNormShape as DflashRmsNormShape,
    SelectShape, SwigluShape as DflashSwigluShape, TopkShape, plan_attention, plan_block_qk, plan_context_kv,
    plan_conv, plan_linear as plan_dflash_linear, plan_rms_norm as plan_dflash_rms_norm, plan_select,
    plan_swiglu as plan_dflash_swiglu, plan_topk,
};
use crate::launch::elementwise::{
    ArgmaxShape, ResidualAddShape, ResidualRmsNormShape, RmsNormShape, SelectedTokenShape, SwigluShape,
    check_zero_device_memory, plan_argmax, plan_argmax_logprob, plan_residual_add, plan_residual_rms_norm,
    plan_rms_norm_unit_offset_sliced, plan_selected_token, plan_swiglu,
};
use crate::launch::embedding::{EmbedShape, plan_embed_bf16, plan_embed_q3, plan_embed_q3_p2e2};
use crate::launch::flash_kernels::Qwen4Kernel;
use crate::launch::gdn::{
    ConvolutionShape, GatedRmsNormShape, ProjectControlShape, RecurrenceShape, plan_convolution, plan_gated_rms_norm,
    plan_project_control, plan_recurrence,
};
use crate::launch::load::KernelTable;
use crate::launch::nvfp4::{Nvfp4Operands, plan_linear, plan_native, plan_native_gate_up_swiglu};
use crate::launch::q3::{
    Bits, Q3Operands, plan_linear_q3, plan_linear_q45, plan_mx, plan_mx_gate_up_swiglu, plan_p2e2_decode,
    plan_p2e2_expand,
};
use crate::launch::queue::{EnqueueError, enqueue_overlapping, enqueue_with_kernel};
use crate::launch::table::{Geometry, plan_linear_launch, plan_qwen4_launch};
use crate::library::CudaLibrary;
use crate::memory::{DeviceBuffer, DevicePtr, HostWeightsArena, PinnedBuffer};
use crate::ops::{KernelOps, LaneOps, range_start};
use crate::sys::{
    EUHEDRAL_CUDA_FORMAT_MISMATCH as FORMAT_MISMATCH, EUHEDRAL_CUDA_INVALID_ARGUMENT as INVALID_ARGUMENT,
    EUHEDRAL_CUDA_ROUTE_UNAVAILABLE as ROUTE_UNAVAILABLE, EUHEDRAL_CUDA_SIZE_OVERFLOW as SIZE_OVERFLOW,
};
use crate::types::Dispatch;
use crate::types::{ChunkControl, ConvolutionRecord, Modes, Partials, PlanError, RecurrenceRecord};

/// The error of a planner's refusal: the call it refused and the library's status for it.
fn refused(call: &'static str, error: PlanError) -> CudaError {
    let status = match error {
        PlanError::InvalidArgument => INVALID_ARGUMENT,
        PlanError::SizeOverflow => SIZE_OVERFLOW,
        PlanError::FormatMismatch => FORMAT_MISMATCH,
        PlanError::RouteUnavailable => ROUTE_UNAVAILABLE,
    };
    CudaError::Call { call, status }
}

/// What a refused host range names.
const PINNED: &str = "pinned buffer";
const ARENA: &str = "host arena";

fn rejected(call: &'static str) -> CudaError {
    CudaError::Call {
        call,
        status: INVALID_ARGUMENT,
    }
}

/// The error of a launch that was planned and not enqueued.
fn not_enqueued(error: &EnqueueError) -> CudaError {
    CudaError::Argument(error.to_string())
}

fn lane_error(call: &'static str, error: &GpuError) -> CudaError {
    CudaError::Argument(format!("{call}: {error}"))
}

/// What a stage launches through when the kernels run on a RustEE lane.
pub struct RusteeOps<'a, Q> {
    queue: &'a mut Q,
    table: &'a KernelTable,
    modes: Modes,
    /// Whether the launches the catalog marks may overlap their predecessors (programmatic dependent launch).
    pdl: bool,
    began_row_exact: bool,
    resident_decode: bool,
    /// The C library and the lane's value-0 marker, for the allocations the owner makes on this lane
    /// ([`RusteeOps::on_lane`]).
    lane: Option<(&'a Arc<CudaLibrary>, Marker)>,
}

impl<Q> fmt::Debug for RusteeOps<'_, Q> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RusteeOps")
            .field("modes", &self.modes)
            .field("began_row_exact", &self.began_row_exact)
            .finish_non_exhaustive()
    }
}

impl<'a, Q> RusteeOps<'a, Q>
where
    Q: LaneEnqueue<Kernel = CudaKernel>,
{
    /// Launches on `queue` the kernels of `table`, in `modes`. The quantum's row-exactness is `modes.row_exact` as it is
    /// now: [`KernelOps::row_exact`] keeps answering it after [`KernelOps::set_row_exact`] selects around part of a stage.
    pub fn new(queue: &'a mut Q, table: &'a KernelTable, modes: Modes) -> Self {
        Self {
            queue,
            table,
            modes,
            pdl: true,
            began_row_exact: modes.row_exact,
            resident_decode: false,
            lane: None,
        }
    }

    /// The same, for work that also allocates and frees in stream order ([`LaneOps`]): `library` is the C library whose
    /// stream-ordered allocator is used on the lane's stream, and `home` the lane's marker of value 0.
    #[must_use]
    pub fn on_lane(mut self, library: &'a Arc<CudaLibrary>, home: Marker) -> Self {
        self.lane = Some((library, home));
        self
    }

    /// Sets whether the launches the catalog marks overlap their predecessors (programmatic dependent launch): a
    /// kernel is launched so when it is registered for it and this is true, which it is until set. A quantum's
    /// [`SubmitMode`](crate::SubmitMode) says it.
    #[must_use]
    pub fn with_pdl(mut self, pdl: bool) -> Self {
        self.pdl = pdl;
        self
    }

    /// Enables optional kernels for an admitted ordinary resident decode quantum.
    #[must_use]
    pub fn with_resident_decode(mut self, resident_decode: bool) -> Self {
        self.resident_decode = resident_decode;
        self
    }

    /// The modes later launches are planned in.
    pub fn modes(&self) -> Modes {
        self.modes
    }

    /// Whether `launch` is enqueued as a programmatic dependent launch: the catalog marks it and the submission
    /// overlaps its launches.
    fn overlaps(&self, launch: &Launch) -> bool {
        launch.programmatic && self.pdl
    }

    /// Enqueues `launches` in order.
    fn enqueue_all(&mut self, launches: &[Launch]) -> Result<(), CudaError> {
        for launch in launches {
            // SAFETY: the contract of `KernelOps`, as for the native wrappers: the addresses a stage names stay valid
            // for the kernels' accesses until the lane's work has retired. The plan's argument sizes are checked
            // against the kernel's parameters by `enqueue`.
            unsafe { enqueue_overlapping(self.queue, self.table, launch, self.overlaps(launch)) }
                .map_err(|error| not_enqueued(&error))?;
        }
        Ok(())
    }

    /// Plans a call with `plan` and enqueues each launch as the planner produces it. A planner that refuses has
    /// produced nothing before it refuses, except in the row loops that refuse an unavailable kernel; the launches
    /// already enqueued stay queued, as with the native wrappers.
    fn planned(
        &mut self,
        call: &'static str,
        plan: impl FnOnce(&mut dyn FnMut(Launch)) -> Result<(), PlanError>,
    ) -> Result<(), CudaError> {
        self.planned_with_kernel(call, plan, |_| None)
    }

    fn planned_with_kernel(
        &mut self,
        call: &'static str,
        plan: impl FnOnce(&mut dyn FnMut(Launch)) -> Result<(), PlanError>,
        select: impl Fn(&Launch) -> Option<&'a CudaKernel>,
    ) -> Result<(), CudaError> {
        let (queue, table, pdl) = (&mut *self.queue, self.table, self.pdl);
        let mut failure = None;
        let planned = plan(&mut |launch| {
            if failure.is_none() {
                let programmatic = launch.programmatic && pdl;
                let kernel = select(&launch);
                // SAFETY: as in `enqueue_all`.
                let queued = unsafe { enqueue_with_kernel(queue, table, &launch, programmatic, kernel) };
                if let Err(error) = queued {
                    failure = Some(error);
                }
            }
        });
        if let Some(error) = failure {
            return Err(not_enqueued(&error));
        }
        planned.map_err(|error| refused(call, error))
    }

    /// Enqueues the copy of `bytes` bytes at `offset` of the `len` host bytes at `base` to the device, refused as the
    /// native upload is: a range outside the host bytes, nothing to copy, or no destination.
    ///
    /// # Safety
    /// `base` addresses `len` readable host bytes that stay alive and unmodified until the lane's work has retired.
    unsafe fn upload(
        &mut self,
        destination: DevicePtr,
        (base, len): (*mut u8, usize),
        offset: usize,
        bytes: usize,
        what: &str,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_copy_upload_to_device";
        let start = range_start(base, len, offset, bytes, what)?;
        if bytes == 0 || destination.is_null() {
            return Err(rejected(CALL));
        }
        // SAFETY: the range is inside the host bytes, which the caller's contract keeps.
        unsafe { self.queue.copy_to_device(destination.get(), start.cast_const(), bytes) }
            .map_err(|error| lane_error(CALL, &error))
    }

    /// Enqueues the copy of `bytes` device bytes to `offset` of the `len` host bytes at `base`, refused as the native
    /// readback is: a range outside the host bytes, nothing to copy, or no source.
    ///
    /// # Safety
    /// `base` addresses `len` writable host bytes that stay alive and unread until the lane's work has retired.
    unsafe fn download(
        &mut self,
        (base, len): (*mut u8, usize),
        offset: usize,
        source: DevicePtr,
        bytes: usize,
        what: &str,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_copy_device_to_readback";
        let start = range_start(base, len, offset, bytes, what)?;
        if bytes == 0 || source.is_null() {
            return Err(rejected(CALL));
        }
        // SAFETY: the range is inside the host bytes, which the caller's contract keeps.
        unsafe { self.queue.copy_to_host(start, source.get(), bytes) }.map_err(|error| lane_error(CALL, &error))
    }

    fn append(&mut self, call: &'static str, format: CacheFormat, shape: AppendShape) -> Result<(), CudaError> {
        self.planned(call, |sink| plan_kv_append(format, &shape, &mut |launch| sink(launch)))
    }

    fn causal(&mut self, call: &'static str, format: CacheFormat, shape: CausalShape) -> Result<(), CudaError> {
        let modes = self.modes;
        let Dispatch {
            fused_verify_from,
            sm_count,
            ..
        } = *self.table.dispatch();
        self.planned(call, |sink| {
            plan_causal_with(format, &shape, modes, &fused_verify_from, sm_count, &mut |launch| {
                sink(launch)
            })
        })
    }
}

impl<Q> KernelOps for RusteeOps<'_, Q>
where
    Q: LaneEnqueue<Kernel = CudaKernel>,
{
    fn copy_device_to_device(
        &mut self,
        destination: DevicePtr,
        source: DevicePtr,
        bytes: u64,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_copy_device_to_device";
        if bytes == 0 {
            return Ok(());
        }
        if destination.is_null() || source.is_null() {
            return Err(rejected(CALL));
        }
        let bytes = usize::try_from(bytes).map_err(|_| refused(CALL, PlanError::SizeOverflow))?;
        // SAFETY: the contract of `KernelOps`: both ranges stay allocated until the lane's work has retired.
        unsafe { self.queue.copy_on_device(destination.get(), source.get(), bytes) }
            .map_err(|error| lane_error(CALL, &error))
    }

    fn copy_device_to_device_2d(
        &mut self,
        destination: DevicePtr,
        destination_pitch: u64,
        source: DevicePtr,
        source_pitch: u64,
        row_bytes: u64,
        rows: u64,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_copy_device_to_device_2d";
        if row_bytes == 0 || rows == 0 {
            return Ok(());
        }
        if destination.is_null() || source.is_null() {
            return Err(rejected(CALL));
        }
        let size = |value: u64| usize::try_from(value).map_err(|_| refused(CALL, PlanError::SizeOverflow));
        let (destination_pitch, source_pitch) = (size(destination_pitch)?, size(source_pitch)?);
        let (row_bytes, rows) = (size(row_bytes)?, size(rows)?);
        // SAFETY: as in `copy_device_to_device`. The lane refuses a pitch below the row and a range that overflows.
        unsafe {
            self.queue.copy_pitched_on_device(
                destination.get(),
                destination_pitch,
                source.get(),
                source_pitch,
                row_bytes,
                rows,
            )
        }
        .map_err(|error| lane_error(CALL, &error))
    }

    fn zero_device_memory(&mut self, address: DevicePtr, bytes: u64) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_zero_device_memory";
        check_zero_device_memory(address, bytes).map_err(|error| refused(CALL, error))?;
        let bytes = usize::try_from(bytes).map_err(|_| refused(CALL, PlanError::SizeOverflow))?;
        // SAFETY: as in `copy_device_to_device`.
        unsafe { self.queue.memset(address.get(), 0, bytes) }.map_err(|error| lane_error(CALL, &error))
    }

    fn embed_q3(
        &mut self,
        token_ids: DevicePtr,
        embedding: DevicePtr,
        hidden: DevicePtr,
        token_count: u32,
        vocabulary_size: u32,
        hidden_size: u32,
        embedding_bytes: u64,
    ) -> Result<(), CudaError> {
        let shape = EmbedShape {
            token_ids,
            embedding,
            hidden,
            token_count,
            vocabulary_size,
            hidden_size,
            embedding_bytes,
        };
        self.planned("euhedral_cuda_embed_q3", |sink| {
            plan_embed_q3(&shape, &mut |launch| sink(launch))
        })
    }

    fn embed_bf16(
        &mut self,
        token_ids: DevicePtr,
        embedding: DevicePtr,
        hidden: DevicePtr,
        token_count: u32,
        vocabulary_size: u32,
        hidden_size: u32,
        embedding_bytes: u64,
    ) -> Result<(), CudaError> {
        let shape = EmbedShape {
            token_ids,
            embedding,
            hidden,
            token_count,
            vocabulary_size,
            hidden_size,
            embedding_bytes,
        };
        self.planned("euhedral_cuda_embed_bf16", |sink| {
            plan_embed_bf16(&shape, &mut |launch| sink(launch))
        })
    }

    fn embed_q3_p2e2(
        &mut self,
        token_ids: DevicePtr,
        embedding: DevicePtr,
        hidden: DevicePtr,
        token_count: u32,
        vocabulary_size: u32,
        hidden_size: u32,
        embedding_bytes: u64,
    ) -> Result<(), CudaError> {
        let shape = EmbedShape {
            token_ids,
            embedding,
            hidden,
            token_count,
            vocabulary_size,
            hidden_size,
            embedding_bytes,
        };
        self.planned("euhedral_cuda_embed_q3_p2e2", |sink| {
            plan_embed_q3_p2e2(&shape, &mut |launch| sink(launch))
        })
    }

    fn linear_launch(
        &mut self,
        kernel: i32,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        words: &[u64],
        sizes: &[u8],
    ) -> Result<(), CudaError> {
        let geometry = Geometry {
            grid,
            block,
            shared_bytes,
        };
        let target = self.table.architecture_target();
        self.planned("euhedral_cuda_linear_launch", |sink| {
            plan_linear_launch(kernel, geometry, words, sizes, target, &mut |launch| sink(launch))
        })
    }

    fn qwen4_launch(
        &mut self,
        kernel: i32,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        words: &[u64],
        sizes: &[u8],
    ) -> Result<(), CudaError> {
        let geometry = Geometry {
            grid,
            block,
            shared_bytes,
        };
        let target = self.table.architecture_target();
        let (kernel, geometry) = if kernel == Qwen4Kernel::LinearTcRows.index()
            && !self.modes.exact_numerics
            && !self.began_row_exact
            && let Some(shared) = shared_bf16_geometry(geometry, words, sizes)
            && self
                .table
                .resolved(crate::kernel!("euhedral_q4_linear_tc_rows_shared_bf16"))
                .is_some_and(super::load::Resolved::is_sm120)
        {
            (Qwen4Kernel::LinearTcRowsShared.index(), shared)
        } else {
            (kernel, geometry)
        };
        let (table, resident, modes, began_row_exact) =
            (self.table, self.resident_decode, self.modes, self.began_row_exact);
        self.planned_with_kernel(
            "euhedral_cuda_qwen4_launch",
            |sink| plan_qwen4_launch(kernel, geometry, words, sizes, target, &mut |launch| sink(launch)),
            |launch| {
                let slot = super::flash_ops::single_row_bf16_slot(launch, resident, modes, began_row_exact)?;
                table.single_row_bf16[slot].as_ref()
            },
        )
    }

    fn linear_nvfp4_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
        weights_bytes: u64,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_linear_nvfp4_bf16";
        let operands = Nvfp4Operands {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
            weights_byte_size: weights_bytes,
        };
        let plan = plan_linear(&operands, self.modes, self.table.dispatch().skinny_target_ctas())
            .map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn linear_nvfp4_native_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
        weights_bytes: u64,
        scratch_bytes: u64,
        single_term: bool,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_linear_nvfp4_native_bf16";
        let operands = Nvfp4Operands {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
            weights_byte_size: weights_bytes,
        };
        let plan = plan_native(
            &operands,
            scratch,
            scratch_bytes,
            self.table.dispatch().skinny_target_ctas(),
            self.modes,
            single_term,
        )
        .map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn linear_nvfp4_native_gate_up_swiglu_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
        weights_bytes: u64,
        scratch_bytes: u64,
        single_term: bool,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_linear_nvfp4_native_gate_up_swiglu_bf16";
        let operands = Nvfp4Operands {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
            weights_byte_size: weights_bytes,
        };
        let plan = plan_native_gate_up_swiglu(
            &operands,
            scratch,
            scratch_bytes,
            self.table.dispatch().skinny_target_ctas(),
            self.modes,
            single_term,
        )
        .map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn linear_q3_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
        weights_bytes: u64,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_linear_q3_bf16";
        let operands = Q3Operands {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
            weights_byte_size: weights_bytes,
        };
        let plan = plan_linear_q3(&operands, self.modes.exact_numerics).map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn linear_quantized_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
        weights_bytes: u64,
        bits: u32,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_linear_quantized_bf16";
        let operands = Q3Operands {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
            weights_byte_size: weights_bytes,
        };
        let bits = Bits::from_number(bits)
            .filter(|bits| *bits != Bits::Q3)
            .ok_or_else(|| refused(CALL, PlanError::FormatMismatch))?;
        let plan = plan_linear_q45(bits, &operands, self.modes.exact_numerics).map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn linear_q3_p2e2_decode_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
        weights_bytes: u64,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_linear_q3_p2e2_decode_bf16";
        let operands = Q3Operands {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
            weights_byte_size: weights_bytes,
        };
        let plan = plan_p2e2_decode(&operands, self.modes.exact_numerics).map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn q3_p2e2_expand(
        &mut self,
        weights: DevicePtr,
        weights_bytes: u64,
        rows: u32,
        in_features: u32,
        first_row: u32,
        row_count: u32,
        destination: DevicePtr,
        destination_bytes: u64,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_q3_p2e2_expand";
        let plan = plan_p2e2_expand(
            weights,
            weights_bytes,
            rows,
            in_features,
            first_row,
            row_count,
            destination,
            destination_bytes,
        )
        .map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn linear_q3_mx_bf16(
        &mut self,
        bits: u32,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
        weights_bytes: u64,
        scratch_bytes: u64,
        split_rows: u32,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_linear_q3_mx_bf16";
        let operands = Q3Operands {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
            weights_byte_size: weights_bytes,
        };
        let bits = Bits::from_number(bits).ok_or_else(|| refused(CALL, PlanError::InvalidArgument))?;
        let plan = plan_mx(
            bits,
            &operands,
            scratch,
            scratch_bytes,
            self.table.dispatch().sm_count,
            split_rows,
            self.modes.exact_numerics,
            self.modes.row_exact,
        )
        .map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn q3_mx_gate_up_swiglu_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
        width: u32,
        outputs: u32,
        weights_bytes: u64,
        scratch_bytes: u64,
    ) -> Result<(), CudaError> {
        const CALL: &str = "euhedral_cuda_q3_mx_gate_up_swiglu_bf16";
        let operands = Q3Operands {
            input,
            weights,
            output,
            rows,
            in_features: width,
            out_features: outputs,
            weights_byte_size: weights_bytes,
        };
        let plan = plan_mx_gate_up_swiglu(
            &operands,
            scratch,
            scratch_bytes,
            self.modes.exact_numerics,
            self.modes.row_exact,
        )
        .map_err(|error| refused(CALL, error))?;
        self.enqueue_all(plan.launches())
    }

    fn attention_qk_norm_rope_bf16(
        &mut self,
        query_key: DevicePtr,
        query_norm: DevicePtr,
        key_norm: DevicePtr,
        output: DevicePtr,
        rows: u32,
        query_heads: u32,
        key_value_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        start_position: u64,
        position: DevicePtr,
        epsilon: f32,
        rope_theta: f64,
    ) -> Result<(), CudaError> {
        let shape = RopeShape {
            query_key,
            query_norm,
            key_norm,
            output,
            position,
            rows,
            query_heads,
            key_value_heads,
            head_dim,
            rotary_dim,
            start_position,
            epsilon,
            rope_theta,
        };
        let modes = self.modes;
        self.planned("euhedral_cuda_attention_qk_norm_rope_bf16", |sink| {
            plan_qk_norm_rope(&shape, modes, &mut |launch| sink(launch))
        })
    }

    fn attention_kv_append_nvfp4(
        &mut self,
        query_key: DevicePtr,
        gate: DevicePtr,
        keys: DevicePtr,
        values: DevicePtr,
        rows: u32,
        query_width: u32,
        key_width: u32,
        start: u64,
        position: DevicePtr,
    ) -> Result<(), CudaError> {
        let shape = AppendShape {
            query_key,
            gate_value: gate,
            key_cache: keys,
            value_cache: values,
            position,
            rows,
            query_width,
            key_value_width: key_width,
            start_position: start,
        };
        self.append("euhedral_cuda_attention_kv_append_nvfp4", CacheFormat::Nvfp4, shape)
    }

    fn attention_kv_append_fp8(
        &mut self,
        query_key: DevicePtr,
        gate: DevicePtr,
        keys: DevicePtr,
        values: DevicePtr,
        rows: u32,
        query_width: u32,
        key_width: u32,
        start: u64,
        position: DevicePtr,
    ) -> Result<(), CudaError> {
        let shape = AppendShape {
            query_key,
            gate_value: gate,
            key_cache: keys,
            value_cache: values,
            position,
            rows,
            query_width,
            key_value_width: key_width,
            start_position: start,
        };
        self.append("euhedral_cuda_attention_kv_append_fp8", CacheFormat::Fp8, shape)
    }
    fn attention_kv_append_bf16(
        &mut self,
        query_key: DevicePtr,
        gate: DevicePtr,
        keys: DevicePtr,
        values: DevicePtr,
        rows: u32,
        query_width: u32,
        key_width: u32,
        start: u64,
        position: DevicePtr,
    ) -> Result<(), CudaError> {
        let shape = AppendShape {
            query_key,
            gate_value: gate,
            key_cache: keys,
            value_cache: values,
            position,
            rows,
            query_width,
            key_value_width: key_width,
            start_position: start,
        };
        self.append("euhedral_cuda_attention_kv_append_bf16", CacheFormat::Bf16, shape)
    }

    fn attention_causal_nvfp4(
        &mut self,
        query_key: DevicePtr,
        gate: DevicePtr,
        keys: DevicePtr,
        values: DevicePtr,
        output: DevicePtr,
        rows: u32,
        query_heads: u32,
        key_heads: u32,
        head_dim: u32,
        cache_length: u32,
        start: u64,
        position: DevicePtr,
        scratch: DevicePtr,
        partials: Partials,
    ) -> Result<(), CudaError> {
        let shape = CausalShape {
            query_key,
            gate,
            keys,
            values,
            output,
            scratch,
            position,
            partials,
            rows,
            query_heads,
            key_heads,
            head_dim,
            cache_length,
            start,
        };
        self.causal("euhedral_cuda_attention_causal_nvfp4", CacheFormat::Nvfp4, shape)
    }

    fn attention_causal_fp8(
        &mut self,
        query_key: DevicePtr,
        gate: DevicePtr,
        keys: DevicePtr,
        values: DevicePtr,
        output: DevicePtr,
        rows: u32,
        query_heads: u32,
        key_heads: u32,
        head_dim: u32,
        cache_length: u32,
        start: u64,
        position: DevicePtr,
        scratch: DevicePtr,
        partials: Partials,
    ) -> Result<(), CudaError> {
        let shape = CausalShape {
            query_key,
            gate,
            keys,
            values,
            output,
            scratch,
            position,
            partials,
            rows,
            query_heads,
            key_heads,
            head_dim,
            cache_length,
            start,
        };
        self.causal("euhedral_cuda_attention_causal_fp8", CacheFormat::Fp8, shape)
    }
    fn attention_causal_bf16(
        &mut self,
        query_key: DevicePtr,
        gate: DevicePtr,
        keys: DevicePtr,
        values: DevicePtr,
        output: DevicePtr,
        rows: u32,
        query_heads: u32,
        key_heads: u32,
        head_dim: u32,
        cache_length: u32,
        start: u64,
        position: DevicePtr,
        scratch: DevicePtr,
        partials: Partials,
    ) -> Result<(), CudaError> {
        let shape = CausalShape {
            query_key,
            gate,
            keys,
            values,
            output,
            scratch,
            position,
            partials,
            rows,
            query_heads,
            key_heads,
            head_dim,
            cache_length,
            start,
        };
        self.causal("euhedral_cuda_attention_causal_bf16", CacheFormat::Bf16, shape)
    }

    fn gdn_project_control_fp32(
        &mut self,
        input: DevicePtr,
        a_weight: DevicePtr,
        b_weight: DevicePtr,
        a_log: DevicePtr,
        dt_bias: DevicePtr,
        alpha: DevicePtr,
        beta: DevicePtr,
        rows: u32,
        width: u32,
        heads: u32,
    ) -> Result<(), CudaError> {
        let shape = ProjectControlShape {
            input,
            a_weight,
            b_weight,
            a_log,
            dt_bias,
            alpha,
            beta,
            rows,
            width,
            heads,
        };
        self.planned("euhedral_cuda_gdn_project_control_fp32", |sink| {
            plan_project_control(&shape, &mut |launch| sink(launch))
        })
    }

    fn gdn_convolution_bf16(
        &mut self,
        query_key: DevicePtr,
        value_z: DevicePtr,
        convolution_weights: DevicePtr,
        convolution_state: DevicePtr,
        output: DevicePtr,
        rows: u32,
        query_key_width: u32,
        value_width: u32,
        convolution_width: u32,
        kernel_size: u32,
    ) -> Result<(), CudaError> {
        self.gdn_convolution_recording_bf16(
            query_key,
            value_z,
            convolution_weights,
            convolution_state,
            output,
            rows,
            query_key_width,
            value_width,
            convolution_width,
            kernel_size,
            ConvolutionRecord::NONE,
        )
    }

    fn gdn_convolution_recording_bf16(
        &mut self,
        query_key: DevicePtr,
        value_z: DevicePtr,
        convolution_weights: DevicePtr,
        convolution_state: DevicePtr,
        output: DevicePtr,
        rows: u32,
        query_key_width: u32,
        value_width: u32,
        convolution_width: u32,
        kernel_size: u32,
        record: ConvolutionRecord,
    ) -> Result<(), CudaError> {
        let shape = ConvolutionShape {
            query_key,
            value_z,
            weights: convolution_weights,
            state: convolution_state,
            output,
            rows,
            query_key_width,
            value_width,
            convolution_width,
            kernel_size,
            record,
        };
        self.planned("euhedral_cuda_gdn_convolution_bf16", |sink| {
            plan_convolution(&shape, &mut |launch| sink(launch))
        })
    }

    fn gdn_prompt_singleton_c8(&mut self, shape: &RecurrenceShape) -> Result<(), CudaError> {
        let modes = self.modes;
        let dispatch = *self.table.dispatch();
        self.planned("euhedral_cuda_gdn_prompt_singleton_c8", |sink| {
            super::gdn::plan_prompt_singleton_c8(shape, modes, &dispatch, &mut |launch| sink(launch))
        })
    }

    fn gdn_recurrence_bf16(
        &mut self,
        convolved: DevicePtr,
        alpha: DevicePtr,
        beta: DevicePtr,
        recurrent_state: DevicePtr,
        output: DevicePtr,
        rows: u32,
        key_heads: u32,
        value_heads: u32,
        key_head_dim: u32,
        value_head_dim: u32,
        output_scale: f32,
    ) -> Result<(), CudaError> {
        self.gdn_recurrence_recording_bf16(
            convolved,
            alpha,
            beta,
            recurrent_state,
            output,
            rows,
            key_heads,
            value_heads,
            key_head_dim,
            value_head_dim,
            output_scale,
            RecurrenceRecord::NONE,
            ChunkControl::NONE,
        )
    }

    fn gdn_recurrence_recording_bf16(
        &mut self,
        convolved: DevicePtr,
        alpha: DevicePtr,
        beta: DevicePtr,
        recurrent_state: DevicePtr,
        output: DevicePtr,
        rows: u32,
        key_heads: u32,
        value_heads: u32,
        key_head_dim: u32,
        value_head_dim: u32,
        output_scale: f32,
        record: RecurrenceRecord,
        control: ChunkControl,
    ) -> Result<(), CudaError> {
        let shape = RecurrenceShape {
            convolved,
            alpha,
            beta,
            recurrent_state,
            output,
            rows,
            key_heads,
            value_heads,
            key_head_dim,
            value_head_dim,
            output_scale,
            record,
            control: control.pointer,
            control_bytes: control.bytes,
            start_row: control.start_row,
        };
        let modes = self.modes;
        let dispatch = *self.table.dispatch();
        self.planned("euhedral_cuda_gdn_recurrence_bf16", |sink| {
            plan_recurrence(&shape, modes, &dispatch, &mut |launch| sink(launch))
        })
    }

    fn gdn_gated_rms_norm_bf16(
        &mut self,
        recurrent: DevicePtr,
        value_z: DevicePtr,
        norm_weight: DevicePtr,
        output: DevicePtr,
        rows: u32,
        value_heads: u32,
        head_dim: u32,
        epsilon: f32,
    ) -> Result<(), CudaError> {
        let shape = GatedRmsNormShape {
            recurrent,
            value_z,
            norm_weight,
            output,
            rows,
            value_heads,
            head_dim,
            epsilon,
        };
        self.planned("euhedral_cuda_gdn_gated_rms_norm_bf16", |sink| {
            plan_gated_rms_norm(&shape, &mut |launch| sink(launch))
        })
    }

    fn residual_rms_norm_bf16(
        &mut self,
        residual: DevicePtr,
        delta: DevicePtr,
        weight: DevicePtr,
        hidden: DevicePtr,
        normalized: DevicePtr,
        rows: u32,
        width: u32,
        epsilon: f32,
    ) -> Result<(), CudaError> {
        let shape = ResidualRmsNormShape {
            residual,
            delta,
            weight,
            hidden,
            normalized,
            rows,
            width,
            epsilon,
        };
        let modes = self.modes;
        self.planned("euhedral_cuda_residual_rms_norm_bf16", |sink| {
            plan_residual_rms_norm(&shape, modes, &mut |launch| sink(launch))
        })
    }

    fn rms_norm_unit_offset_bf16(
        &mut self,
        input: DevicePtr,
        weight: DevicePtr,
        output: DevicePtr,
        rows: u32,
        width: u32,
        epsilon: f32,
    ) -> Result<(), CudaError> {
        let shape = RmsNormShape {
            input,
            weight,
            output,
            rows,
            width,
            epsilon,
        };
        let slices = self.table.dispatch().rms_norm_decode_slices;
        self.planned("euhedral_cuda_rms_norm_unit_offset_bf16", |sink| {
            plan_rms_norm_unit_offset_sliced(&shape, slices, &mut |launch| sink(launch))
        })
    }

    fn swiglu_bf16(
        &mut self,
        gate_up: DevicePtr,
        output: DevicePtr,
        rows: u32,
        intermediate_size: u32,
    ) -> Result<(), CudaError> {
        let shape = SwigluShape {
            gate_up,
            output,
            rows,
            intermediate_size,
        };
        self.planned("euhedral_cuda_swiglu_bf16", |sink| {
            plan_swiglu(&shape, &mut |launch| sink(launch))
        })
    }

    fn residual_add_bf16(
        &mut self,
        residual: DevicePtr,
        delta: DevicePtr,
        output: DevicePtr,
        rows: u32,
        width: u32,
    ) -> Result<(), CudaError> {
        let shape = ResidualAddShape {
            residual,
            delta,
            output,
            rows,
            width,
        };
        self.planned("euhedral_cuda_residual_add_bf16", |sink| {
            plan_residual_add(&shape, &mut |launch| sink(launch))
        })
    }

    fn argmax_bf16(&mut self, logits: DevicePtr, count: u32, result: DevicePtr) -> Result<(), CudaError> {
        let shape = ArgmaxShape { logits, count, result };
        self.planned("euhedral_cuda_argmax_bf16", |sink| {
            plan_argmax(&shape, &mut |launch| sink(launch))
        })
    }

    fn argmax_logprob_bf16(&mut self, logits: DevicePtr, count: u32, result: DevicePtr) -> Result<(), CudaError> {
        let shape = ArgmaxShape { logits, count, result };
        self.planned("euhedral_cuda_argmax_logprob_bf16", |sink| {
            plan_argmax_logprob(&shape, &mut |launch| sink(launch))
        })
    }

    fn selected_token(&mut self, key: DevicePtr, ids: DevicePtr, token: DevicePtr) -> Result<(), CudaError> {
        let shape = SelectedTokenShape { key, ids, token };
        self.planned("euhedral_cuda_selected_token", |sink| {
            plan_selected_token(&shape, &mut |launch| sink(launch))
        })
    }

    fn dflash_linear_bf16(
        &mut self,
        input: DevicePtr,
        weights: DevicePtr,
        output: DevicePtr,
        rows: u32,
        in_features: u32,
        out_features: u32,
    ) -> Result<(), CudaError> {
        let shape = LinearShape {
            input,
            weights,
            output,
            rows,
            in_features,
            out_features,
        };
        self.planned("euhedral_cuda_dflash_linear_bf16", |sink| {
            plan_dflash_linear(&shape, &mut |launch| sink(launch))
        })
    }

    fn dflash_rms_norm_bf16(
        &mut self,
        input: DevicePtr,
        weight: DevicePtr,
        output: DevicePtr,
        rows: u32,
        width: u32,
        epsilon: f32,
    ) -> Result<(), CudaError> {
        let shape = DflashRmsNormShape {
            input,
            weight,
            output,
            rows,
            width,
            epsilon,
        };
        self.planned("euhedral_cuda_dflash_rms_norm_bf16", |sink| {
            plan_dflash_rms_norm(&shape, &mut |launch| sink(launch))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_conv_bf16(
        &mut self,
        input: DevicePtr,
        dynamic: DevicePtr,
        base: DevicePtr,
        output: DevicePtr,
        rows: u32,
        width: u32,
        group: u32,
        taps: u32,
        part: u32,
    ) -> Result<(), CudaError> {
        let shape = ConvShape {
            input,
            dynamic,
            base,
            output,
            rows,
            width,
            group,
            taps,
            part,
        };
        self.planned("euhedral_cuda_dflash_conv_bf16", |sink| {
            plan_conv(&shape, &mut |launch| sink(launch))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_context_kv_bf16(
        &mut self,
        kv: DevicePtr,
        key_norm: DevicePtr,
        ring_keys: DevicePtr,
        ring_values: DevicePtr,
        rows: u32,
        position: DevicePtr,
        window: u32,
        key_value_heads: u32,
        head_dim: u32,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), CudaError> {
        let shape = ContextKvShape {
            kv,
            key_norm,
            ring_keys,
            ring_values,
            rows,
            position,
            window,
            key_value_heads,
            head_dim,
            epsilon,
            theta,
        };
        self.planned("euhedral_cuda_dflash_context_kv_bf16", |sink| {
            plan_context_kv(&shape, &mut |launch| sink(launch))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_block_qk_bf16(
        &mut self,
        query: DevicePtr,
        kv: DevicePtr,
        query_norm: DevicePtr,
        key_norm: DevicePtr,
        query_out: DevicePtr,
        key_out: DevicePtr,
        rows: u32,
        position: DevicePtr,
        heads: u32,
        key_value_heads: u32,
        head_dim: u32,
        epsilon: f32,
        theta: f32,
    ) -> Result<(), CudaError> {
        let shape = BlockQkShape {
            query,
            kv,
            query_norm,
            key_norm,
            query_out,
            key_out,
            rows,
            position,
            heads,
            key_value_heads,
            head_dim,
            epsilon,
            theta,
        };
        self.planned("euhedral_cuda_dflash_block_qk_bf16", |sink| {
            plan_block_qk(&shape, &mut |launch| sink(launch))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_attention_bf16(
        &mut self,
        query: DevicePtr,
        block_keys: DevicePtr,
        kv: DevicePtr,
        ring_keys: DevicePtr,
        ring_values: DevicePtr,
        output: DevicePtr,
        scratch: DevicePtr,
        rows: u32,
        position: DevicePtr,
        window: u32,
        heads: u32,
        key_value_heads: u32,
        head_dim: u32,
    ) -> Result<(), CudaError> {
        let shape = AttentionShape {
            query,
            block_keys,
            kv,
            ring_keys,
            ring_values,
            output,
            scratch,
            rows,
            position,
            window,
            heads,
            key_value_heads,
            head_dim,
        };
        self.planned("euhedral_cuda_dflash_attention_bf16", |sink| {
            plan_attention(&shape, &mut |launch| sink(launch))
        })
    }

    fn dflash_swiglu_bf16(
        &mut self,
        gate_up: DevicePtr,
        output: DevicePtr,
        rows: u32,
        intermediate: u32,
    ) -> Result<(), CudaError> {
        let shape = DflashSwigluShape {
            gate_up,
            output,
            rows,
            intermediate,
        };
        self.planned("euhedral_cuda_dflash_swiglu_bf16", |sink| {
            plan_dflash_swiglu(&shape, &mut |launch| sink(launch))
        })
    }

    fn dflash_topk_bf16(
        &mut self,
        logits: DevicePtr,
        rows: u32,
        vocabulary: u32,
        values: DevicePtr,
        indices: DevicePtr,
        scratch: DevicePtr,
    ) -> Result<(), CudaError> {
        let shape = TopkShape {
            logits,
            rows,
            vocabulary,
            values,
            indices,
            scratch,
        };
        self.planned("euhedral_cuda_dflash_topk_bf16", |sink| {
            plan_topk(&shape, &mut |launch| sink(launch))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash_select_bf16(
        &mut self,
        hidden: DevicePtr,
        values: DevicePtr,
        indices: DevicePtr,
        predecessor: DevicePtr,
        successor: DevicePtr,
        anchor: DevicePtr,
        positions: u32,
        rank: u32,
        tokens: DevicePtr,
        scores: DevicePtr,
    ) -> Result<(), CudaError> {
        let shape = SelectShape {
            hidden,
            values,
            indices,
            predecessor,
            successor,
            anchor,
            positions,
            rank,
            tokens,
            scores,
        };
        self.planned("euhedral_cuda_dflash_select_bf16", |sink| {
            plan_select(&shape, &mut |launch| sink(launch))
        })
    }

    fn set_row_exact(&mut self, enabled: bool) {
        self.modes.row_exact = enabled;
    }

    fn row_exact(&self) -> bool {
        self.began_row_exact
    }

    fn exact_numerics(&self) -> bool {
        self.modes.exact_numerics
    }

    fn linear_kernel_available(&self, index: usize) -> Result<bool, CudaError> {
        let entry = linear_table()
            .get(index)
            .ok_or_else(|| CudaError::Argument(format!("linear kernel {index}")))?;
        let kernel = lookup(entry.name).ok_or_else(|| CudaError::Argument(format!("linear kernel {index}")))?;
        Ok(self.table.resolved(kernel).is_some())
    }

    unsafe fn copy_device_to_readback_shared(
        &mut self,
        destination: &PinnedBuffer,
        offset: usize,
        source: DevicePtr,
        bytes: usize,
    ) -> Result<(), CudaError> {
        let whole = (destination.as_ptr().cast_mut(), destination.len());
        // SAFETY: the caller's contract keeps the buffer alive and the host's accesses atomic until the copy retires.
        unsafe { self.download(whole, offset, source, bytes, PINNED) }
    }

    unsafe fn copy_upload_to_device(
        &mut self,
        destination: DevicePtr,
        source: &PinnedBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<(), CudaError> {
        let whole = (source.as_ptr().cast_mut(), source.len());
        // SAFETY: the caller keeps the buffer alive and unmodified until the copy has retired.
        unsafe { self.upload(destination, whole, offset, bytes, PINNED) }
    }

    unsafe fn copy_device_to_readback(
        &mut self,
        destination: &mut PinnedBuffer,
        offset: usize,
        source: DevicePtr,
        bytes: usize,
    ) -> Result<(), CudaError> {
        let whole = (destination.as_mut_ptr(), destination.len());
        // SAFETY: the caller keeps the buffer alive and unread until the copy has retired.
        unsafe { self.download(whole, offset, source, bytes, PINNED) }
    }

    unsafe fn copy_host_weights_to_device(
        &mut self,
        destination: DevicePtr,
        source: &HostWeightsArena,
        offset: usize,
        bytes: usize,
    ) -> Result<(), CudaError> {
        let whole = (source.device_writable_ptr(), source.len());
        // SAFETY: the caller keeps the arena alive and unmodified until the copy has retired.
        unsafe { self.upload(destination, whole, offset, bytes, ARENA) }
    }

    unsafe fn copy_device_to_host_weights(
        &mut self,
        destination: &HostWeightsArena,
        offset: usize,
        source: DevicePtr,
        bytes: usize,
    ) -> Result<(), CudaError> {
        let whole = (destination.device_writable_ptr(), destination.len());
        // SAFETY: the caller keeps the arena alive and unread until the copy has retired.
        unsafe { self.download(whole, offset, source, bytes, ARENA) }
    }
}

/// Adjusts the CTA shape for the wide Flash projections qualified on SM120.
fn shared_bf16_geometry(geometry: Geometry, words: &[u64], sizes: &[u8]) -> Option<Geometry> {
    let &[input, weights, output, 7936, k, n] = words else {
        return None;
    };
    if !matches!((k, n), (2048, 8192) | (2048, 4096) | (4096, 2048))
        || sizes != [8, 8, 8, 4, 4, 4]
        || geometry.block != [128, 1, 1]
        || geometry.grid != [(n / 32) as u32, 124, 1]
        || geometry.shared_bytes != 0
        || input == 0
        || weights == 0
        || output == 0
        || !input.is_multiple_of(16)
        || !weights.is_multiple_of(16)
        || !output.is_multiple_of(4)
    {
        return None;
    }
    Some(Geometry {
        grid: [(n / 64) as u32, 124, 1],
        block: [256, 1, 1],
        shared_bytes: 0,
    })
}

#[cfg(test)]
#[path = "../../tests/unit/launch/ops.rs"]
mod tests;

impl<Q> RusteeOps<'_, Q>
where
    Q: LaneEnqueue<Kernel = CudaKernel> + LaneStream<Raw = *mut c_void>,
{
    /// Runs `call` with the C library's stream selected to the lane's stream for this thread. The selection ends when
    /// `call` returns. The lane remains exclusive through the enclosing submission and its marker record, so do not
    /// re-enter it before that submission returns. Follow [`LaneStream`]: enqueue only self-completing work, restore the
    /// device context if changed, and keep every pointer valid through retirement. Wait for host completion outside
    /// the submission.
    pub fn on_lent_stream<R>(&self, call: impl FnOnce(&Arc<CudaLibrary>) -> R) -> Result<R, CudaError> {
        with_lent_stream(self.lane_library()?, &*self.queue, call)
    }

    fn lane_library(&self) -> Result<&Arc<CudaLibrary>, CudaError> {
        self.lane.map(|(library, _)| library).ok_or_else(|| {
            CudaError::Argument("the operations were made without a lane's library: use `on_lane`".to_string())
        })
    }
}

/// Runs `call` with the C library's stream selected for the calling thread to the stream `queue` lends, and clears the
/// selection after.
fn with_lent_stream<Q, R>(
    library: &Arc<CudaLibrary>,
    queue: &Q,
    call: impl FnOnce(&Arc<CudaLibrary>) -> R,
) -> Result<R, CudaError>
where
    Q: LaneStream<Raw = *mut c_void>,
{
    let stream = queue
        .raw_stream()
        .ok_or_else(|| CudaError::Argument("the lane lent no stream".to_string()))?
        .as_raw();
    // SAFETY: the stream is live for this submission; the selection is cleared before the lent stream can end.
    let status = unsafe {
        library
            .api()
            .euhedral_cuda_stream_select(stream.expose_provenance() as u64)
    };
    check("euhedral_cuda_stream_select", status)?;
    // The selection is cleared when the call returns or panics.
    let _selection = SelectedStream(library);
    Ok(call(library))
}

impl DeviceBuffer {
    /// Allocates `bytes` in stream order on the stream `queue` lends: the allocation is ordered with the work already
    /// enqueued on it and with what is enqueued after. Free it with [`DeviceBuffer::free_on_lane`]; a plain drop
    /// waits for the device.
    pub fn alloc_on_lane<Q>(library: &Arc<CudaLibrary>, queue: &Q, bytes: usize) -> Result<DeviceBuffer, CudaError>
    where
        Q: LaneStream<Raw = *mut c_void>,
    {
        with_lent_stream(library, queue, |library| {
            DeviceBuffer::alloc_on_selected(library, bytes)
        })?
    }

    /// Frees a stream-ordered buffer in stream order on the stream `queue` lends, so the free waits for the work
    /// already enqueued there and never waits for the device. A buffer that was not allocated stream-ordered is
    /// refused (and dropped, with the plain free). When the stream cannot be selected the buffer comes back in the
    /// error, still allocated: dropping it would be the plain free, so the caller parks it and tries again.
    pub fn free_on_lane<Q>(self, library: &Arc<CudaLibrary>, queue: &Q) -> Result<(), FreeFailure>
    where
        Q: LaneStream<Raw = *mut c_void>,
    {
        if !self.is_stream_ordered() {
            return Err(FreeFailure {
                buffer: None,
                error: CudaError::Argument(
                    "a buffer from DeviceBuffer::alloc is freed with cudaFree, which waits for the device; allocate \
                     with alloc_async to free it in stream order"
                        .to_string(),
                ),
            });
        }
        let mut slot = Some(self);
        match with_lent_stream(library, queue, |_| slot.take().map(DeviceBuffer::free_on_selected)) {
            Ok(Some(freed)) => freed.map_err(|error| FreeFailure { buffer: None, error }),
            Ok(None) => Ok(()),
            Err(error) => Err(FreeFailure { buffer: slot, error }),
        }
    }
}

/// A free in stream order that did not happen.
#[derive(Debug)]
pub struct FreeFailure {
    /// The buffer, still allocated, when it was not freed and not dropped.
    pub buffer: Option<DeviceBuffer>,
    pub error: CudaError,
}

impl<Q> RusteeOps<'_, Q>
where
    Q: LaneEnqueue<Kernel = CudaKernel> + LaneStream<Raw = *mut c_void>,
{
    /// Launches `kernel`, a kernel that is not in the catalog (another module's), in order with the operations queued
    /// through `self`.
    ///
    /// # Safety
    /// As [`LaneEnqueue::launch`]: every address the kernel touches is valid
    /// for that access until the work retires.
    pub unsafe fn launch_kernel(
        &mut self,
        kernel: &CudaKernel,
        geometry: GpuLaunch,
        args: &Args,
    ) -> Result<(), CudaError> {
        let driver = kernel.parameter_sizes().ok_or_else(|| {
            CudaError::Argument("launch_kernel: the driver does not report the kernel's parameter sizes".into())
        })?;
        let same =
            args.len() == driver.len() && args.sizes().zip(driver).all(|(size, &driver)| size == driver as usize);
        if !same {
            return Err(CudaError::Argument(format!(
                "launch_kernel: the arguments' sizes {:?} are not the kernel's parameter sizes {driver:?}",
                args.sizes().collect::<Vec<_>>()
            )));
        }
        let geometry = GpuLaunch {
            programmatic: geometry.programmatic && self.pdl,
            ..geometry
        };
        // SAFETY: the caller's contract; the arguments were checked against the kernel's parameter sizes above.
        unsafe { self.queue.launch(kernel, geometry, args) }.map_err(|error| lane_error("launch_kernel", &error))
    }

    /// Runs `call` with the stream the lane lends, for a library call that takes the stream itself (cuBLAS through
    /// [`LaneHandles`](crate::math::LaneHandles)). The lent stream is the one every operation of this submission goes
    /// to, so the call is ordered with everything enqueued before it and after it; the contract of
    /// [`LaneStream::raw_stream`] applies to what `call` does with it.
    pub fn with_raw_stream<R>(&self, call: impl FnOnce(&RawStream<'_, *mut c_void>) -> R) -> Result<R, CudaError> {
        let stream = self
            .queue
            .raw_stream()
            .ok_or_else(|| CudaError::Argument("the lane lent no stream".to_string()))?;
        Ok(call(&stream))
    }
}

/// The calling thread's stream selection, cleared when dropped.
struct SelectedStream<'a>(&'a Arc<CudaLibrary>);

impl Drop for SelectedStream<'_> {
    fn drop(&mut self) {
        // SAFETY: clears this thread's selection.
        unsafe { self.0.api().euhedral_cuda_stream_clear() };
    }
}

impl<Q> LaneOps for RusteeOps<'_, Q>
where
    Q: LaneEnqueue<Kernel = CudaKernel> + LaneStream<Raw = *mut c_void>,
{
    fn home(&self) -> Result<Marker, CudaError> {
        self.lane
            .map(|(_, home)| home)
            .ok_or_else(|| CudaError::Argument("the operations were made without a lane: use `on_lane`".to_string()))
    }

    fn alloc_async(&mut self, bytes: usize) -> Result<DeviceBuffer, CudaError> {
        let library = self.lane_library()?;
        DeviceBuffer::alloc_on_lane(library, &*self.queue, bytes)
    }

    fn free_async(&mut self, buffer: DeviceBuffer) -> Result<(), CudaError> {
        let library = self.lane_library()?;
        buffer
            .free_on_lane(library, &*self.queue)
            .map_err(|failure| failure.error)
    }
}
