//! The Gated DeltaNet launches: plain functions from a shape to the launches that run it.
//!
//! Each function pushes its [`Launch`]es into the caller's sink and allocates nothing. A shape the kernels refuse
//! returns the matching [`PlanError`]. Row-exact execution and exact numerics are explicit values in [`Modes`]. Where
//! the kernel computes in `u32` the arithmetic wraps here too.

use crate::DevicePtr;
use crate::kernel;
use crate::launch::catalog::{Arguments, KernelId, Launch};
use crate::types::{ConvolutionRecord, Dispatch, GdnPromptRecurrence, Modes, PlanError, RecurrenceRecord};

const PROJECT_CONTROL: KernelId = kernel!("euhedral_gdn_project_control_fp32");
const PROJECT_CONTROL_TILED: KernelId = kernel!("euhedral_gdn_project_control_8x4_fp32");
const CONVOLUTION: KernelId = kernel!("euhedral_gdn_convolution_bf16");
const RECURRENCE: KernelId = kernel!("euhedral_gdn_recurrence_bf16");
const RECURRENCE_C8: KernelId = kernel!("euhedral_gdn_recurrence_c8_bf16");
const CHUNK_PREPARE: KernelId = kernel!("euhedral_gdn_chunk_prepare_bf16");
const CHUNK_RECURRENCE: KernelId = kernel!("euhedral_gdn_chunk_recurrence_bf16");
const GATED_RMS_NORM: KernelId = kernel!("euhedral_gdn_gated_rms_norm_bf16");

/// The fewest rows at which the 8-row by 4-head kernel runs (`gdn_project_control_fp32`). Below it
/// the per-row kernel's one block per row and head fills the device better.
const TILED_FROM_ROWS: u32 = 48;

/// Rows per chunk of the chunked recurrence; a prompt launch starts on a multiple of it.
pub const CHUNK_ROWS: u32 = 16;
/// Bytes of one control block (one chunk of one value head) the chunk prepare kernel writes.
pub const CONTROL_BLOCK_BYTES: u64 = 3328;
/// Threads per block of the chunk prepare kernel.
const CHUNK_PREPARE_THREADS: u32 = 256;
/// The most value heads per key head the chunk prepare kernel solves (one warp each).
const CHUNK_MAX_GROUP: u32 = 8;
/// The value-column tiles of 16 columns per value head; the chunk recurrence launches one warp per tile.
const CHUNK_TILES_PER_HEAD: u64 = 8;

/// The bytes of control a launch of `rows` rows over `value_heads` value heads needs: one block per chunk and head.
/// `None` when the product does not fit 64 bits.
pub const fn control_bytes(rows: u32, value_heads: u32) -> Option<u64> {
    match (rows.div_ceil(CHUNK_ROWS) as u64).checked_mul(value_heads as u64) {
        Some(blocks) => blocks.checked_mul(CONTROL_BLOCK_BYTES),
        None => None,
    }
}

/// Dynamic shared bytes of the chunk recurrence at `warps` warps per block: two stages of the chunk's keys, queries
/// and control block, plus each warp's value rows.
const fn chunk_recurrence_shared_bytes(warps: u32) -> u32 {
    2 * (11_520 + 512 * warps)
}

/// The shape of `gdn_project_control_fp32`.
#[derive(Clone, Copy, Debug)]
pub struct ProjectControlShape {
    pub input: DevicePtr,
    pub a_weight: DevicePtr,
    pub b_weight: DevicePtr,
    pub a_log: DevicePtr,
    pub dt_bias: DevicePtr,
    pub alpha: DevicePtr,
    pub beta: DevicePtr,
    pub rows: u32,
    pub width: u32,
    pub heads: u32,
}

/// One launch, the tiled kernel from 48 rows when
/// the heads divide by 4.
pub fn plan_project_control(shape: &ProjectControlShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    if s.input.is_null()
        || s.a_weight.is_null()
        || s.b_weight.is_null()
        || s.a_log.is_null()
        || s.dt_bias.is_null()
        || s.alpha.is_null()
        || s.beta.is_null()
        || s.rows == 0
        || s.width == 0
        || s.heads == 0
    {
        return Err(PlanError::InvalidArgument);
    }
    let count = u64::from(s.rows) * u64::from(s.heads);
    if count > i32::MAX as u64 {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.input)
        .pointer(s.a_weight)
        .pointer(s.b_weight)
        .pointer(s.a_log)
        .pointer(s.dt_bias)
        .pointer(s.alpha)
        .pointer(s.beta)
        .u32(s.rows)
        .u32(s.width)
        .u32(s.heads);
    if s.rows >= TILED_FROM_ROWS && s.heads.is_multiple_of(4) {
        let blocks = s.rows.wrapping_add(7) / 8 * (s.heads / 4);
        sink(Launch::new(PROJECT_CONTROL_TILED, [blocks, 1, 1], [128, 1, 1], 0, args));
    } else {
        sink(Launch::new(PROJECT_CONTROL, [count as u32, 1, 1], [128, 1, 1], 0, args));
    }
    Ok(())
}

/// The shape of `gdn_convolution_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct ConvolutionShape {
    pub query_key: DevicePtr,
    pub value_z: DevicePtr,
    pub weights: DevicePtr,
    pub state: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub query_key_width: u32,
    pub value_width: u32,
    pub convolution_width: u32,
    pub kernel_size: u32,
    /// Where the kernel records the state it reads and the inputs it consumes, or [`ConvolutionRecord::NONE`].
    pub record: ConvolutionRecord,
}

/// One launch of (channels / 128, rows / 32) blocks.
pub fn plan_convolution(shape: &ConvolutionShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    // the sum of the two widths is a u32 sum and wraps.
    if s.query_key.is_null()
        || s.value_z.is_null()
        || s.weights.is_null()
        || s.state.is_null()
        || s.output.is_null()
        || s.rows == 0
        || s.query_key_width == 0
        || s.value_width == 0
        || s.convolution_width != s.query_key_width.wrapping_add(s.value_width)
        || s.kernel_size < 2
        || s.kernel_size > 32
        || s.record.partial()
    {
        return Err(PlanError::InvalidArgument);
    }
    let args = Arguments::new()
        .pointer(s.query_key)
        .pointer(s.value_z)
        .pointer(s.weights)
        .pointer(s.state)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.query_key_width)
        .u32(s.value_width)
        .u32(s.convolution_width)
        .u32(s.kernel_size)
        .pointer(s.record.state)
        .pointer(s.record.query_key)
        .pointer(s.record.value_z);
    // 32-row blocks (QWEN_GDN_CONV_ROWS), 128 channels per block; u32 arithmetic.
    let grid = [
        s.convolution_width.wrapping_add(127) / 128,
        s.rows.wrapping_add(31) / 32,
        1,
    ];
    sink(Launch::new(CONVOLUTION, grid, [128, 1, 1], 0, args));
    Ok(())
}

/// The shape of `gdn_recurrence_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct RecurrenceShape {
    pub convolved: DevicePtr,
    pub alpha: DevicePtr,
    pub beta: DevicePtr,
    pub recurrent_state: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub key_heads: u32,
    pub value_heads: u32,
    pub key_head_dim: u32,
    pub value_head_dim: u32,
    pub output_scale: f32,
    /// Where the kernel records the state it reads and the control rows it consumes, or [`RecurrenceRecord::NONE`].
    pub record: RecurrenceRecord,
    /// The chunk control workspace the chunked route writes and reads, [`control_bytes`]`(rows, value_heads)` bytes at
    /// least; ignored (and may be null) on the row routes.
    pub control: DevicePtr,
    /// The bytes `control` holds.
    pub control_bytes: u64,
    /// The position in its sequence of the launch's first row. The chunked route takes only a multiple of
    /// [`CHUNK_ROWS`].
    pub start_row: u64,
}

/// The route of the recurrence, in this order. Row-exact execution and exact numerics take the row kernels. A prompt
/// under `dispatch.gdn_prompt_recurrence == Chunked` takes the chunked route: the prepare launch, then the
/// recurrence launch that reads its control blocks, two launches that must run in order on one stream. Anything else
/// takes one launch of `value_heads * 128 / 8` blocks of 32 threads: the column-owned kernel (c8) for two or more
/// rows (a prompt's rows at any count), when the convolved, state and recorded-state pointers are 16-byte aligned
/// (`gdn_recurrence_bf16`), the warp kernel otherwise.
///
/// Refuses with [`PlanError::InvalidArgument`] a null pointer, a zero count, heads that do not divide, a head
/// dimension other than 128, a bad scale, a partial record and, on the chunked route only: a set record, a group of
/// more than 8 value heads per key head, an off-grid `start_row`, a null or too small `control`, a `convolved`,
/// `control` or state pointer that is not 16-byte aligned, an `output` that is not 2-byte aligned, an `alpha` or
/// `beta` that is not 4-byte aligned, and `warps` other than 1, 2, 4 or 8. Refuses with [`PlanError::SizeOverflow`] a
/// grid that does not fit `u32`. A refusal pushes no launch.
pub fn plan_recurrence(
    shape: &RecurrenceShape,
    modes: Modes,
    dispatch: &Dispatch,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    plan_recurrence_route(shape, modes, dispatch, false, sink)
}

/// Selects the existing aligned C8 recurrence for one real prompt row.
pub fn plan_prompt_singleton_c8(
    shape: &RecurrenceShape,
    modes: Modes,
    dispatch: &Dispatch,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    plan_recurrence_route(shape, modes, dispatch, true, sink)
}

fn plan_recurrence_route(
    shape: &RecurrenceShape,
    modes: Modes,
    dispatch: &Dispatch,
    prompt_singleton_c8: bool,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let aligned = (shape.convolved.get() | shape.recurrent_state.get() | shape.record.state.get()) & 15 == 0;
    if prompt_singleton_c8
        && (shape.rows != 1
            || modes.prompt
            || modes.row_exact
            || modes.exact_numerics
            || !aligned
            || shape.record != RecurrenceRecord::NONE
            || !shape.control.is_null())
    {
        return Err(PlanError::InvalidArgument);
    }
    let s = shape;
    if s.convolved.is_null()
        || s.alpha.is_null()
        || s.beta.is_null()
        || s.recurrent_state.is_null()
        || s.output.is_null()
        || s.rows == 0
        || s.key_heads == 0
        || s.value_heads == 0
        || !s.value_heads.is_multiple_of(s.key_heads)
        || s.key_head_dim != 128
        || s.value_head_dim != 128
        || !s.output_scale.is_finite()
        || s.output_scale <= 0.0
        || s.record.partial()
    {
        return Err(PlanError::InvalidArgument);
    }
    let rows_count = u64::from(s.value_heads) * u64::from(s.value_head_dim);
    if rows_count > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    if !modes.exact_numerics
        && !modes.row_exact
        && modes.prompt
        && let GdnPromptRecurrence::Chunked { warps } = dispatch.gdn_prompt_recurrence
    {
        return plan_chunked_recurrence(s, warps, sink);
    }
    let args = Arguments::new()
        .pointer(s.convolved)
        .pointer(s.alpha)
        .pointer(s.beta)
        .pointer(s.recurrent_state)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.key_heads)
        .u32(s.value_heads)
        .u32(s.key_head_dim)
        .u32(s.value_head_dim)
        .f32(s.output_scale)
        .pointer(s.record.state)
        .pointer(s.record.alpha)
        .pointer(s.record.beta);
    let kernel = if !modes.exact_numerics
        && aligned
        && (s.rows > 1 || modes.prompt || prompt_singleton_c8)
        && !modes.row_exact
    {
        RECURRENCE_C8
    } else {
        RECURRENCE
    };
    sink(Launch::new(
        kernel,
        [(rows_count / 8) as u32, 1, 1],
        [32, 1, 1],
        0,
        args,
    ));
    Ok(())
}

/// The prepare launch and the recurrence launch of the chunked route, for a shape whose common fields the caller has
/// checked. Neither kernel checks the grid, the dynamic shared bytes, the alignment or the control size, so every
/// one is settled here before the first launch is pushed.
fn plan_chunked_recurrence(s: &RecurrenceShape, warps: u32, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    if !matches!(warps, 1 | 2 | 4 | 8)
        || s.record != RecurrenceRecord::NONE
        || s.value_heads / s.key_heads > CHUNK_MAX_GROUP
        || !s.start_row.is_multiple_of(u64::from(CHUNK_ROWS))
        || s.control.is_null()
        || (s.convolved.get() | s.control.get() | s.recurrent_state.get()) & 15 != 0
        || s.output.get() & 1 != 0
        || (s.alpha.get() | s.beta.get()) & 3 != 0
    {
        return Err(PlanError::InvalidArgument);
    }
    let needed = control_bytes(s.rows, s.value_heads).ok_or(PlanError::SizeOverflow)?;
    if s.control_bytes < needed {
        return Err(PlanError::InvalidArgument);
    }
    let chunks = s.rows.div_ceil(CHUNK_ROWS);
    let prepare_blocks =
        u32::try_from(u64::from(chunks) * u64::from(s.key_heads)).map_err(|_| PlanError::SizeOverflow)?;
    let recurrence_blocks = u32::try_from(u64::from(s.value_heads) * CHUNK_TILES_PER_HEAD / u64::from(warps))
        .map_err(|_| PlanError::SizeOverflow)?;
    let prepare_args = Arguments::new()
        .pointer(s.convolved)
        .pointer(s.alpha)
        .pointer(s.beta)
        .pointer(s.control)
        .u32(s.rows)
        .u32(s.key_heads)
        .u32(s.value_heads)
        .f32(s.output_scale);
    let recurrence_args = Arguments::new()
        .pointer(s.convolved)
        .pointer(s.control)
        .pointer(s.recurrent_state)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.key_heads)
        .u32(s.value_heads);
    sink(Launch::new(
        CHUNK_PREPARE,
        [prepare_blocks, 1, 1],
        [CHUNK_PREPARE_THREADS, 1, 1],
        0,
        prepare_args,
    ));
    sink(Launch::new(
        CHUNK_RECURRENCE,
        [recurrence_blocks, 1, 1],
        [32 * warps, 1, 1],
        chunk_recurrence_shared_bytes(warps),
        recurrence_args,
    ));
    Ok(())
}

/// The shape of `gdn_gated_rms_norm_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct GatedRmsNormShape {
    pub recurrent: DevicePtr,
    pub value_z: DevicePtr,
    pub norm_weight: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub value_heads: u32,
    pub head_dim: u32,
    pub epsilon: f32,
}

/// One launch of `rows * value_heads` blocks.
pub fn plan_gated_rms_norm(shape: &GatedRmsNormShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    if s.recurrent.is_null()
        || s.value_z.is_null()
        || s.norm_weight.is_null()
        || s.output.is_null()
        || s.rows == 0
        || s.value_heads == 0
        || s.head_dim != 128
        || !s.epsilon.is_finite()
        || s.epsilon < 0.0
    {
        return Err(PlanError::InvalidArgument);
    }
    let count = u64::from(s.rows) * u64::from(s.value_heads);
    if count > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.recurrent)
        .pointer(s.value_z)
        .pointer(s.norm_weight)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.value_heads)
        .u32(s.head_dim)
        .f32(s.epsilon);
    sink(Launch::new(GATED_RMS_NORM, [count as u32, 1, 1], [128, 1, 1], 0, args));
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/launch/gdn.rs"]
mod tests;
