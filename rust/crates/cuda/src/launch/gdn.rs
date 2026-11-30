//! The Gated DeltaNet launches: plain functions from a shape to the launches that run it.
//!
//! Each function pushes its [`Launch`]es into the caller's sink and allocates nothing. A shape the kernels refuse
//! returns the matching [`PlanError`]. Row-exact execution and exact numerics are explicit values in [`Modes`]. Where
//! the kernel computes in `u32` the arithmetic wraps here too.

use crate::DevicePtr;
use crate::kernel;
use crate::launch::catalog::{Arguments, KernelId, Launch};
use crate::launch::{Dispatch, GdnPromptRecurrence, Modes, PlanError};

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

/// What the chunked route reads of a launch besides the buffers of the row kernels: the control workspace, its size
/// and the position of the launch's first row in its sequence. The row routes ignore all of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkControl {
    /// The control workspace the chunked route writes and reads.
    pub pointer: DevicePtr,
    /// The bytes `pointer` holds.
    pub bytes: u64,
    /// The position in its sequence of the launch's first row; the chunked route takes only a multiple of
    /// [`CHUNK_ROWS`].
    pub start_row: u64,
}

impl ChunkControl {
    /// No control workspace: a launch the chunked route refuses.
    pub const NONE: ChunkControl = ChunkControl {
        pointer: DevicePtr::NULL,
        bytes: 0,
        start_row: 0,
    };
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

/// The buffers a convolution launch records its state and inputs into, for a replay: all null or all set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConvolutionRecord {
    pub state: DevicePtr,
    pub query_key: DevicePtr,
    pub value_z: DevicePtr,
}

impl ConvolutionRecord {
    /// No recording.
    pub const NONE: ConvolutionRecord = ConvolutionRecord {
        state: DevicePtr::NULL,
        query_key: DevicePtr::NULL,
        value_z: DevicePtr::NULL,
    };

    fn partial(&self) -> bool {
        let set = [self.state, self.query_key, self.value_z].map(|pointer| !pointer.is_null());
        set.contains(&true) && set.contains(&false)
    }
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

/// The buffers a recurrence launch records its state and control rows into, for a replay: all null or all set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecurrenceRecord {
    pub state: DevicePtr,
    pub alpha: DevicePtr,
    pub beta: DevicePtr,
}

impl RecurrenceRecord {
    /// No recording.
    pub const NONE: RecurrenceRecord = RecurrenceRecord {
        state: DevicePtr::NULL,
        alpha: DevicePtr::NULL,
        beta: DevicePtr::NULL,
    };

    fn partial(&self) -> bool {
        let set = [self.state, self.alpha, self.beta].map(|pointer| !pointer.is_null());
        set.contains(&true) && set.contains(&false)
    }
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
    let aligned = (s.convolved.get() | s.recurrent_state.get() | s.record.state.get()) & 15 == 0;
    let kernel = if !modes.exact_numerics && aligned && (s.rows > 1 || modes.prompt) && !modes.row_exact {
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
mod tests {
    use super::*;

    fn ptr(address: u64) -> DevicePtr {
        // SAFETY: the planner never dereferences a pointer.
        unsafe { DevicePtr::from_raw(address) }
    }

    fn one(result: Result<(), PlanError>, launches: Vec<Launch>) -> Launch {
        assert_eq!(result, Ok(()));
        assert_eq!(launches.len(), 1);
        launches[0]
    }

    fn control(rows: u32, heads: u32) -> ProjectControlShape {
        ProjectControlShape {
            input: ptr(0x100),
            a_weight: ptr(0x200),
            b_weight: ptr(0x300),
            a_log: ptr(0x400),
            dt_bias: ptr(0x500),
            alpha: ptr(0x600),
            beta: ptr(0x700),
            rows,
            width: 5120,
            heads,
        }
    }

    fn plan_control(shape: &ProjectControlShape) -> (Result<(), PlanError>, Vec<Launch>) {
        let mut launches = Vec::new();
        (plan_project_control(shape, &mut |l| launches.push(l)), launches)
    }

    #[test]
    fn project_control_tiles_from_48_rows_and_four_heads() {
        // rows >= 48 && heads % 4 == 0.
        let (result, launches) = plan_control(&control(47, 48));
        let below = one(result, launches);
        assert_eq!(below.kernel, kernel!("euhedral_gdn_project_control_fp32"));
        // rows * heads blocks of 128.
        assert_eq!((below.grid, below.block), ([47 * 48, 1, 1], [128, 1, 1]));
        assert!(below.programmatic);
        let (result, launches) = plan_control(&control(48, 48));
        let at = one(result, launches);
        assert_eq!(at.kernel, kernel!("euhedral_gdn_project_control_8x4_fp32"));
        // (48 + 7) / 8 = 6 row tiles times 48 / 4 = 12 head tiles.
        assert_eq!((at.grid, at.block), ([72, 1, 1], [128, 1, 1]));
        assert!(!at.programmatic);
        let (result, launches) = plan_control(&control(49, 48));
        let above = one(result, launches);
        // (49 + 7) / 8 = 7 tiles times 12.
        assert_eq!(
            (above.kernel, above.grid),
            (kernel!("euhedral_gdn_project_control_8x4_fp32"), [84, 1, 1])
        );
        // Heads not a multiple of 4 keep the per-row kernel at any rows.
        for heads in [47, 50, 1, 2, 3] {
            let (result, launches) = plan_control(&control(512, heads));
            let launch = one(result, launches);
            assert_eq!(launch.kernel, kernel!("euhedral_gdn_project_control_fp32"));
            assert_eq!(launch.grid, [512 * heads, 1, 1]);
        }
        let (result, launches) = plan_control(&control(512, 4));
        // 512 / 8 = 64 tiles times one head tile.
        assert_eq!(one(result, launches).grid, [64, 1, 1]);
    }

    #[test]
    fn project_control_arguments_and_errors() {
        let (_, launches) = plan_control(&control(48, 48));
        // seven pointers, rows, width, heads.
        assert_eq!(
            launches[0].args.words(),
            &[0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 48, 5120, 48]
        );
        assert_eq!(launches[0].args.sizes(), &[8, 8, 8, 8, 8, 8, 8, 4, 4, 4]);
        // rows * heads is checked against i32::MAX, which 2^31 - 1 meets and 2^31 exceeds.
        let (result, launches) = plan_control(&control(1, i32::MAX as u32));
        assert_eq!(result, Ok(()));
        assert_eq!(launches[0].kernel, kernel!("euhedral_gdn_project_control_fp32"));
        let (result, launches) = plan_control(&control(2, 1 << 30));
        assert_eq!((result, launches.len()), (Err(PlanError::SizeOverflow), 0));
        let (result, _) = plan_control(&control(1, 1 << 31));
        assert_eq!(result, Err(PlanError::SizeOverflow));
        for bad in [
            ProjectControlShape {
                input: DevicePtr::NULL,
                ..control(1, 1)
            },
            ProjectControlShape {
                a_weight: DevicePtr::NULL,
                ..control(1, 1)
            },
            ProjectControlShape {
                b_weight: DevicePtr::NULL,
                ..control(1, 1)
            },
            ProjectControlShape {
                a_log: DevicePtr::NULL,
                ..control(1, 1)
            },
            ProjectControlShape {
                dt_bias: DevicePtr::NULL,
                ..control(1, 1)
            },
            ProjectControlShape {
                alpha: DevicePtr::NULL,
                ..control(1, 1)
            },
            ProjectControlShape {
                beta: DevicePtr::NULL,
                ..control(1, 1)
            },
            control(0, 1),
            control(1, 0),
            ProjectControlShape {
                width: 0,
                ..control(1, 1)
            },
        ] {
            let (result, launches) = plan_control(&bad);
            assert_eq!((result, launches.len()), (Err(PlanError::InvalidArgument), 0));
        }
    }

    fn conv(rows: u32, qk: u32, value: u32) -> ConvolutionShape {
        ConvolutionShape {
            query_key: ptr(0x100),
            value_z: ptr(0x200),
            weights: ptr(0x300),
            state: ptr(0x400),
            output: ptr(0x500),
            rows,
            query_key_width: qk,
            value_width: value,
            convolution_width: qk.wrapping_add(value),
            kernel_size: 4,
            record: ConvolutionRecord::NONE,
        }
    }

    fn plan_conv(shape: &ConvolutionShape) -> (Result<(), PlanError>, Vec<Launch>) {
        let mut launches = Vec::new();
        (plan_convolution(shape, &mut |l| launches.push(l)), launches)
    }

    #[test]
    fn convolution_grid_wraps_in_u32() {
        // The grid is `(rows + 31) / 32` in u32: the last 31 row counts wrap to a grid of zero rows.
        for (rows, grid_y) in [
            (u32::MAX - 31, 134_217_727),
            (u32::MAX - 30, 0),
            (u32::MAX, 0),
            (u32::MAX - 32, 134_217_727),
        ] {
            let (result, launches) = plan_conv(&conv(rows, 127, 1));
            assert_eq!(one(result, launches).grid, [1, grid_y, 1], "rows {rows}");
        }
        // The same for the channel count: `(channels + 127) / 128`.
        let (result, launches) = plan_conv(&conv(1, u32::MAX - 6, 1));
        assert_eq!(one(result, launches).grid, [0, 1, 1]);
        // The two widths add in u32: a pair that wraps matches a convolution width that wrapped.
        let (result, launches) = plan_conv(&conv(1, u32::MAX - 10, 20));
        assert_eq!(one(result, launches).grid, [1, 1, 1]);
    }

    #[test]
    fn convolution_grid_is_channels_by_row_blocks() {
        // ((channels + 127) / 128, (rows + 31) / 32) of 128 threads.
        for (rows, channels, grid) in [
            (1, 128, [1, 1]),
            (32, 129, [2, 1]),
            (33, 10240, [80, 2]),
            (64, 8192 + 2048, [80, 2]),
            (65, 2, [1, 3]),
        ] {
            let (result, launches) = plan_conv(&conv(rows, channels - 1, 1));
            let launch = one(result, launches);
            assert_eq!(launch.kernel, kernel!("euhedral_gdn_convolution_bf16"));
            assert_eq!(launch.grid, [grid[0], grid[1], 1], "rows {rows} channels {channels}");
            assert_eq!(launch.block, [128, 1, 1]);
            assert!(launch.programmatic);
        }
        let (_, launches) = plan_conv(&conv(7, 2048, 6144));
        // five pointers, rows, the three widths, the kernel size, the three record pointers.
        assert_eq!(
            launches[0].args.words(),
            &[0x100, 0x200, 0x300, 0x400, 0x500, 7, 2048, 6144, 8192, 4, 0, 0, 0]
        );
        assert_eq!(launches[0].args.sizes(), &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 8, 8, 8]);
    }

    #[test]
    fn convolution_records_all_three_buffers_or_none() {
        let record = ConvolutionRecord {
            state: ptr(0x600),
            query_key: ptr(0x700),
            value_z: ptr(0x800),
        };
        let (result, launches) = plan_conv(&ConvolutionShape {
            record,
            ..conv(7, 2048, 6144)
        });
        let launch = one(result, launches);
        assert_eq!(launch.args.words()[10..], [0x600, 0x700, 0x800]);
        for partial in [
            ConvolutionRecord {
                state: DevicePtr::NULL,
                ..record
            },
            ConvolutionRecord {
                query_key: DevicePtr::NULL,
                ..record
            },
            ConvolutionRecord {
                value_z: DevicePtr::NULL,
                ..record
            },
        ] {
            let (result, launches) = plan_conv(&ConvolutionShape {
                record: partial,
                ..conv(7, 2048, 6144)
            });
            assert_eq!((result, launches.len()), (Err(PlanError::InvalidArgument), 0));
        }
    }

    #[test]
    fn convolution_validation() {
        // The width test is a u32 sum: 2^31 + 2^31 wraps to 0, which the stated width 0 matches.
        let wrapped = ConvolutionShape {
            query_key_width: 1 << 31,
            value_width: 1 << 31,
            convolution_width: 0,
            ..conv(1, 1, 1)
        };
        let (result, launches) = plan_conv(&wrapped);
        let launch = one(result, launches);
        // (0 + 127) / 128 blocks in x.
        assert_eq!(launch.grid, [0, 1, 1]);
        for size in [0, 1] {
            let (result, _) = plan_conv(&ConvolutionShape {
                kernel_size: size,
                ..conv(1, 1, 1)
            });
            assert_eq!(result, Err(PlanError::InvalidArgument), "kernel size {size}");
        }
        for size in [2, 31, 32] {
            assert_eq!(
                plan_conv(&ConvolutionShape {
                    kernel_size: size,
                    ..conv(1, 1, 1)
                })
                .0,
                Ok(())
            );
        }
        assert_eq!(
            plan_conv(&ConvolutionShape {
                kernel_size: 33,
                ..conv(1, 1, 1)
            })
            .0,
            Err(PlanError::InvalidArgument)
        );
        for bad in [
            ConvolutionShape {
                convolution_width: 3,
                ..conv(1, 1, 1)
            },
            ConvolutionShape {
                query_key: DevicePtr::NULL,
                ..conv(1, 1, 1)
            },
            ConvolutionShape {
                value_z: DevicePtr::NULL,
                ..conv(1, 1, 1)
            },
            ConvolutionShape {
                weights: DevicePtr::NULL,
                ..conv(1, 1, 1)
            },
            ConvolutionShape {
                state: DevicePtr::NULL,
                ..conv(1, 1, 1)
            },
            ConvolutionShape {
                output: DevicePtr::NULL,
                ..conv(1, 1, 1)
            },
            conv(0, 1, 1),
            ConvolutionShape {
                query_key_width: 0,
                convolution_width: 1,
                ..conv(1, 1, 1)
            },
            ConvolutionShape {
                value_width: 0,
                convolution_width: 1,
                ..conv(1, 1, 1)
            },
        ] {
            let (result, launches) = plan_conv(&bad);
            assert_eq!((result, launches.len()), (Err(PlanError::InvalidArgument), 0));
        }
    }

    fn recurrence(rows: u32) -> RecurrenceShape {
        RecurrenceShape {
            convolved: ptr(0x1000),
            alpha: ptr(0x2008),
            beta: ptr(0x3008),
            recurrent_state: ptr(0x4000),
            output: ptr(0x5008),
            rows,
            key_heads: 16,
            value_heads: 48,
            key_head_dim: 128,
            value_head_dim: 128,
            output_scale: 0.088_388_35,
            record: RecurrenceRecord::NONE,
            control: DevicePtr::NULL,
            control_bytes: 0,
            start_row: 0,
        }
    }

    fn plan_rec(
        shape: &RecurrenceShape,
        row_exact: bool,
        exact_numerics: bool,
    ) -> (Result<(), PlanError>, Vec<Launch>) {
        let mut launches = Vec::new();
        let modes = Modes {
            row_exact,
            exact_numerics,
            prompt: false,
        };
        (
            plan_recurrence(shape, modes, &Dispatch::measured(70), &mut |l| launches.push(l)),
            launches,
        )
    }

    const C8: KernelId = kernel!("euhedral_gdn_recurrence_c8_bf16");
    const WARP: KernelId = kernel!("euhedral_gdn_recurrence_bf16");

    #[test]
    fn recurrence_c8_conditions_each_flipped_alone() {
        let kernel_of = |shape: &RecurrenceShape, row_exact, exact| {
            let (result, launches) = plan_rec(shape, row_exact, exact);
            one(result, launches).kernel
        };
        // not exact, aligned, rows > 1, not row-exact: all four give c8.
        assert_eq!(kernel_of(&recurrence(2), false, false), C8);
        assert_eq!(kernel_of(&recurrence(1000), false, false), C8);
        // Each flipped alone gives the warp kernel.
        assert_eq!(kernel_of(&recurrence(1), false, false), WARP);
        assert_eq!(kernel_of(&recurrence(2), true, false), WARP);
        assert_eq!(kernel_of(&recurrence(2), false, true), WARP);
        let shape = RecurrenceShape {
            convolved: ptr(0x1008),
            ..recurrence(2)
        };
        assert_eq!(kernel_of(&shape, false, false), WARP);
        let record = |state| RecurrenceRecord {
            state: ptr(state),
            alpha: ptr(0x7000),
            beta: ptr(0x8000),
        };
        let shape = RecurrenceShape {
            record: record(0x6000),
            ..recurrence(2)
        };
        assert_eq!(kernel_of(&shape, false, false), C8);
        let shape = RecurrenceShape {
            record: record(0x6008),
            ..recurrence(2)
        };
        assert_eq!(kernel_of(&shape, false, false), WARP);
        let shape = RecurrenceShape {
            recurrent_state: ptr(0x4004),
            ..recurrence(2)
        };
        assert_eq!(kernel_of(&shape, false, false), WARP);
        // Only those two pointers are tested: the others may be unaligned.
        assert_eq!(recurrence(2).alpha.get() & 15, 8);
        assert_eq!(kernel_of(&recurrence(2), false, false), C8);
    }

    #[test]
    fn a_prompts_rows_take_c8_at_any_count_unless_row_exact_or_exact() {
        let kernel_of = |rows: u32, row_exact: bool, exact_numerics: bool| {
            let modes = Modes {
                row_exact,
                exact_numerics,
                prompt: true,
            };
            let mut launches = Vec::new();
            let result = plan_recurrence(&recurrence(rows), modes, &Dispatch::measured(70), &mut |l| {
                launches.push(l)
            });
            one(result, launches).kernel
        };
        assert_eq!(kernel_of(1, false, false), C8);
        assert_eq!(kernel_of(2, false, false), C8);
        assert_eq!(kernel_of(1, true, false), WARP);
        assert_eq!(kernel_of(1, false, true), WARP);
        let unaligned = RecurrenceShape {
            convolved: ptr(0x1008),
            ..recurrence(1)
        };
        let mut launches = Vec::new();
        let modes = Modes {
            prompt: true,
            ..Modes::default()
        };
        let result = plan_recurrence(&unaligned, modes, &Dispatch::measured(70), &mut |l| launches.push(l));
        assert_eq!(one(result, launches).kernel, WARP);
    }

    #[test]
    fn recurrence_records_all_three_buffers_or_none() {
        let record = RecurrenceRecord {
            state: ptr(0x6000),
            alpha: ptr(0x7000),
            beta: ptr(0x8000),
        };
        for rows in [1, 2] {
            let (result, launches) = plan_rec(
                &RecurrenceShape {
                    record,
                    ..recurrence(rows)
                },
                false,
                false,
            );
            let launch = one(result, launches);
            assert_eq!(launch.args.words()[11..], [0x6000, 0x7000, 0x8000]);
        }
        for partial in [
            RecurrenceRecord {
                state: DevicePtr::NULL,
                ..record
            },
            RecurrenceRecord {
                alpha: DevicePtr::NULL,
                ..record
            },
            RecurrenceRecord {
                beta: DevicePtr::NULL,
                ..record
            },
        ] {
            let (result, launches) = plan_rec(
                &RecurrenceShape {
                    record: partial,
                    ..recurrence(2)
                },
                false,
                false,
            );
            assert_eq!((result, launches.len()), (Err(PlanError::InvalidArgument), 0));
        }
    }

    #[test]
    fn recurrence_grid_arguments_and_errors() {
        let (result, launches) = plan_rec(&recurrence(2), false, false);
        let launch = one(result, launches);
        // 48 * 128 / 8 = 768 blocks of 32 threads.
        assert_eq!((launch.grid, launch.block), ([768, 1, 1], [32, 1, 1]));
        assert!(launch.programmatic);
        // five pointers, five u32, the output scale's bits, the three record pointers.
        assert_eq!(
            launch.args.words()[..10],
            [0x1000, 0x2008, 0x3008, 0x4000, 0x5008, 2, 16, 48, 128, 128]
        );
        assert_eq!(launch.args.sizes(), &[8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 8, 8, 8]);
        assert_eq!(launch.args.words()[10], u64::from(0.088_388_35f32.to_bits()));
        assert_eq!(launch.args.words()[11..], [0, 0, 0]);
        assert_eq!(launch.args.f32_at(10), Some(0.088_388_35));
        // The warp kernel has the same grid and arguments.
        let (_, warp) = plan_rec(&recurrence(1), false, false);
        assert_eq!(warp[0].grid, [768, 1, 1]);
        // value_heads * 128 must fit in u32: 2^25 heads is 2^32, 2^25 - 8 is not.
        let heads = (1u32 << 25) - 8;
        let (result, launches) = plan_rec(
            &RecurrenceShape {
                value_heads: heads,
                key_heads: 1,
                ..recurrence(1)
            },
            false,
            false,
        );
        assert_eq!(one(result, launches).grid, [(heads as u64 * 128 / 8) as u32, 1, 1]);
        let (result, launches) = plan_rec(
            &RecurrenceShape {
                value_heads: 1 << 25,
                key_heads: 1,
                ..recurrence(1)
            },
            false,
            false,
        );
        assert_eq!((result, launches.len()), (Err(PlanError::SizeOverflow), 0));
        for bad in [
            RecurrenceShape {
                convolved: DevicePtr::NULL,
                ..recurrence(1)
            },
            RecurrenceShape {
                alpha: DevicePtr::NULL,
                ..recurrence(1)
            },
            RecurrenceShape {
                beta: DevicePtr::NULL,
                ..recurrence(1)
            },
            RecurrenceShape {
                recurrent_state: DevicePtr::NULL,
                ..recurrence(1)
            },
            RecurrenceShape {
                output: DevicePtr::NULL,
                ..recurrence(1)
            },
            recurrence(0),
            RecurrenceShape {
                key_heads: 0,
                ..recurrence(1)
            },
            RecurrenceShape {
                value_heads: 0,
                ..recurrence(1)
            },
            RecurrenceShape {
                value_heads: 50,
                ..recurrence(1)
            },
            RecurrenceShape {
                key_head_dim: 64,
                ..recurrence(1)
            },
            RecurrenceShape {
                value_head_dim: 64,
                ..recurrence(1)
            },
            RecurrenceShape {
                output_scale: 0.0,
                ..recurrence(1)
            },
            RecurrenceShape {
                output_scale: -1.0,
                ..recurrence(1)
            },
            RecurrenceShape {
                output_scale: f32::NAN,
                ..recurrence(1)
            },
            RecurrenceShape {
                output_scale: f32::INFINITY,
                ..recurrence(1)
            },
        ] {
            let (result, launches) = plan_rec(&bad, false, false);
            assert_eq!((result, launches.len()), (Err(PlanError::InvalidArgument), 0));
        }
    }

    fn gated(rows: u32, heads: u32) -> GatedRmsNormShape {
        GatedRmsNormShape {
            recurrent: ptr(0x100),
            value_z: ptr(0x200),
            norm_weight: ptr(0x300),
            output: ptr(0x400),
            rows,
            value_heads: heads,
            head_dim: 128,
            epsilon: 1e-6,
        }
    }

    fn plan_gated(shape: &GatedRmsNormShape) -> (Result<(), PlanError>, Vec<Launch>) {
        let mut launches = Vec::new();
        (plan_gated_rms_norm(shape, &mut |l| launches.push(l)), launches)
    }

    #[test]
    fn gated_rms_norm_grid_arguments_and_errors() {
        let (result, launches) = plan_gated(&gated(5, 48));
        let launch = one(result, launches);
        // rows * heads blocks of 128.
        assert_eq!(launch.kernel, kernel!("euhedral_gdn_gated_rms_norm_bf16"));
        assert_eq!((launch.grid, launch.block), ([240, 1, 1], [128, 1, 1]));
        // four pointers, rows, heads, dim, epsilon's bits.
        assert_eq!(
            launch.args.words(),
            &[0x100, 0x200, 0x300, 0x400, 5, 48, 128, u64::from(1e-6f32.to_bits())]
        );
        assert_eq!(launch.args.sizes(), &[8, 8, 8, 8, 4, 4, 4, 4]);
        // 65536 * 65535 fits, 65536 * 65536 does not.
        let (result, launches) = plan_gated(&gated(65536, 65535));
        assert_eq!(one(result, launches).grid, [4_294_901_760, 1, 1]);
        assert_eq!(plan_gated(&gated(65536, 65536)).0, Err(PlanError::SizeOverflow));
        assert_eq!(
            plan_gated(&GatedRmsNormShape {
                epsilon: 0.0,
                ..gated(1, 1)
            })
            .0,
            Ok(())
        );
        for bad in [
            GatedRmsNormShape {
                recurrent: DevicePtr::NULL,
                ..gated(1, 1)
            },
            GatedRmsNormShape {
                value_z: DevicePtr::NULL,
                ..gated(1, 1)
            },
            GatedRmsNormShape {
                norm_weight: DevicePtr::NULL,
                ..gated(1, 1)
            },
            GatedRmsNormShape {
                output: DevicePtr::NULL,
                ..gated(1, 1)
            },
            gated(0, 1),
            gated(1, 0),
            GatedRmsNormShape {
                head_dim: 64,
                ..gated(1, 1)
            },
            GatedRmsNormShape {
                epsilon: f32::NAN,
                ..gated(1, 1)
            },
            GatedRmsNormShape {
                epsilon: -1.0,
                ..gated(1, 1)
            },
        ] {
            let (result, launches) = plan_gated(&bad);
            assert_eq!((result, launches.len()), (Err(PlanError::InvalidArgument), 0));
        }
    }

    const PREPARE: KernelId = kernel!("euhedral_gdn_chunk_prepare_bf16");
    const CHUNKED: KernelId = kernel!("euhedral_gdn_chunk_recurrence_bf16");

    const PROMPT: Modes = Modes {
        row_exact: false,
        exact_numerics: false,
        prompt: true,
    };

    fn chunked(warps: u32) -> Dispatch {
        Dispatch {
            gdn_prompt_recurrence: GdnPromptRecurrence::Chunked { warps },
            ..Dispatch::measured(70)
        }
    }

    /// A shape the chunked route takes: 48 value heads over 16 key heads, aligned, on the grid, with a whole control.
    fn chunked_shape(rows: u32) -> RecurrenceShape {
        RecurrenceShape {
            control: ptr(0x10000),
            control_bytes: control_bytes(rows, 48).unwrap(),
            start_row: 32,
            alpha: ptr(0x2004),
            beta: ptr(0x3004),
            output: ptr(0x5002),
            ..recurrence(rows)
        }
    }

    fn plan_with(shape: &RecurrenceShape, modes: Modes, dispatch: &Dispatch) -> (Result<(), PlanError>, Vec<Launch>) {
        let mut launches = Vec::new();
        (
            plan_recurrence(shape, modes, dispatch, &mut |l| launches.push(l)),
            launches,
        )
    }

    fn refused(shape: &RecurrenceShape, error: PlanError) {
        let (result, launches) = plan_with(shape, PROMPT, &chunked(4));
        assert_eq!((result, launches.len()), (Err(error), 0));
    }

    #[test]
    fn chunked_route_refuses_an_off_grid_start_row() {
        for start_row in [1, 15, 17, 4097] {
            refused(
                &RecurrenceShape {
                    start_row,
                    ..chunked_shape(64)
                },
                PlanError::InvalidArgument,
            );
        }
        let (result, launches) = plan_with(
            &RecurrenceShape {
                start_row: 0,
                ..chunked_shape(64)
            },
            PROMPT,
            &chunked(4),
        );
        assert_eq!((result, launches.len()), (Ok(()), 2));
    }

    #[test]
    fn chunked_route_refuses_a_null_control() {
        refused(
            &RecurrenceShape {
                control: DevicePtr::NULL,
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
    }

    #[test]
    fn chunked_route_refuses_a_control_smaller_than_one_block_per_chunk_and_head() {
        let shape = chunked_shape(17);
        assert_eq!(shape.control_bytes, 2 * 48 * 3328);
        refused(
            &RecurrenceShape {
                control_bytes: shape.control_bytes - 1,
                ..shape
            },
            PlanError::InvalidArgument,
        );
        // 208 bytes per row per head is too small for a launch that is not a multiple of 16 rows.
        refused(
            &RecurrenceShape {
                control_bytes: 17 * 48 * 208,
                ..shape
            },
            PlanError::InvalidArgument,
        );
        let (result, launches) = plan_with(&shape, PROMPT, &chunked(4));
        assert_eq!((result, launches.len()), (Ok(()), 2));
    }

    #[test]
    fn chunked_route_refuses_an_unaligned_control() {
        refused(
            &RecurrenceShape {
                control: ptr(0x10008),
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
    }

    #[test]
    fn chunked_route_refuses_an_unaligned_convolved() {
        refused(
            &RecurrenceShape {
                convolved: ptr(0x1008),
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
    }

    #[test]
    fn chunked_route_refuses_an_unaligned_state() {
        refused(
            &RecurrenceShape {
                recurrent_state: ptr(0x4008),
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
    }

    #[test]
    fn chunked_route_refuses_an_unaligned_output() {
        refused(
            &RecurrenceShape {
                output: ptr(0x5001),
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
    }

    #[test]
    fn chunked_route_refuses_an_unaligned_alpha_or_beta() {
        refused(
            &RecurrenceShape {
                alpha: ptr(0x2002),
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
        refused(
            &RecurrenceShape {
                beta: ptr(0x3002),
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
    }

    #[test]
    fn chunked_route_refuses_a_recording_launch() {
        let record = RecurrenceRecord {
            state: ptr(0x6000),
            alpha: ptr(0x7000),
            beta: ptr(0x8000),
        };
        refused(
            &RecurrenceShape {
                record,
                ..chunked_shape(64)
            },
            PlanError::InvalidArgument,
        );
    }

    #[test]
    fn chunked_route_refuses_more_than_eight_value_heads_per_key_head() {
        let shape = |value_heads| RecurrenceShape {
            key_heads: 1,
            value_heads,
            control_bytes: control_bytes(64, value_heads).unwrap(),
            ..chunked_shape(64)
        };
        refused(&shape(9), PlanError::InvalidArgument);
        let (result, launches) = plan_with(&shape(8), PROMPT, &chunked(4));
        assert_eq!((result, launches.len()), (Ok(()), 2));
    }

    #[test]
    fn chunked_route_refuses_warps_other_than_1_2_4_8() {
        for warps in [0, 3, 5, 6, 7, 9, 16, u32::MAX] {
            let (result, launches) = plan_with(&chunked_shape(64), PROMPT, &chunked(warps));
            assert_eq!(
                (result, launches.len()),
                (Err(PlanError::InvalidArgument), 0),
                "warps {warps}"
            );
        }
    }

    #[test]
    fn chunked_route_refuses_a_grid_that_overflows_u32() {
        // 2^28 chunks of 16 key heads is 2^32 prepare blocks.
        let shape = RecurrenceShape {
            control_bytes: u64::MAX,
            ..chunked_shape(u32::MAX)
        };
        refused(&shape, PlanError::SizeOverflow);
    }

    #[test]
    fn chunked_route_refuses_a_control_size_that_overflows_64_bits() {
        // 2^28 chunks of 2^25 - 8 value heads of 3,328 bytes is more than 2^64; the grids themselves fit u32.
        assert_eq!(control_bytes(u32::MAX, (1 << 25) - 8), None);
        let shape = RecurrenceShape {
            key_heads: ((1 << 25) - 8) / 8,
            value_heads: (1 << 25) - 8,
            control_bytes: u64::MAX,
            ..chunked_shape(u32::MAX)
        };
        refused(&shape, PlanError::SizeOverflow);
    }

    #[test]
    fn the_row_routes_ignore_what_only_the_chunked_route_needs() {
        // The same inputs the chunked route refuses, under every route that is not it.
        let bad = RecurrenceShape {
            control: DevicePtr::NULL,
            control_bytes: 0,
            start_row: 7,
            ..chunked_shape(64)
        };
        let route = [
            (PROMPT, Dispatch::measured(70)),
            (
                Modes {
                    row_exact: true,
                    ..PROMPT
                },
                chunked(4),
            ),
            (
                Modes {
                    exact_numerics: true,
                    ..PROMPT
                },
                chunked(4),
            ),
            (Modes::default(), chunked(4)),
            (
                Modes {
                    prompt: true,
                    row_exact: true,
                    exact_numerics: true,
                },
                chunked(3),
            ),
        ];
        for (modes, dispatch) in route {
            let (result, launches) = plan_with(&bad, modes, &dispatch);
            assert_ne!(one(result, launches).kernel, CHUNKED);
        }
    }

    #[test]
    fn the_route_is_chunked_only_for_a_prompt_that_is_neither_row_exact_nor_exact_under_chunked() {
        for bits in 0..16u32 {
            let modes = Modes {
                row_exact: bits & 1 != 0,
                exact_numerics: bits & 2 != 0,
                prompt: bits & 4 != 0,
            };
            let dispatch = if bits & 8 != 0 {
                chunked(4)
            } else {
                Dispatch::measured(70)
            };
            let (result, launches) = plan_with(&chunked_shape(64), modes, &dispatch);
            assert_eq!(result, Ok(()), "bits {bits}");
            let takes_chunked = modes.prompt && !modes.row_exact && !modes.exact_numerics && bits & 8 != 0;
            let kernels: Vec<_> = launches.iter().map(|l| l.kernel).collect();
            if takes_chunked {
                assert_eq!(kernels, [PREPARE, CHUNKED], "bits {bits}");
            } else {
                assert_eq!(kernels.len(), 1, "bits {bits}");
                assert!(kernels[0] == C8 || kernels[0] == WARP, "bits {bits}");
            }
        }
    }

    #[test]
    fn a_one_row_prompt_launch_takes_the_chunked_route() {
        let (result, launches) = plan_with(&chunked_shape(1), PROMPT, &chunked(4));
        assert_eq!(result, Ok(()));
        assert_eq!(
            launches.iter().map(|l| l.kernel).collect::<Vec<_>>(),
            [PREPARE, CHUNKED]
        );
        assert_eq!(launches[0].grid, [16, 1, 1]);
        // A one-row launch that is not a prompt keeps the warp kernel.
        let (result, launches) = plan_with(&chunked_shape(1), Modes::default(), &chunked(4));
        assert_eq!(one(result, launches).kernel, WARP);
    }

    #[test]
    fn the_chunked_launches_have_the_grid_block_and_shared_bytes_of_each_warp_count() {
        // (warps, recurrence blocks, recurrence shared bytes): 48 * 8 / W blocks, 2 * (11520 + 512 W) bytes.
        for (warps, blocks, shared) in [(1, 384, 24_064), (2, 192, 25_088), (4, 96, 27_136), (8, 48, 31_232)] {
            for rows in [1u32, 16, 17, 2048] {
                let shape = chunked_shape(rows);
                let (result, launches) = plan_with(&shape, PROMPT, &chunked(warps));
                assert_eq!(result, Ok(()));
                let [prepare, recurrence] = launches[..] else {
                    panic!("two launches expected")
                };
                let chunks = rows.div_ceil(16);
                assert_eq!(prepare.kernel, PREPARE);
                assert_eq!(
                    (prepare.grid, prepare.block, prepare.shared_bytes),
                    ([chunks * 16, 1, 1], [256, 1, 1], 0)
                );
                assert_eq!(recurrence.kernel, CHUNKED);
                assert_eq!(
                    (recurrence.grid, recurrence.block, recurrence.shared_bytes),
                    ([blocks, 1, 1], [32 * warps, 1, 1], shared),
                    "warps {warps}"
                );
                // Both launches carry the rows and heads the other one sees, and the same control block.
                assert_eq!(prepare.args.words()[3], shape.control.get());
                assert_eq!(recurrence.args.words()[1], shape.control.get());
                assert_eq!(prepare.args.words()[4..7], recurrence.args.words()[4..7]);
                assert_eq!(prepare.args.words()[4..7], [u64::from(rows), 16, 48]);
                assert_eq!(prepare.args.f32_at(7), Some(0.088_388_35));
                assert!(!prepare.programmatic && !recurrence.programmatic);
            }
        }
    }

    #[test]
    fn the_chunked_recurrence_shared_bytes_fit_the_catalog_opt_in() {
        let opt_in = CHUNK_RECURRENCE.spec().shared_opt_in_bytes;
        for warps in [1, 2, 4, 8] {
            assert!(chunk_recurrence_shared_bytes(warps) <= opt_in);
        }
        assert_eq!(chunk_recurrence_shared_bytes(8), opt_in);
    }

    #[test]
    fn under_rows_the_launches_are_the_same_whatever_the_control_fields_hold() {
        for modes in [PROMPT, Modes::default()] {
            let (result, launches) = plan_with(&recurrence(64), modes, &Dispatch::measured(70));
            let expected = one(result, launches);
            let (result, launches) = plan_with(&chunked_shape(64), modes, &Dispatch::measured(70));
            let with_control = one(result, launches);
            assert_eq!(expected.kernel, C8);
            assert_eq!(
                (expected.grid, expected.block, expected.shared_bytes),
                (with_control.grid, with_control.block, with_control.shared_bytes)
            );
        }
    }
}
