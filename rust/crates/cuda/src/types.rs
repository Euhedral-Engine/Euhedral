//! The types the launch planners and the operation traits share: what a planner refuses, the launch modes and the
//! device-dependent choices, and the records and workspaces a launch carries. Nothing here names a planner.

use crate::memory::DevicePtr;

/// What a planner refuses, returned instead of launching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    /// `EUHEDRAL_CUDA_INVALID_ARGUMENT`.
    InvalidArgument,
    /// `EUHEDRAL_CUDA_SIZE_OVERFLOW`.
    SizeOverflow,
    /// `EUHEDRAL_CUDA_FORMAT_MISMATCH`.
    FormatMismatch,
    /// `EUHEDRAL_CUDA_ROUTE_UNAVAILABLE`: no kernel serves the shape or the mode; the caller takes another route.
    RouteUnavailable,
}

/// The launch modes: row-exact execution, exact numerics and prompt rows (`row_exact`, `exact_numerics`, `prompt`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Modes {
    /// Every row computes as a one-row launch would.
    pub row_exact: bool,
    /// The key-ordered softmax sum and the per-element decode kernel.
    pub exact_numerics: bool,
    /// The rows are a prompt's: every operator whose kernel would change with the row count runs its multi-row route
    /// at any rows, so a row's bits do not depend on how the prompt is cut into launches (each launch starting on the
    /// 16-row grid of the attention's query tiles). Row-exact execution and exact numerics take precedence.
    pub prompt: bool,
}

/// `pointer + bytes` wrapping, never a panic.
pub(crate) fn advance(pointer: DevicePtr, bytes: u64) -> DevicePtr {
    // SAFETY: the address is only carried into a launch's arguments, never dereferenced on the host.
    unsafe { DevicePtr::from_raw(pointer.get().wrapping_add(bytes)) }
}

/// The kernel of a prompt's Gated DeltaNet recurrence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GdnPromptRecurrence {
    /// The row kernels: one serial step per row.
    #[default]
    Rows,
    /// The chunked kernels: one serial step per 16 rows. `warps` is the warps per block of the recurrence launch
    /// (1, 2, 4 or 8; the planner refuses any other) and changes placement only, never a result.
    Chunked { warps: u32 },
}

/// The launch choices that depend on the card: sized from the device, or measured on one card and set by the
/// operator. Every launch is planned here and goes through `RusteeOps`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch {
    /// Streaming multiprocessors of the device; it bounds both the skinny NVFP4 split (two blocks per one) and the NVFP4
    /// attention key splits.
    pub sm_count: u32,
    /// The grid-y of a one-row RMS norm (`kernels.rms-norm-decode-slices`).
    pub rms_norm_decode_slices: u32,
    /// The fewest keys at which the fused verifier kernel serves each count of verified rows
    /// (`kernels.fused-verify-from`).
    pub fused_verify_from: [u32; FUSED_ROWS],
    /// The recurrence kernel of a prompt (`kernels.gdn-prompt-recurrence`); other launches keep the row kernels.
    pub gdn_prompt_recurrence: GdnPromptRecurrence,
}

impl Dispatch {
    /// The defaults of the settings on a device of `sm_count` streaming multiprocessors.
    pub const fn measured(sm_count: u32) -> Self {
        Self {
            sm_count,
            rms_norm_decode_slices: DEFAULT_RMS_NORM_DECODE_SLICES,
            fused_verify_from: DEFAULT_FUSED_VERIFY_FROM,
            gdn_prompt_recurrence: GdnPromptRecurrence::Rows,
        }
    }

    /// The blocks a skinny NVFP4 launch splits over K to reach.
    pub const fn skinny_target_ctas(&self) -> u64 {
        skinny_target_ctas(self.sm_count)
    }
}

/// The verified-row counts the fused verifier table covers (0 to 8).
pub const FUSED_ROWS: usize = 9;

/// The fewest keys at which the fused verifier kernel beats the row twins, by verified rows (6 query heads per KV
/// head): the default of `kernels.fused-verify-from`, measured on an RTX 5070 Ti. Rows that fill their 8-column mma
/// tiles win from 2048 keys, the others only on longer caches; `u32::MAX` is never.
pub const DEFAULT_FUSED_VERIFY_FROM: [u32; FUSED_ROWS] =
    [u32::MAX, u32::MAX, 49152, 16384, 4096, 2048, 16384, 16384, 12288];

/// Slices of the output pass of a one-row norm: the default of `kernels.rms-norm-decode-slices`, the value chosen with the
/// sliced kernel and used on every card.
pub const DEFAULT_RMS_NORM_DECODE_SLICES: u32 = 40;

/// The blocks the native library splits a skinny launch over K to reach, on a device of `sm_count` streaming
/// multiprocessors: two per multiprocessor.
pub const fn skinny_target_ctas(sm_count: u32) -> u64 {
    2 * sm_count as u64
}

/// Device memory for the fold state of the folded prefill (`prefill_partials_bytes` bytes serve every chunk of up to
/// the rows it was sized for). A launch resets the counters it uses first, so the memory needs no initial value.
#[derive(Clone, Copy, Debug)]
pub struct Partials {
    pub ptr: DevicePtr,
    pub bytes: u64,
}

impl Partials {
    /// No memory: rows that are not a prompt's run the 32-row tile kernel; a prompt's rows the fold serves are refused.
    pub const NONE: Partials = Partials {
        ptr: DevicePtr::NULL,
        bytes: 0,
    };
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
    /// `CHUNK_ROWS` (16).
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

    /// Whether some of the three buffers are set and some are not.
    pub(crate) fn partial(&self) -> bool {
        let set = [self.state, self.query_key, self.value_z].map(|pointer| !pointer.is_null());
        set.contains(&true) && set.contains(&false)
    }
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

    /// Whether some of the three buffers are set and some are not.
    pub(crate) fn partial(&self) -> bool {
        let set = [self.state, self.alpha, self.beta].map(|pointer| !pointer.is_null());
        set.contains(&true) && set.contains(&false)
    }
}
