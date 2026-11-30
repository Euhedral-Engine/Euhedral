//! Kernel launches as data: the catalog of every kernel the Rust engine launches, and the families that plan them.

pub mod attention;
pub mod catalog;
pub mod dflash;
pub mod elementwise;
pub mod embedding;
pub mod gdn;
pub mod load;
pub mod nvfp4;
pub mod ops;
pub mod q3;
pub mod queue;
pub mod table;

use crate::DevicePtr;
use crate::launch::attention::{DEFAULT_FUSED_VERIFY_FROM, FUSED_ROWS};
use crate::launch::elementwise::DEFAULT_RMS_NORM_DECODE_SLICES;
use crate::launch::nvfp4::skinny_target_ctas;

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
