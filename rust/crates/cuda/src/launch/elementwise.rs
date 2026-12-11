//! The elementwise, norm and sampling launches: plain functions from a shape to the launches that run it.
//!
//! Each function pushes its [`Launch`]es into the caller's sink and allocates nothing. A shape the kernels refuse
//! returns the matching [`PlanError`]; launches already pushed stay pushed. Row-exact execution and exact numerics are
//! explicit values in [`Modes`].

use crate::DevicePtr;
use crate::kernel;
use crate::launch::catalog::{Arguments, KernelId, Launch};
use crate::types::{DEFAULT_RMS_NORM_DECODE_SLICES, Modes, PlanError, advance};

const RESIDUAL_ADD: KernelId = kernel!("euhedral_residual_add_bf16");
const SWIGLU: KernelId = kernel!("euhedral_swiglu_bf16");
const RESIDUAL_RMS_NORM: KernelId = kernel!("euhedral_residual_rms_norm_bf16");
const RESIDUAL_RMS_NORM_ROW: KernelId = kernel!("euhedral_residual_rms_norm_row_bf16");
const RMS_NORM: KernelId = kernel!("euhedral_rms_norm_bf16");
const ARGMAX: KernelId = kernel!("euhedral_argmax_bf16");
const ARGMAX_LOGPROB: KernelId = kernel!("euhedral_argmax_logprob_bf16");
const SELECTED_TOKEN: KernelId = kernel!("euhedral_selected_token");

/// The shape of `residual_add_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct ResidualAddShape {
    pub residual: DevicePtr,
    pub delta: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub width: u32,
}

/// One launch.
pub fn plan_residual_add(shape: &ResidualAddShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    if s.residual.is_null() || s.delta.is_null() || s.output.is_null() || s.rows == 0 || s.width == 0 {
        return Err(PlanError::InvalidArgument);
    }
    let count = u64::from(s.rows) * u64::from(s.width);
    if count > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.residual)
        .pointer(s.delta)
        .pointer(s.output)
        .u32(count as u32);
    sink(Launch::new(
        RESIDUAL_ADD,
        [count.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        args,
    ));
    Ok(())
}

/// The shape of `swiglu_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct SwigluShape {
    pub gate_up: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub intermediate_size: u32,
}

/// One launch.
pub fn plan_swiglu(shape: &SwigluShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let s = shape;
    if s.gate_up.is_null() || s.output.is_null() || s.rows == 0 || s.intermediate_size == 0 {
        return Err(PlanError::InvalidArgument);
    }
    let count = u64::from(s.rows) * u64::from(s.intermediate_size);
    if count > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.gate_up)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.intermediate_size);
    sink(Launch::new(
        SWIGLU,
        [count.div_ceil(256) as u32, 1, 1],
        [256, 1, 1],
        0,
        args,
    ));
    Ok(())
}

/// The shape of `residual_rms_norm_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct ResidualRmsNormShape {
    pub residual: DevicePtr,
    pub delta: DevicePtr,
    pub weight: DevicePtr,
    pub hidden: DevicePtr,
    pub normalized: DevicePtr,
    pub rows: u32,
    pub width: u32,
    pub epsilon: f32,
}

/// The residual add and RMS norm.
///
/// One row that is not a prompt's, or row-exact rows, on 16-byte aligned pointers with a width of a multiple of 8 up to
/// 8192 and relaxed numerics run the row kernel (one CTA per row); other row-exact rows run one launch per row; the rest
/// run the 128-thread kernel over all rows, a prompt's single row too (`modes.prompt`), so that a prompt's row sums in
/// one order however the prompt is cut.
pub fn plan_residual_rms_norm(
    shape: &ResidualRmsNormShape,
    modes: Modes,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let s = shape;
    let row_exact = s.rows > 1 && modes.row_exact;
    let row_kernel = !s.residual.is_null()
        && !s.delta.is_null()
        && !s.weight.is_null()
        && !s.hidden.is_null()
        && !s.normalized.is_null()
        && s.width.is_multiple_of(8)
        && s.width <= 8192
        && !modes.exact_numerics
        && (s.residual.get() | s.delta.get() | s.weight.get() | s.hidden.get() | s.normalized.get()) & 15 == 0;
    // the recursion runs before the checks below, and each row call runs them.
    if row_exact
        && !row_kernel
        && !s.residual.is_null()
        && !s.delta.is_null()
        && !s.hidden.is_null()
        && !s.normalized.is_null()
    {
        // A plan of 2^31 rows would emit 2^31 launches before failing in the arithmetic of the last ones. A plan that
        // long is never a real batch: refuse it up front.
        if s.rows > i32::MAX as u32 {
            return Err(PlanError::InvalidArgument);
        }
        return plan_rows(s, modes, sink);
    }
    if s.residual.is_null()
        || s.delta.is_null()
        || s.weight.is_null()
        || s.hidden.is_null()
        || s.normalized.is_null()
        || s.rows == 0
        || s.width == 0
        || !s.epsilon.is_finite()
        || s.epsilon < 0.0
    {
        return Err(PlanError::InvalidArgument);
    }
    if s.rows > i32::MAX as u32 || u64::from(s.rows) * u64::from(s.width) > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.residual)
        .pointer(s.delta)
        .pointer(s.weight)
        .pointer(s.hidden)
        .pointer(s.normalized)
        .u32(s.rows)
        .u32(s.width)
        .f32(s.epsilon);
    if ((s.rows == 1 && !modes.prompt) || row_exact) && row_kernel {
        let block = (s.width / 8).div_ceil(32) * 32;
        sink(Launch::new(
            RESIDUAL_RMS_NORM_ROW,
            [s.rows, 1, 1],
            [block, 1, 1],
            0,
            args,
        ));
        return Ok(());
    }
    if row_exact {
        return plan_rows(s, modes, sink);
    }
    sink(Launch::new(RESIDUAL_RMS_NORM, [s.rows, 1, 1], [128, 1, 1], 0, args));
    Ok(())
}

/// The per-row recursion of `residual_rms_norm_bf16`: each row is a call of its own on the row's slice.
fn plan_rows(s: &ResidualRmsNormShape, modes: Modes, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    let stride = u64::from(s.width) * 2;
    for row in 0..s.rows {
        let step = u64::from(row).wrapping_mul(stride);
        let one = ResidualRmsNormShape {
            residual: advance(s.residual, step),
            delta: advance(s.delta, step),
            hidden: advance(s.hidden, step),
            normalized: advance(s.normalized, step),
            rows: 1,
            ..*s
        };
        plan_residual_rms_norm(&one, modes, sink)?;
    }
    Ok(())
}

/// The shape of `rms_norm_bf16` and `…_unit_offset_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct RmsNormShape {
    pub input: DevicePtr,
    pub weight: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub width: u32,
    pub epsilon: f32,
}

/// The weight is used as it is (offset 0).
pub fn plan_rms_norm(shape: &RmsNormShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    plan_rms_norm_sliced(shape, DEFAULT_RMS_NORM_DECODE_SLICES, sink)
}

/// [`plan_rms_norm`] with `slices`, the grid-y of a one-row norm (`kernels.rms-norm-decode-slices`).
pub fn plan_rms_norm_sliced(shape: &RmsNormShape, slices: u32, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    plan_rms_norm_with_offset(shape, 0.0, slices, sink)
}

/// The weight plus one (offset 1).
pub fn plan_rms_norm_unit_offset(shape: &RmsNormShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    plan_rms_norm_unit_offset_sliced(shape, DEFAULT_RMS_NORM_DECODE_SLICES, sink)
}

/// [`plan_rms_norm_unit_offset`] with `slices`, the grid-y of a one-row norm (`kernels.rms-norm-decode-slices`).
pub fn plan_rms_norm_unit_offset_sliced(
    shape: &RmsNormShape,
    slices: u32,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    plan_rms_norm_with_offset(shape, 1.0, slices, sink)
}

/// One launch.
fn plan_rms_norm_with_offset(
    shape: &RmsNormShape,
    weight_offset: f32,
    slices: u32,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let s = shape;
    if s.input.is_null()
        || s.weight.is_null()
        || s.output.is_null()
        || s.rows == 0
        || s.width == 0
        || !s.epsilon.is_finite()
        || s.epsilon < 0.0
    {
        return Err(PlanError::InvalidArgument);
    }
    let args = Arguments::new()
        .pointer(s.input)
        .pointer(s.weight)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.width)
        .f32(s.epsilon)
        .f32(weight_offset);
    // a single row (decode) spreads its output pass over `slices`.
    let slices = if s.rows == 1 { slices } else { 1 };
    sink(Launch::new(RMS_NORM, [s.rows, slices, 1], [128, 1, 1], 0, args));
    Ok(())
}

/// The shape of `argmax_bf16` and `…_argmax_logprob_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct ArgmaxShape {
    pub logits: DevicePtr,
    pub count: u32,
    pub result: DevicePtr,
}

/// One launch.
pub fn plan_argmax(shape: &ArgmaxShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    plan_argmax_with(ARGMAX, shape, sink)
}

/// One launch.
pub fn plan_argmax_logprob(shape: &ArgmaxShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    plan_argmax_with(ARGMAX_LOGPROB, shape, sink)
}

fn plan_argmax_with(kernel: KernelId, shape: &ArgmaxShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    if shape.logits.is_null() || shape.result.is_null() || shape.count == 0 {
        return Err(PlanError::InvalidArgument);
    }
    let args = Arguments::new()
        .pointer(shape.logits)
        .u32(shape.count)
        .pointer(shape.result);
    sink(Launch::new(kernel, [1, 1, 1], [1024, 1, 1], 0, args));
    Ok(())
}

/// The shape of `selected_token`.
#[derive(Clone, Copy, Debug)]
pub struct SelectedTokenShape {
    pub key: DevicePtr,
    /// May be null (it is not checked).
    pub ids: DevicePtr,
    pub token: DevicePtr,
}

/// One launch of one thread.
pub fn plan_selected_token(shape: &SelectedTokenShape, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    if shape.key.is_null() || shape.token.is_null() {
        return Err(PlanError::InvalidArgument);
    }
    let args = Arguments::new()
        .pointer(shape.key)
        .pointer(shape.ids)
        .pointer(shape.token);
    sink(Launch::new(SELECTED_TOKEN, [1, 1, 1], [1, 1, 1], 0, args));
    Ok(())
}

/// The check of `zero_device_memory`. The zeroing is a memset of
/// `byte_size` bytes at `address`, not a kernel launch, so it plans no [`Launch`].
pub fn check_zero_device_memory(address: DevicePtr, byte_size: u64) -> Result<(), PlanError> {
    if address.is_null() || byte_size == 0 {
        return Err(PlanError::InvalidArgument);
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/launch/elementwise.rs"]
mod tests;
