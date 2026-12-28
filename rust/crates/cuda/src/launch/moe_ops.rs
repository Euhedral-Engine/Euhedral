//! The launches of the mixture of experts: the router, the shared expert's SwiGLU, the
//! per-expert gate-up and down kernels, the ordered combine and the finish.
//! Each refuses what its kernel cannot take, with the value in the message, and returns the [`Launch`] without queueing it.

use crate::DevicePtr;
use crate::flash_error::FlashError;
use crate::launch::flash_kernels::Qwen4Kernel;
use crate::launch::flash_ops::{aligned, blocks, positive};
use crate::shapes::{KernelArguments, Launch};

/// The block of the element-wise kernels, the router and the finish.
const WIDE_BLOCK: u32 = 256;
/// The block of the expert kernels.
const EXPERT_BLOCK: u32 = 128;
/// Output columns of one block of the gate-up kernel, rows of one block of the down kernel.
const GATE_UP_COLUMNS: u32 = 32;
const DOWN_ROWS: u32 = 128;
/// The most experts the router's per-row selection takes, and the most it picks.
pub const ROUTER_MAX_EXPERTS: u32 = 1024;
pub const ROUTER_MAX_TOP_K: u32 = 16;
/// The row alignment the expert kernels need of every activation, scratch and output address.
pub const EXPERT_ALIGNMENT: u64 = 16;

/// Shapes and record offsets of an expert record: `gate_up` `[2 * inter][hidden]` at `gate_up_offset`, `down`
/// `[hidden][inter]` at `down_offset`, both complete NVFP4 tensors (`ExpertOps.Geometry`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertGeometry {
    hidden: u32,
    inter: u32,
    gate_up_offset: u32,
    down_offset: u32,
}

impl ExpertGeometry {
    /// Refuses extents that are not positive multiples of 128 (`inter` of 32 for the gate-up columns and `hidden` of
    /// 128 for the down rows), offsets that are not multiples of 256, and offsets past 32 bits.
    pub fn new(hidden: u32, inter: u32, gate_up_offset: u64, down_offset: u64) -> Result<Self, FlashError> {
        const OP: &str = "expert geometry";
        positive(OP, &[("hidden", hidden), ("inter", inter)])?;
        if !hidden.is_multiple_of(128) || !inter.is_multiple_of(128) {
            return Err(FlashError::refused(
                OP,
                format!("hidden and inter must be multiples of 128, got {hidden}, {inter}"),
            ));
        }
        let offset = |name: &str, value: u64| {
            u32::try_from(value)
                .ok()
                .filter(|value| value.is_multiple_of(256))
                .ok_or_else(|| {
                    FlashError::refused(
                        OP,
                        format!("{name} offset {value} is not a 256-byte aligned 32-bit offset"),
                    )
                })
        };
        Ok(Self {
            hidden,
            inter,
            gate_up_offset: offset("gate_up", gate_up_offset)?,
            down_offset: offset("down", down_offset)?,
        })
    }

    /// Flash-Next's experts: 2560 hidden, 640 intermediate, `gate_up` at 0 and `down` at 1,843,456.
    pub fn flash_next() -> Self {
        Self {
            hidden: 2560,
            inter: 640,
            gate_up_offset: 0,
            down_offset: 1_843_456,
        }
    }

    pub fn hidden(&self) -> u32 {
        self.hidden
    }

    pub fn inter(&self) -> u32 {
        self.inter
    }

    pub fn gate_up_offset(&self) -> u64 {
        u64::from(self.gate_up_offset)
    }

    pub fn down_offset(&self) -> u64 {
        u64::from(self.down_offset)
    }

    /// The bytes of `act` for `pairs` pairs, which is where `weighted` starts (`ExpertOps.Scratch`).
    pub fn weighted_offset(&self, pairs: u32) -> u64 {
        (2 * u64::from(pairs) * u64::from(self.inter)).next_multiple_of(EXPERT_ALIGNMENT)
    }

    /// The device scratch of a block of at most `max_pairs` pairs: `act` `[pairs][inter]`, then `weighted`
    /// `[pairs][hidden]`, both BF16 and 16-byte aligned.
    pub fn scratch_bytes(&self, max_pairs: u32) -> u64 {
        self.weighted_offset(max_pairs)
            + (2 * u64::from(max_pairs) * u64::from(self.hidden)).next_multiple_of(EXPERT_ALIGNMENT)
    }
}

/// The device addresses of one planned block's description, as an expert kernel reads them: the slot table, the first
/// item of the expert and how many it has, and the pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertItems {
    pub slots: DevicePtr,
    pub items: DevicePtr,
    pub item_count: u32,
    pub pairs: DevicePtr,
}

/// The router (`MoeOps.router`): the `k` experts of each of `rows` rows from the BF16 `logits`, as `ids` (int32) and
/// `weights` (BF16 bits), `rows` x `k` each.
pub fn router(
    logits: DevicePtr,
    ids: DevicePtr,
    weights: DevicePtr,
    rows: u32,
    experts: u32,
    k: u32,
) -> Result<Launch, FlashError> {
    const OP: &str = "router";
    positive(OP, &[("rows", rows), ("experts", experts), ("k", k)])?;
    if experts > ROUTER_MAX_EXPERTS || k > ROUTER_MAX_TOP_K || k > experts {
        return Err(FlashError::refused(
            OP,
            format!(
                "router shape {rows} x {experts} top {k}: at most {ROUTER_MAX_EXPERTS} experts and {ROUTER_MAX_TOP_K} picks, never more than the experts"
            ),
        ));
    }
    Ok(Qwen4Kernel::Router.launch(
        [rows, 1, 1],
        [WIDE_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(logits)
            .pointer(ids)
            .pointer(weights)
            .int32(rows)
            .int32(experts)
            .int32(k),
    ))
}

/// `output = bf16(bf16(silu(gate)) * up)` over `count` values (`MoeOps.swiGlu`).
pub fn swiglu(gate: DevicePtr, up: DevicePtr, output: DevicePtr, count: u32) -> Result<Launch, FlashError> {
    const OP: &str = "swiglu";
    positive(OP, &[("count", count)])?;
    Ok(Qwen4Kernel::Swiglu.launch(
        [blocks(OP, u64::from(count), u64::from(WIDE_BLOCK))?, 1, 1],
        [WIDE_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(gate)
            .pointer(up)
            .pointer(output)
            .int32(count),
    ))
}

/// The SwiGLU of [`swiglu`] for `rows` rows of `cols` values, written in rows of `padded` values whose columns from
/// `cols` on are 0 (`MoeOps.swiGluPadded`).
pub fn swiglu_padded(
    gate: DevicePtr,
    up: DevicePtr,
    output: DevicePtr,
    rows: u32,
    cols: u32,
    padded: u32,
) -> Result<Launch, FlashError> {
    const OP: &str = "swiglu padded";
    positive(OP, &[("rows", rows), ("cols", cols)])?;
    if padded < cols {
        return Err(FlashError::refused(
            OP,
            format!("the padded width {padded} is below the {cols} columns"),
        ));
    }
    Ok(Qwen4Kernel::SwigluPadded.launch(
        [blocks(OP, u64::from(padded), u64::from(WIDE_BLOCK))?, rows, 1],
        [WIDE_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(gate)
            .pointer(up)
            .pointer(output)
            .int32(cols)
            .int32(padded),
    ))
}

/// The bytes of a plain NVFP4 tensor of `rows` rows of `k` values: the codes, the scales aligned to 256 bytes and the
/// FP32 global (`MoeOps.nvfp4Bytes`).
pub fn nvfp4_bytes(rows: u32, k: u32) -> u64 {
    let align = |value: u64| (value + 255) & !255;
    let (rows, k) = (u64::from(rows), u64::from(k));
    let codes = align(rows * k / 2);
    align(codes + rows * k / 16) + 4
}

/// The plain NVFP4 tensor `source` of `rows` rows of `k` values copied to `target` in rows of `padded` values: the
/// added columns are zero codes with zero scales (`MoeOps.nvfp4PadK`). `target` holds [`nvfp4_bytes`] of `padded`.
pub fn nvfp4_pad_k(source: DevicePtr, target: DevicePtr, rows: u32, k: u32, padded: u32) -> Result<Launch, FlashError> {
    const OP: &str = "nvfp4 pad";
    positive(OP, &[("rows", rows), ("k", k)])?;
    if !k.is_multiple_of(128) || !padded.is_multiple_of(128) || padded < k {
        return Err(FlashError::refused(
            OP,
            format!("padding {k} values to {padded}: both must be multiples of 128, the padded no less than the width"),
        ));
    }
    Ok(Qwen4Kernel::Nvfp4PadK.launch(
        [rows + 1, 1, 1],
        [128, 1, 1],
        KernelArguments::new()
            .pointer(source)
            .pointer(target)
            .int32(rows)
            .int32(k)
            .int32(padded),
    ))
}

/// `output = routed + sigmoid(gate) * shared` per row, in BF16 (`MoeOps.finish`).
pub fn moe_finish(
    routed: DevicePtr,
    shared: DevicePtr,
    gate: DevicePtr,
    output: DevicePtr,
    rows: u32,
    width: u32,
) -> Result<Launch, FlashError> {
    const OP: &str = "moe finish";
    positive(OP, &[("rows", rows), ("width", width)])?;
    Ok(Qwen4Kernel::MoeFinish.launch(
        [blocks(OP, u64::from(width), u64::from(WIDE_BLOCK))?, rows, 1],
        [WIDE_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(routed)
            .pointer(shared)
            .pointer(gate)
            .pointer(output)
            .int32(rows)
            .int32(width),
    ))
}

/// Gate and up of each pair's row against the work items' expert, then SwiGLU, into `act` `[pairs][inter]`
/// (`ExpertOps.gateUpSwiGlu`).
pub fn expert_gate_up(
    geometry: &ExpertGeometry,
    items: &ExpertItems,
    input: DevicePtr,
    act: DevicePtr,
) -> Result<Launch, FlashError> {
    const OP: &str = "expert gate up";
    positive(OP, &[("item count", items.item_count)])?;
    aligned(
        OP,
        EXPERT_ALIGNMENT,
        &[
            ("slots", items.slots),
            ("items", items.items),
            ("pairs", items.pairs),
            ("input", input),
            ("act", act),
        ],
    )?;
    Ok(Qwen4Kernel::ExpertGateUpSwiglu.launch(
        [geometry.inter / GATE_UP_COLUMNS, items.item_count, 1],
        [EXPERT_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(items.slots)
            .pointer(items.items)
            .pointer(items.pairs)
            .pointer(input)
            .pointer(act)
            .int32(geometry.gate_up_offset)
            .int32(geometry.hidden)
            .int32(geometry.inter),
    ))
}

/// The down projection of each pair's `act` row times its routing weight, into `weighted` `[pairs][hidden]`
/// (`ExpertOps.downWeighted`).
pub fn expert_down(
    geometry: &ExpertGeometry,
    items: &ExpertItems,
    act: DevicePtr,
    weighted: DevicePtr,
) -> Result<Launch, FlashError> {
    const OP: &str = "expert down";
    positive(OP, &[("item count", items.item_count)])?;
    aligned(
        OP,
        EXPERT_ALIGNMENT,
        &[
            ("slots", items.slots),
            ("items", items.items),
            ("pairs", items.pairs),
            ("act", act),
            ("weighted", weighted),
        ],
    )?;
    Ok(Qwen4Kernel::ExpertDown.launch(
        [geometry.hidden / DOWN_ROWS, items.item_count, 1],
        [EXPERT_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(items.slots)
            .pointer(items.items)
            .pointer(items.pairs)
            .pointer(act)
            .pointer(weighted)
            .int32(geometry.down_offset)
            .int32(geometry.inter)
            .int32(geometry.hidden),
    ))
}

/// The rows' weighted outputs added into `output` one BF16 addition at a time, in the order of each row's pair list
/// (`ExpertOps.combine`, with the sums starting at zero: a row without pairs is zeroed).
pub fn expert_combine(
    geometry: &ExpertGeometry,
    weighted: DevicePtr,
    row_offsets: DevicePtr,
    row_pairs: DevicePtr,
    output: DevicePtr,
    rows: u32,
) -> Result<Launch, FlashError> {
    const OP: &str = "expert combine";
    positive(OP, &[("rows", rows)])?;
    aligned(
        OP,
        EXPERT_ALIGNMENT,
        &[
            ("weighted", weighted),
            ("row offsets", row_offsets),
            ("row pairs", row_pairs),
            ("output", output),
        ],
    )?;
    let vectors = geometry.hidden / 8;
    Ok(Qwen4Kernel::ExpertCombine.launch(
        [blocks(OP, u64::from(vectors), u64::from(WIDE_BLOCK))?, rows, 1],
        [WIDE_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(weighted)
            .pointer(row_offsets)
            .pointer(row_pairs)
            .pointer(output)
            .int32(geometry.hidden)
            .int32(1),
    ))
}

/// Weights raw BF16 down rows from compact ExpertPairs and adds in the existing token-pair order.
pub fn fused_weight_combine(
    geometry: &ExpertGeometry,
    down: DevicePtr,
    pairs: DevicePtr,
    row_offsets: DevicePtr,
    row_pairs: DevicePtr,
    output: DevicePtr,
    rows: u32,
) -> Result<Launch, FlashError> {
    const OP: &str = "fused expert weight and combine";
    positive(OP, &[("rows", rows)])?;
    aligned(
        OP,
        EXPERT_ALIGNMENT,
        &[
            ("raw down", down),
            ("pair weights", pairs),
            ("row offsets", row_offsets),
            ("row pairs", row_pairs),
            ("output", output),
        ],
    )?;
    if output == down {
        return Err(FlashError::refused(OP, "raw down and routed output must not alias"));
    }
    Ok(Qwen4Kernel::FusedWeightCombine.launch(
        [
            blocks(OP, u64::from(geometry.hidden / 8), u64::from(WIDE_BLOCK))?,
            rows,
            1,
        ],
        [WIDE_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(down)
            .pointer(pairs)
            .pointer(row_offsets)
            .pointer(row_pairs)
            .pointer(output)
            .int32(geometry.hidden)
            .int32(1),
    ))
}

#[cfg(test)]
#[path = "../../tests/unit/launch/moe_ops.rs"]
mod tests;

const CALIBRATED_OP: &str = "calibrated expert";
/// The row-pair limit of a calibrated expert launch and its workspace.
pub const CALIBRATED_MAX_ROWS: u32 = 65_535;
const CALIBRATED_COLUMNS: u32 = EXPERT_BLOCK / 32;
/// Smallest calibrated expert span eligible for the native matrix product.
pub const CALIBRATED_MMA_MIN_ROWS: u32 = 8;
const CALIBRATED_MMA_ROWS: u32 = 16;
const CALIBRATED_MMA_COLUMNS: u32 = 32;

fn calibrated_scratch_layout(rows: u32, geometry: ExpertGeometry) -> Result<(u64, u64), FlashError> {
    if !(1..=CALIBRATED_MAX_ROWS).contains(&rows) {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            format!("rows must be in 1..={CALIBRATED_MAX_ROWS}, got {rows}"),
        ));
    }
    if geometry.inter > u32::MAX / 2 {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            format!("twice the intermediate extent must fit u32, got {}", geometry.inter),
        ));
    }
    let k = u64::from(geometry.hidden.max(geometry.inter));
    let act_offset = u64::from(rows) * (k / 2 + k / 16);
    let bytes = act_offset + 2 * u64::from(rows) * u64::from(geometry.inter);
    Ok((act_offset, bytes))
}

/// Bytes for calibrated activation codes and scales, followed by the BF16 SwiGLU output.
pub fn calibrated_expert_scratch_bytes(rows: u32, geometry: ExpertGeometry) -> Result<u64, FlashError> {
    let (_, bytes) = calibrated_scratch_layout(rows, geometry)?;
    Ok(bytes)
}

/// Refuses checkpoint calibration outside the range of the block quantizer.
pub fn check_calibrated_scales(gate_up_input_scale: f32, down_input_scale: f32) -> Result<(), FlashError> {
    check_scale("gate_up", gate_up_input_scale)?;
    check_scale("down", down_input_scale)
}

fn check_scale(name: &str, scale: f32) -> Result<(), FlashError> {
    // The least positive E4M3 scale is 1/512. Keep its product normal
    // even when the approximate global reciprocal rounds down.
    if scale < 1024.0 * f32::MIN_POSITIVE || !(1.0 / scale).is_normal() {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            format!("{name} input scale {scale} must be positive and keep calibrated reciprocals normal"),
        ));
    }
    Ok(())
}

/// Builds four launches for contiguous, finite BF16 rows of a single expert. Queue them in order on one lane. The weights are
/// complete row-split-k128-v1 tensors, with gate rows followed by up rows in `gate_up`.
/// Input and SwiGLU each use their projection's own checkpoint activation scale.
/// The caller owns disjoint weights, input, scratch and output until the launches finish.
#[allow(clippy::too_many_arguments)]
pub fn calibrated_expert(
    input: DevicePtr,
    gate_up: DevicePtr,
    down: DevicePtr,
    scratch: DevicePtr,
    output: DevicePtr,
    rows: u32,
    geometry: ExpertGeometry,
    gate_up_input_scale: f32,
    down_input_scale: f32,
) -> Result<[Launch; 4], FlashError> {
    calibrated_expert_for_device(
        input,
        gate_up,
        down,
        scratch,
        output,
        rows,
        geometry,
        gate_up_input_scale,
        down_input_scale,
        false,
    )
}

/// Plans the calibrated chain, allowing the block-scaled tensor-core route when the device supports it.
#[allow(clippy::too_many_arguments)]
pub fn calibrated_expert_for_device(
    input: DevicePtr,
    gate_up: DevicePtr,
    down: DevicePtr,
    scratch: DevicePtr,
    output: DevicePtr,
    rows: u32,
    geometry: ExpertGeometry,
    gate_up_input_scale: f32,
    down_input_scale: f32,
    allow_mma: bool,
) -> Result<[Launch; 4], FlashError> {
    CalibratedExpert {
        gate_up,
        down,
        scratch,
        output,
        rows,
        geometry,
        scales: [gate_up_input_scale, down_input_scale],
        allow_mma,
    }
    .contiguous(input)
}

fn quantize(source: DevicePtr, packed: DevicePtr, rows: u32, k: u32, scale: f32) -> Launch {
    Qwen4Kernel::CalibratedQuantize.launch(
        [rows, 1, 1],
        [EXPERT_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(source)
            .pointer(packed)
            .int32(rows)
            .int32(k)
            .float32(scale),
    )
}

fn check_pack(packed: DevicePtr, rows: u32, geometry: ExpertGeometry) -> Result<u64, FlashError> {
    calibrated_scratch_layout(rows, geometry)?;
    aligned(CALIBRATED_OP, 4, &[("shared pack", packed)])?;
    let row = u64::from(geometry.hidden);
    let bytes = u64::from(rows) * (row / 2 + row / 16);
    if packed.get().checked_add(bytes).is_none() {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            format!("shared pack at {:#x} overflows with {bytes} bytes", packed.get()),
        ));
    }
    Ok(bytes)
}

/// Packs the mixed rows once, with all codes followed by all scales. The packed region remains
/// read-only until the last indexed gate/up finishes, including during expert cache refills.
pub fn pack_mixed(
    input: DevicePtr,
    packed: DevicePtr,
    capacity: u64,
    rows: u32,
    geometry: ExpertGeometry,
    scale: f32,
) -> Result<Launch, FlashError> {
    let bytes = check_pack(packed, rows, geometry)?;
    aligned(CALIBRATED_OP, 2, &[("mixed", input)])?;
    check_scale("gate_up", scale)?;
    let source_bytes = 2 * u64::from(rows) * u64::from(geometry.hidden);
    if bytes > capacity || input.get().checked_add(source_bytes).is_none() {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            format!(
                "mixed input at {:#x} needs {source_bytes} bytes, pack needs {bytes} of {capacity}",
                input.get()
            ),
        ));
    }
    if input.get() < packed.get() + bytes && packed.get() < input.get() + source_bytes {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            format!(
                "mixed input at {:#x} overlaps the pack at {:#x}",
                input.get(),
                packed.get()
            ),
        ));
    }
    Ok(quantize(input, packed, rows, geometry.hidden, scale))
}

/// One contiguous span of an expert's pairs. The caller owns disjoint weights, output and
/// scratch for this span until its final projection retires.
#[derive(Clone, Copy, Debug)]
pub struct CalibratedExpert {
    pub gate_up: DevicePtr,
    pub down: DevicePtr,
    pub scratch: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub geometry: ExpertGeometry,
    pub scales: [f32; 2],
    pub allow_mma: bool,
}

enum GateInput {
    Local,
    Shared {
        packed: DevicePtr,
        pairs: DevicePtr,
        source_rows: u32,
    },
}

impl CalibratedExpert {
    pub fn contiguous(&self, input: DevicePtr) -> Result<[Launch; 4], FlashError> {
        aligned(CALIBRATED_OP, 2, &[("input", input)])?;
        let [gate, pack_down, down] = self.projections(GateInput::Local)?;
        Ok([
            quantize(input, self.scratch, self.rows, self.geometry.hidden, self.scales[0]),
            gate,
            pack_down,
            down,
        ])
    }

    /// Reads the published mixed rows through a span of (token, weight) pairs. Down packing
    /// uses this expert's private scratch and retains the contiguous projection order.
    pub fn indexed(&self, packed: DevicePtr, pairs: DevicePtr, source_rows: u32) -> Result<[Launch; 3], FlashError> {
        check_pack(packed, source_rows, self.geometry)?;
        aligned(CALIBRATED_OP, 4, &[("pairs", pairs)])?;
        if pairs.get().checked_add(8 * u64::from(self.rows)).is_none() {
            return Err(FlashError::refused(
                CALIBRATED_OP,
                format!("pair address {:#x} overflows with {} pairs", pairs.get(), self.rows),
            ));
        }
        self.projections(GateInput::Shared {
            packed,
            pairs,
            source_rows,
        })
    }

    fn projections(&self, input: GateInput) -> Result<[Launch; 3], FlashError> {
        let Self {
            gate_up,
            down,
            scratch,
            output,
            rows,
            geometry,
            scales: [gate_scale, down_scale],
            allow_mma,
        } = *self;
        let (act_offset, scratch_bytes) = calibrated_scratch_layout(rows, geometry)?;
        aligned(CALIBRATED_OP, 256, &[("gate_up", gate_up), ("down", down)])?;
        aligned(CALIBRATED_OP, 2, &[("output", output), ("scratch", scratch)])?;
        check_calibrated_scales(gate_scale, down_scale)?;
        if scratch.get().checked_add(scratch_bytes).is_none() {
            return Err(FlashError::refused(
                CALIBRATED_OP,
                format!(
                    "scratch at {:#x} exceeds the address space with {scratch_bytes} bytes",
                    scratch.get()
                ),
            ));
        }
        let act = scratch.offset(act_offset);
        let mma = allow_mma && rows >= CALIBRATED_MMA_MIN_ROWS && scratch.get().is_multiple_of(4);
        let (local, indexed, down_kernel, columns, row_tiles) = if mma {
            (
                Qwen4Kernel::CalibratedMmaGateUp,
                Qwen4Kernel::IndexedMmaGateUp,
                Qwen4Kernel::CalibratedMmaDown,
                CALIBRATED_MMA_COLUMNS,
                rows.div_ceil(CALIBRATED_MMA_ROWS),
            )
        } else {
            (
                Qwen4Kernel::CalibratedGateUpSwiglu,
                Qwen4Kernel::IndexedGateUp,
                Qwen4Kernel::CalibratedDown,
                CALIBRATED_COLUMNS,
                rows,
            )
        };
        let grid = |n: u32| [n / columns, row_tiles, 1];
        let block = [EXPERT_BLOCK, 1, 1];
        let args = |packed, weights, destination, k, n, scale| {
            KernelArguments::new()
                .pointer(packed)
                .pointer(weights)
                .pointer(destination)
                .int32(rows)
                .int32(k)
                .int32(n)
                .float32(scale)
        };
        let gate_args = |packed| args(packed, gate_up, act, geometry.hidden, geometry.inter, gate_scale);
        let (gate_kernel, gate_args) = match input {
            GateInput::Local => (local, gate_args(scratch)),
            GateInput::Shared {
                packed,
                pairs,
                source_rows,
            } => (indexed, gate_args(packed).pointer(pairs).int32(source_rows)),
        };
        Ok([
            gate_kernel.launch(grid(geometry.inter), block, gate_args),
            quantize(act, scratch, rows, geometry.inter, down_scale),
            down_kernel.launch(
                grid(geometry.hidden),
                block,
                args(scratch, down, output, geometry.inter, geometry.hidden, down_scale),
            ),
        ])
    }
}

/// Gathers the token rows named by the contiguous expert pair span.
pub fn expert_gather(
    pairs: DevicePtr,
    input: DevicePtr,
    gathered: DevicePtr,
    rows: u32,
    geometry: ExpertGeometry,
) -> Result<Launch, FlashError> {
    const OP: &str = "expert gather";
    calibrated_scratch_layout(rows, geometry)?;
    aligned(OP, 4, &[("pairs", pairs)])?;
    aligned(OP, 2, &[("input", input), ("gathered", gathered)])?;
    Ok(Qwen4Kernel::ExpertGather.launch(
        [rows, 1, 1],
        [EXPERT_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(pairs)
            .pointer(input)
            .pointer(gathered)
            .int32(geometry.hidden),
    ))
}

/// Applies the routing weights of one expert pair span to its BF16 output rows.
pub fn expert_weight(
    pairs: DevicePtr,
    output: DevicePtr,
    rows: u32,
    geometry: ExpertGeometry,
) -> Result<Launch, FlashError> {
    const OP: &str = "expert routing weight";
    calibrated_scratch_layout(rows, geometry)?;
    aligned(OP, 4, &[("pairs", pairs)])?;
    aligned(OP, 2, &[("output", output)])?;
    Ok(Qwen4Kernel::ExpertWeight.launch(
        [rows, 1, 1],
        [EXPERT_BLOCK, 1, 1],
        KernelArguments::new()
            .pointer(pairs)
            .pointer(output)
            .int32(geometry.hidden),
    ))
}

/// The contiguous pair span and its scratch buffers.
#[derive(Debug)]
pub struct GroupedExpertBuffers {
    pub pairs: DevicePtr,
    pub input: DevicePtr,
    pub gathered: DevicePtr,
    pub scratch: DevicePtr,
    pub output: DevicePtr,
}

/// Batches the scalar pipeline over a contiguous run of independent one-row experts.
/// The launch carries each record address, and each pair has its own packed planes and BF16 activation.
pub fn grouped_calibrated_experts(
    buffers: GroupedExpertBuffers,
    records: &[DevicePtr],
    geometry: ExpertGeometry,
    scales: [f32; 2],
) -> Result<[Launch; 6], FlashError> {
    let GroupedExpertBuffers {
        pairs,
        input,
        gathered,
        scratch,
        output,
    } = buffers;
    if !(2..=8).contains(&records.len()) {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            format!("cannot group {} experts", records.len()),
        ));
    }
    check_calibrated_scales(scales[0], scales[1])?;
    aligned(CALIBRATED_OP, 2, &[("gathered", gathered), ("scratch", scratch)])?;
    let (activation, stride) = calibrated_scratch_layout(1, geometry)?;
    let scratch_stride = u32::try_from(stride)
        .map_err(|_| FlashError::refused(CALIBRATED_OP, "the grouped activation stride exceeds u32".to_owned()))?;
    let rows = records.len() as u32;
    if scratch.get().checked_add(stride * u64::from(rows)).is_none() {
        return Err(FlashError::refused(
            CALIBRATED_OP,
            "the grouped scratch extent wraps".to_owned(),
        ));
    }
    let act = scratch.offset(activation);
    let mut gate = [DevicePtr::NULL; 8];
    let mut down = [DevicePtr::NULL; 8];
    for (i, record) in records.iter().copied().enumerate() {
        aligned(CALIBRATED_OP, 256, &[("record", record)])?;
        if record
            .get()
            .checked_add(geometry.gate_up_offset().max(geometry.down_offset()))
            .is_none()
        {
            return Err(FlashError::refused(
                CALIBRATED_OP,
                "a grouped weight pointer wraps".to_owned(),
            ));
        }
        gate[i] = record.offset(geometry.gate_up_offset());
        down[i] = record.offset(geometry.down_offset());
    }
    let pack = |input, input_stride, k, scale| {
        Qwen4Kernel::GroupedCalibratedQuantize.launch(
            [rows, 1, 1],
            [EXPERT_BLOCK, 1, 1],
            KernelArguments::new()
                .pointer(input)
                .pointer(scratch)
                .int32(input_stride)
                .int32(scratch_stride)
                .int32(k)
                .float32(scale),
        )
    };
    let project = |kernel: Qwen4Kernel, output, output_stride, k, n, scale, addresses: [DevicePtr; 8]| {
        let args = KernelArguments::new()
            .pointer(scratch)
            .pointer(output)
            .int32(scratch_stride)
            .int32(output_stride)
            .int32(k)
            .int32(n)
            .float32(scale);
        kernel.launch(
            [n / CALIBRATED_COLUMNS, rows, 1],
            [EXPERT_BLOCK, 1, 1],
            addresses.into_iter().fold(args, KernelArguments::pointer),
        )
    };
    Ok([
        expert_gather(pairs, input, gathered, rows, geometry)?,
        pack(gathered, geometry.hidden, geometry.hidden, scales[0]),
        project(
            Qwen4Kernel::GroupedCalibratedGateUp,
            act,
            scratch_stride / 2,
            geometry.hidden,
            geometry.inter,
            scales[0],
            gate,
        ),
        pack(act, scratch_stride / 2, geometry.inter, scales[1]),
        project(
            Qwen4Kernel::GroupedCalibratedDown,
            output,
            geometry.hidden,
            geometry.inter,
            geometry.hidden,
            scales[1],
            down,
        ),
        expert_weight(pairs, output, rows, geometry)?,
    ])
}
