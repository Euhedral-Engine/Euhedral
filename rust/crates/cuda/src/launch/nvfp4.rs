//! Plans the launches of the NVFP4 linear kernels (decode, reference and native): the kernels in order, each with its
//! grid, block, dynamic shared bytes and argument words.
//!
//! The functions are pure: shapes and addresses in, a [`Nvfp4Plan`] (at most three launches, no allocation) or a
//! [`PlanError`] out. A refusal is returned before anything is launched.
//!
//! The native tile kernel takes three tensor maps by value as its leading arguments. Its launch carries the parameters
//! each map is built from ([`TensorMapPlan`], what `cuTensorMapEncodeTiled` is given) in its
//! [`Arguments`], in front of the words; the queue encodes them when it enqueues the launch.

use crate::DevicePtr;
use crate::launch::catalog::{Arguments, KernelId, Launch, find_const};
pub use crate::launch::catalog::{TensorMapPlan, TensorMapSwizzle};
use crate::launch::{Modes, PlanError};

/// The most rows of the decode kernels.
pub const DECODE_MAX_ROWS: u32 = 8;

/// The most groups of 8 rows of the grouped twins.
pub const DECODE_GROUPS_MAX: u32 = 4;

/// Rows from which an NVFP4 linear runs on the native route (`CudaGpuMemory.NVFP4_NATIVE_MIN_ROWS`, the engine's
/// choice; the native entry point itself takes any row count).
pub const NATIVE_MIN_ROWS: u32 = 9;

/// The most rows of the native skinny kernels.
pub const SKINNY_MAX_ROWS: u32 = 64;

/// Output columns of a block of the skinny kernels.
const SKINNY_COLUMNS: u64 = 64;

/// The blocks the native library splits a skinny launch over K to reach, on a device of `sm_count` streaming
/// multiprocessors: two per multiprocessor.
pub const fn skinny_target_ctas(sm_count: u32) -> u64 {
    2 * sm_count as u64
}

/// Dynamic shared bytes of a tile kernel.
pub const NATIVE_SHARED_BYTES: u32 = 85040;

/// Threads of a tile kernel.
pub const NATIVE_TILE_THREADS: u32 = 288;

/// Activation terms of the native route: the value and its quantized residual.
const NATIVE_TERMS: u64 = 2;

/// Dynamic shared bytes of a single-term tile kernel.
const SINGLE_TERM_SHARED_BYTES: u32 = 57392;

/// The largest grid-x of a launch (`2147483647`).
const MAX_GRID: u64 = 2_147_483_647;

/// How an NVFP4 weight stores its block scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4Layout {
    /// One E4M3 scale per 16 values, then the FP32 global.
    Plain,
    /// A 4-bit scale index per 16 values, then the 16-code table and the global (`row-split-k128-sd4-v1`).
    Sd4,
}

impl Nvfp4Layout {
    const fn index(self) -> usize {
        matches!(self, Nvfp4Layout::Sd4) as usize
    }
}

/// The shape of one linear and the addresses it works on.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4Operands {
    pub input: DevicePtr,
    pub weights: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    pub in_features: u32,
    pub out_features: u32,
    /// The weight's byte size; the layout is told from it.
    pub weights_byte_size: u64,
}

/// The launches of one linear, in order (at most three), and the tensor maps of the last one when it is a tile launch.
#[derive(Clone, Debug)]
pub struct Nvfp4Plan {
    launches: [Launch; 3],
    len: usize,
    maps: Option<[TensorMapPlan; 3]>,
}

/// Plans are equal when their launches in use and their maps are; the unused slots are filler.
impl PartialEq for Nvfp4Plan {
    fn eq(&self, other: &Self) -> bool {
        self.launches() == other.launches() && self.maps == other.maps
    }
}

impl Eq for Nvfp4Plan {}

impl Nvfp4Plan {
    fn single(launch: Launch) -> Self {
        Self {
            launches: [launch; 3],
            len: 1,
            maps: None,
        }
    }

    fn push(&mut self, launch: Launch) {
        self.launches[self.len] = launch;
        self.len += 1;
    }

    /// The launches, in the order to issue them; each is complete (the tile kernel's launch carries its maps).
    pub fn launches(&self) -> &[Launch] {
        &self.launches[..self.len]
    }

    /// The tensor maps (activation codes, weight codes, weight scales) the last launch carries as its three leading
    /// arguments; `None` for every launch but the tile kernel's.
    pub fn tensor_maps(&self) -> Option<&[TensorMapPlan; 3]> {
        self.maps.as_ref()
    }
}

// The decode kernels by [layout][tile][rows - 1] and [layout][tile][groups - 2]; tile 0 is `_w8`, 1 is `_w4` (16 rows per
// CTA), 2 is `_w4r2` (32 rows per CTA).
macro_rules! rows_kernels {
    ($tile:literal, $suffix:literal) => {
        [
            find_const(concat!("euhedral_nvfp4_decode_rows1_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_rows2_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_rows3_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_rows4_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_rows5_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_rows6_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_rows7_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_rows8_", $tile, $suffix)),
        ]
    };
}

macro_rules! groups_kernels {
    ($tile:literal, $suffix:literal) => {
        [
            find_const(concat!("euhedral_nvfp4_decode_groups2_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_groups3_", $tile, $suffix)),
            find_const(concat!("euhedral_nvfp4_decode_groups4_", $tile, $suffix)),
        ]
    };
}

const DECODE_ROWS: [[[KernelId; 8]; 3]; 2] = [
    [
        rows_kernels!("w8", ""),
        rows_kernels!("w4", ""),
        rows_kernels!("w4r2", ""),
    ],
    [
        rows_kernels!("w8", "_sd4"),
        rows_kernels!("w4", "_sd4"),
        rows_kernels!("w4r2", "_sd4"),
    ],
];

const DECODE_GROUPS: [[[KernelId; 3]; 3]; 2] = [
    [
        groups_kernels!("w8", ""),
        groups_kernels!("w4", ""),
        groups_kernels!("w4r2", ""),
    ],
    [
        groups_kernels!("w8", "_sd4"),
        groups_kernels!("w4", "_sd4"),
        groups_kernels!("w4r2", "_sd4"),
    ],
];

const REFERENCE: [KernelId; 2] = [
    find_const("euhedral_nvfp4_reference"),
    find_const("euhedral_nvfp4_reference_sd4"),
];

const TILE: [KernelId; 2] = [
    find_const("euhedral_nvfp4n_linear_128x128"),
    find_const("euhedral_nvfp4n_linear_128x128_sd4"),
];

/// By [layout][rows up to 16, 32 and 64].
const SKINNY: [[KernelId; 3]; 2] = [
    [
        find_const("euhedral_nvfp4n_skinny_16"),
        find_const("euhedral_nvfp4n_skinny_32"),
        find_const("euhedral_nvfp4n_skinny_64"),
    ],
    [
        find_const("euhedral_nvfp4n_skinny_16_sd4"),
        find_const("euhedral_nvfp4n_skinny_32_sd4"),
        find_const("euhedral_nvfp4n_skinny_64_sd4"),
    ],
];

const TILE_T1: [KernelId; 2] = [
    find_const("euhedral_nvfp4n_linear_128x128_t1"),
    find_const("euhedral_nvfp4n_linear_128x128_sd4_t1"),
];

const GATE_UP: [KernelId; 2] = [
    find_const("euhedral_nvfp4n_gate_up_swiglu_128x64"),
    find_const("euhedral_nvfp4n_gate_up_swiglu_128x64_sd4"),
];

const GATE_UP_T1: [KernelId; 2] = [
    find_const("euhedral_nvfp4n_gate_up_swiglu_128x64_t1"),
    find_const("euhedral_nvfp4n_gate_up_swiglu_128x64_sd4_t1"),
];

const QUANTIZE: KernelId = find_const("euhedral_nvfp4n_quantize_rows");
const QUANTIZE_T1: KernelId = find_const("euhedral_nvfp4n_quantize_rows_t1");
const FINISH: KernelId = find_const("euhedral_nvfp4n_skinny_finish");

fn align256(value: u64) -> u64 {
    value.div_ceil(256) * 256
}

/// Byte size of an NVFP4 tensor of `rows` rows of `in_features` values.
pub fn nvfp4_byte_size(rows: u32, in_features: u32, layout: Nvfp4Layout) -> u64 {
    let sd4 = layout == Nvfp4Layout::Sd4;
    let k = u64::from(in_features).div_ceil(128) * 128;
    let rows = u64::from(rows);
    let scales = align256(rows * k / 2);
    align256(scales + rows * k / if sd4 { 32 } else { 16 }) + if sd4 { 20 } else { 4 }
}

/// The layout a byte size says; `None` when it matches neither.
pub fn nvfp4_layout(rows: u32, in_features: u32, byte_size: u64) -> Option<Nvfp4Layout> {
    [Nvfp4Layout::Plain, Nvfp4Layout::Sd4]
        .into_iter()
        .find(|layout| byte_size == nvfp4_byte_size(rows, in_features, *layout))
}

/// Whether the decode kernels take 128-multiple inputs and 16-multiple outputs up to 32 rows.
fn decode_qualified(rows: u32, in_features: u32, out_features: u32) -> bool {
    rows <= 8 * DECODE_GROUPS_MAX && in_features.is_multiple_of(128) && out_features.is_multiple_of(16)
}

/// The decode kernel family of a shape. Each variant carries its block size, its output rows per CTA and its column
/// of the kernel tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeTile {
    /// The 8-warp tile: 256 threads, 16 output rows per CTA.
    Warps8,
    /// The 4-warp tile: 128 threads, 16 output rows per CTA.
    Warps4Rows16,
    /// The 4-warp tile: 128 threads, 32 output rows per CTA.
    Warps4Rows32,
}

impl DecodeTile {
    /// Threads per CTA.
    pub const fn block(self) -> u32 {
        match self {
            DecodeTile::Warps8 => 256,
            DecodeTile::Warps4Rows16 | DecodeTile::Warps4Rows32 => 128,
        }
    }

    /// Output rows per CTA.
    pub const fn rows_per_cta(self) -> u32 {
        match self {
            DecodeTile::Warps8 | DecodeTile::Warps4Rows16 => 16,
            DecodeTile::Warps4Rows32 => 32,
        }
    }

    const fn index(self) -> usize {
        match self {
            DecodeTile::Warps8 => 0,
            DecodeTile::Warps4Rows16 => 1,
            DecodeTile::Warps4Rows32 => 2,
        }
    }
}

/// The decode tile of a shape. The 4-warp tile applies above 5120 inputs when the outputs are whole 32s, and takes
/// 32 output rows per CTA when `target_ctas` ([`skinny_target_ctas`]) CTAs of that size still cover the outputs,
/// else 16; otherwise the 8-warp tile takes 16. The tile fixes the order in which a row's K is summed; its rows per
/// CTA do not change a bit of the result.
pub fn decode_tile(in_features: u32, out_features: u32, target_ctas: u64) -> DecodeTile {
    if in_features <= 5120 || !out_features.is_multiple_of(32) {
        DecodeTile::Warps8
    } else if u64::from(out_features / 32) >= target_ctas {
        DecodeTile::Warps4Rows32
    } else {
        DecodeTile::Warps4Rows16
    }
}

/// Whether the skinny kernels take the shape.
pub fn skinny_route(rows: u64, in_features: u64) -> bool {
    rows <= u64::from(SKINNY_MAX_ROWS) && in_features.is_multiple_of(256)
}

/// K splits of the skinny kernel: enough blocks to keep every streaming multiprocessor reading weights
/// (`skinny_splits`); `target_ctas` is [`skinny_target_ctas`].
pub fn skinny_splits(in_features: u64, out_features: u64, target_ctas: u64) -> u64 {
    let tiles = out_features.div_ceil(SKINNY_COLUMNS);
    let k_tiles = in_features / 256;
    let splits = target_ctas.div_ceil(tiles).min(k_tiles / 2);
    splits.max(1)
}

/// Dynamic shared bytes of a skinny kernel of `rows` rows with `terms` activation terms.
pub fn skinny_shared_bytes(terms: u64, rows: u64) -> u64 {
    let stage = (terms * rows + SKINNY_COLUMNS) * 160;
    (101_376 / stage).min(4) * stage
}

/// Bytes of the quantized activations of `rows` rows: the codes, the
/// tile-major scales and one FP32 global per row.
fn activation_bytes(rows: u64, in_features: u64) -> u64 {
    let k = in_features.div_ceil(128) * 128;
    let planes = rows * NATIVE_TERMS;
    let pad = rows.div_ceil(128) * 128;
    let scales = align256(planes * k / 2);
    align256(scales + k / 128 * NATIVE_TERMS * pad * 8) + 4 * rows
}

/// The scratch one native linear needs: the
/// activations, then, for a skinny launch split over K, FP32 partials. `target_ctas` is [`skinny_target_ctas`].
pub fn nvfp4_native_scratch_bytes(rows: u64, in_features: u64, out_features: u64, target_ctas: u64) -> u64 {
    let mut bytes = activation_bytes(rows, in_features);
    let splits = skinny_splits(in_features, out_features, target_ctas);
    if skinny_route(rows, in_features) && splits > 1 {
        bytes = align256(bytes) + 4 * splits * rows * out_features;
    }
    bytes
}

/// Where an NVFP4 linear runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nvfp4Route {
    /// `rows` (1 to 8) rows on the decode kernels.
    DecodeRows { rows: u32 },
    /// Up to `groups * 8` rows (9 to 32) on the grouped twins.
    DecodeGroups { groups: u32 },
    /// The native Blackwell route: its skinny kernel (up to 64 rows) or its tile kernel.
    Native { skinny: bool },
    /// The scalar reference.
    Reference,
}

/// The route of a launch of `rows` rows over a weight of `out_features` by `in_features`.
///
/// `native_available` is whether the device has the native route; the native route is taken from 9 rows, never by a
/// verification (`row_exact`) and never under `exact_numerics`. A prompt's rows (`prompt`, when neither `row_exact`
/// nor `exact_numerics` holds) take the native tile kernel at any rows, so each output row's bits do not depend on
/// how many rows share the launch; where the tile kernel cannot take the shape they take the scalar reference. The
/// native part is the engine's policy over the native route's own checks.
pub fn route(
    rows: u32,
    in_features: u32,
    out_features: u32,
    sd4: bool,
    modes: Modes,
    native_available: bool,
) -> Nvfp4Route {
    let Modes {
        row_exact,
        exact_numerics,
        ..
    } = modes;
    let prompt = prompt_rows(modes);
    let native = (rows >= NATIVE_MIN_ROWS || prompt)
        && !row_exact
        && !exact_numerics
        && in_features.is_multiple_of(128)
        && native_available
        && if prompt {
            in_features.is_multiple_of(tile_scale_unit(sd4))
        } else {
            native_accepts(rows, in_features, sd4)
        };
    if native {
        return Nvfp4Route::Native {
            skinny: !prompt && skinny_route(u64::from(rows), u64::from(in_features)),
        };
    }
    if exact_numerics || prompt || !decode_qualified(rows, in_features, out_features) {
        Nvfp4Route::Reference
    } else if rows > DECODE_MAX_ROWS {
        Nvfp4Route::DecodeGroups {
            groups: rows.div_ceil(8),
        }
    } else {
        Nvfp4Route::DecodeRows { rows }
    }
}

/// Whether the native route takes the shape: the skinny kernels any multiple of 256 inputs; the tile kernels' tensor
/// maps need whole scale rows.
fn native_accepts(rows: u32, in_features: u32, sd4: bool) -> bool {
    skinny_route(u64::from(rows), u64::from(in_features)) || in_features.is_multiple_of(tile_scale_unit(sd4))
}

/// The inputs the tile kernels' scale rows come in: 512 for the SD4 layout, else 256.
const fn tile_scale_unit(sd4: bool) -> u32 {
    if sd4 { 512 } else { 256 }
}

/// Whether a launch's rows are a prompt's rows that take the tile kernel at any count: [`Modes::prompt`] when neither
/// `row_exact` nor `exact_numerics` holds.
const fn prompt_rows(modes: Modes) -> bool {
    modes.prompt && !modes.row_exact && !modes.exact_numerics
}

/// The operands of the unchecked planners.
struct Pointers {
    input: DevicePtr,
    weights: DevicePtr,
    output: DevicePtr,
    scratch: DevicePtr,
}

fn decode_launch(
    rows: u32,
    in_features: u32,
    out_features: u32,
    layout: Nvfp4Layout,
    target_ctas: u64,
    at: &Pointers,
) -> Launch {
    let tile = decode_tile(in_features, out_features, target_ctas);
    let kernels = tile.index();
    let block = tile.block();
    let grid = out_features / tile.rows_per_cta();
    let args = Arguments::new()
        .pointer(at.input)
        .pointer(at.weights)
        .pointer(at.output)
        .u32(in_features)
        .u32(out_features);
    if rows > DECODE_MAX_ROWS {
        // Groups of 8 rows, the rows as a last argument.
        let kernel = DECODE_GROUPS[layout.index()][kernels][(rows.div_ceil(8) - 2) as usize];
        Launch::new(kernel, [grid, 1, 1], [block, 1, 1], 0, args.u32(rows))
    } else {
        let kernel = DECODE_ROWS[layout.index()][kernels][rows as usize - 1];
        Launch::new(kernel, [grid, 1, 1], [block, 1, 1], 0, args)
    }
}

fn reference_launch(rows: u32, in_features: u32, out_features: u32, layout: Nvfp4Layout, at: &Pointers) -> Launch {
    // `reference_nvfp4`: the grid is capped at the grid-x limit, the kernel strides.
    let grid = (u64::from(rows) * u64::from(out_features)).min(MAX_GRID) as u32;
    let args = Arguments::new()
        .pointer(at.input)
        .pointer(at.weights)
        .pointer(at.output)
        .u32(rows)
        .u32(in_features)
        .u32(out_features);
    Launch::new(REFERENCE[layout.index()], [grid, 1, 1], [128, 1, 1], 0, args)
}

/// The native kernels a launch takes: the skinny kernels (two activation terms), the tile kernel with two terms, or
/// the tile kernel with one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NativeKernel {
    Skinny,
    Tile,
    TileSingleTerm,
}

impl NativeKernel {
    /// The kernels of a launch on the skinny route when `skinny`, else on the tile route with one activation term when
    /// `single_term` and two otherwise.
    const fn of(skinny: bool, single_term: bool) -> Self {
        if skinny {
            Self::Skinny
        } else if single_term {
            Self::TileSingleTerm
        } else {
            Self::Tile
        }
    }
}

/// What a tile kernel writes: the projection, or the SwiGLU of a gate/up projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TileOutput {
    /// `out_features` values a row.
    Projection,
    /// The weight rows are the gate rows, then the up rows; `out_features / 2` values a row.
    GateUpSwiglu,
}

/// The native launches once the checks have passed.
#[allow(clippy::too_many_arguments, reason = "the launches' own inputs; each is used once")]
fn native_launches(
    rows: u32,
    in_features: u32,
    out_features: u32,
    layout: Nvfp4Layout,
    target_ctas: u64,
    kernel: NativeKernel,
    output: TileOutput,
    at: &Pointers,
) -> Nvfp4Plan {
    let (rows64, inputs, outputs) = (u64::from(rows), u64::from(in_features), u64::from(out_features));
    let scratch = at.scratch;
    let skinny = kernel == NativeKernel::Skinny;
    let single = kernel == NativeKernel::TileSingleTerm;
    let quantize = Launch::new(
        if single { QUANTIZE_T1 } else { QUANTIZE },
        [rows, 1, 1],
        [128, 1, 1],
        0,
        Arguments::new()
            .pointer(at.input)
            .pointer(scratch)
            .u32(rows)
            .u32(in_features),
    );
    let mut plan = Nvfp4Plan::single(quantize);
    if skinny {
        // `index`: the 16, 32 or 64 row kernel.
        let index = if rows <= 16 {
            0
        } else if rows <= 32 {
            1
        } else {
            2
        };
        let splits = skinny_splits(inputs, outputs, target_ctas);
        let partials = if splits > 1 {
            scratch.get() + align256(activation_bytes(rows64, inputs))
        } else {
            0
        };
        plan.push(Launch::new(
            SKINNY[layout.index()][index],
            [outputs.div_ceil(SKINNY_COLUMNS) as u32, splits as u32, 1],
            [128, 1, 1],
            skinny_shared_bytes(NATIVE_TERMS, 16 << index) as u32,
            Arguments::new()
                .pointer(scratch)
                .pointer(at.weights)
                .pointer(at.output)
                .u64(partials)
                .u32(rows)
                .u32(in_features)
                .u32(out_features),
        ));
        if splits > 1 {
            // `count` is a 32-bit value, computed only here, with at least two splits: with one split no count
            // exists, so there is no check to make. A product that wraps wraps.
            let count = rows.wrapping_mul(out_features);
            plan.push(Launch::new(
                FINISH,
                [count.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                Arguments::new()
                    .u64(partials)
                    .pointer(at.output)
                    .u32(count)
                    .u32(splits as u32),
            ));
        }
        return plan;
    }
    // The tile kernel and its three maps: activation codes (K / 2 bytes, rows, terms), weight codes
    // (K / 2 bytes, weight rows) and weight scales (row_scales bytes, weight rows).
    let row_bytes = inputs / 2;
    let row_scales = inputs / if layout == Nvfp4Layout::Sd4 { 32 } else { 16 };
    let scale_offset = align256(outputs * row_bytes);
    let paired = output == TileOutput::GateUpSwiglu;
    let b_rows = if paired { 64 } else { 128 };
    let maps = [
        TensorMapPlan {
            address: scratch.get(),
            rank: 3,
            dims: [row_bytes, rows64, if single { 1 } else { NATIVE_TERMS }],
            strides: [row_bytes, row_bytes * rows64],
            box_dims: [64, 128, 1],
            swizzle: TensorMapSwizzle::B64,
        },
        TensorMapPlan {
            address: at.weights.get(),
            rank: 2,
            dims: [row_bytes, outputs, 0],
            strides: [row_bytes, 0],
            box_dims: [64, b_rows, 0],
            swizzle: TensorMapSwizzle::B64,
        },
        TensorMapPlan {
            address: at.weights.get() + scale_offset,
            rank: 2,
            dims: [row_scales, outputs, 0],
            strides: [row_scales, 0],
            box_dims: [16, b_rows, 0],
            swizzle: TensorMapSwizzle::None,
        },
    ];
    plan.maps = Some(maps);
    let grid = rows64.div_ceil(128) * outputs.div_ceil(128);
    plan.push(Launch::new(
        match (output, single) {
            (TileOutput::Projection, false) => TILE,
            (TileOutput::Projection, true) => TILE_T1,
            (TileOutput::GateUpSwiglu, false) => GATE_UP,
            (TileOutput::GateUpSwiglu, true) => GATE_UP_T1,
        }[layout.index()],
        [grid as u32, 1, 1],
        [NATIVE_TILE_THREADS, 1, 1],
        if single {
            SINGLE_TERM_SHARED_BYTES
        } else {
            NATIVE_SHARED_BYTES
        },
        maps.iter()
            .fold(Arguments::new(), |args, map| args.tensor_map(*map))
            .pointer(scratch)
            .pointer(at.weights)
            .pointer(at.output)
            .u32(rows)
            .u32(in_features)
            .u32(out_features),
    ));
    plan
}

/// The checks every NVFP4 entry point makes first, up to the layout.
fn prepare(operands: &Nvfp4Operands) -> Result<Nvfp4Layout, PlanError> {
    let Nvfp4Operands {
        input,
        weights,
        output,
        rows,
        in_features,
        out_features,
        weights_byte_size,
    } = *operands;
    if input == DevicePtr::NULL
        || weights == DevicePtr::NULL
        || output == DevicePtr::NULL
        || rows == 0
        || in_features == 0
        || out_features == 0
    {
        return Err(PlanError::InvalidArgument);
    }
    let layout = nvfp4_layout(out_features, in_features, weights_byte_size).ok_or(PlanError::FormatMismatch)?;
    if !in_features.is_multiple_of(32) || !input.get().is_multiple_of(16) || !weights.get().is_multiple_of(16) {
        return Err(PlanError::InvalidArgument);
    }
    Ok(layout)
}

/// The launch of `linear_nvfp4_bf16`: 1 to 8 rows on the decode kernels, 9
/// to 32 on their grouped twins, and under exact numerics, for a prompt's rows (see [`route`]) or for a shape they do
/// not take, the scalar reference. `target_ctas` is [`skinny_target_ctas`] of the device; it picks the rows per CTA
/// of the 4-warp tile.
pub fn plan_linear(operands: &Nvfp4Operands, modes: Modes, target_ctas: u64) -> Result<Nvfp4Plan, PlanError> {
    let layout = prepare(operands)?;
    let Nvfp4Operands {
        input,
        weights,
        output,
        rows,
        in_features,
        out_features,
        ..
    } = *operands;
    let at = Pointers {
        input,
        weights,
        output,
        scratch: DevicePtr::NULL,
    };
    let launch = if modes.exact_numerics || prompt_rows(modes) || !decode_qualified(rows, in_features, out_features) {
        reference_launch(rows, in_features, out_features, layout, &at)
    } else {
        decode_launch(rows, in_features, out_features, layout, target_ctas, &at)
    };
    Ok(Nvfp4Plan::single(launch))
}

/// The launches of `linear_nvfp4_native_bf16`: the quantization of the
/// activations into `scratch`, then the skinny kernel (and its finish when split over K) or the tile kernel.
///
/// `scratch_byte_size` is the scratch's size, and `target_ctas` the blocks a skinny launch splits over K to reach
/// ([`skinny_target_ctas`] of the device). A prompt's rows (see [`route`]) take the tile kernel at any rows.
/// `single_term` asks for one activation term instead of two; it holds only for a prompt's rows, so a launch that is
/// not a prompt's keeps two whatever the row count. Where the native route declines, the refusal is
/// [`PlanError::RouteUnavailable`] and the caller runs [`plan_linear`] instead.
pub fn plan_native(
    operands: &Nvfp4Operands,
    scratch: DevicePtr,
    scratch_byte_size: u64,
    target_ctas: u64,
    modes: Modes,
    single_term: bool,
) -> Result<Nvfp4Plan, PlanError> {
    plan_native_output(
        operands,
        scratch,
        scratch_byte_size,
        target_ctas,
        modes,
        single_term,
        TileOutput::Projection,
    )
}

/// Whether the gate/up tile kernel takes a weight of `out_features` rows of `in_features` values stored in
/// `weights_byte_size` bytes: the tile route's input multiple (see [`plan_native`]) and an `out_features` that is a
/// multiple of 4. False for a byte size that is neither layout's.
pub fn gate_up_swiglu_shape(in_features: u32, out_features: u32, weights_byte_size: u64) -> bool {
    nvfp4_layout(out_features, in_features, weights_byte_size).is_some_and(|layout| {
        in_features.is_multiple_of(tile_scale_unit(layout == Nvfp4Layout::Sd4)) && out_features.is_multiple_of(4)
    })
}

/// The launches of `linear_nvfp4_native_gate_up_swiglu_bf16`: the quantization of the activations into `scratch`,
/// then the tile kernel whose epilogue is the SwiGLU. `operands.weights` holds the gate rows, then the up rows
/// (`out_features` of them, a multiple of 4), and the output is `out_features / 2` values a row: the gate and the up
/// value rounded to BF16, then `silu(gate) * up` rounded to BF16, bit for bit the BF16 linear followed by the
/// elementwise SwiGLU kernel. A row's value does not depend on the other rows.
///
/// Only a prompt's rows have the kernel: a launch whose rows are not a prompt's (decode, verification, exact numerics),
/// a shape [`gate_up_swiglu_shape`] declines and an output not aligned to 4 bytes, are refused with
/// [`PlanError::RouteUnavailable`], and the caller runs [`plan_native`] and the SwiGLU instead. The other arguments are
/// those of [`plan_native`].
pub fn plan_native_gate_up_swiglu(
    operands: &Nvfp4Operands,
    scratch: DevicePtr,
    scratch_byte_size: u64,
    target_ctas: u64,
    modes: Modes,
    single_term: bool,
) -> Result<Nvfp4Plan, PlanError> {
    if !prompt_rows(modes)
        || !gate_up_swiglu_shape(operands.in_features, operands.out_features, operands.weights_byte_size)
        || !operands.output.get().is_multiple_of(4)
    {
        return Err(PlanError::RouteUnavailable);
    }
    plan_native_output(
        operands,
        scratch,
        scratch_byte_size,
        target_ctas,
        modes,
        single_term,
        TileOutput::GateUpSwiglu,
    )
}

fn plan_native_output(
    operands: &Nvfp4Operands,
    scratch: DevicePtr,
    scratch_byte_size: u64,
    target_ctas: u64,
    modes: Modes,
    single_term: bool,
    output_kind: TileOutput,
) -> Result<Nvfp4Plan, PlanError> {
    let Nvfp4Operands {
        input,
        weights,
        output,
        rows,
        in_features,
        out_features,
        ..
    } = *operands;
    // Activations are quantized, so exact numerics keep the scalar reference.
    if !in_features.is_multiple_of(128) || modes.exact_numerics {
        return Err(PlanError::RouteUnavailable);
    }
    let layout = prepare(operands)?;
    let (rows64, inputs, outputs) = (u64::from(rows), u64::from(in_features), u64::from(out_features));
    let skinny = !prompt_rows(modes) && skinny_route(rows64, inputs);
    if skinny && output_kind == TileOutput::GateUpSwiglu {
        return Err(PlanError::RouteUnavailable);
    }
    // The tile kernels' maps need 16-byte strides: the scale rows and an aligned scratch.
    let scale_unit = tile_scale_unit(layout == Nvfp4Layout::Sd4);
    if !skinny && (!in_features.is_multiple_of(scale_unit) || !scratch.get().is_multiple_of(16)) {
        return Err(PlanError::RouteUnavailable);
    }
    let needed = if skinny {
        nvfp4_native_scratch_bytes(rows64, inputs, outputs, target_ctas)
    } else {
        activation_bytes(rows64, inputs)
    };
    if scratch == DevicePtr::NULL || scratch_byte_size < needed {
        return Err(PlanError::InvalidArgument);
    }
    if rows64.div_ceil(128) * outputs.div_ceil(128) > MAX_GRID {
        return Err(PlanError::SizeOverflow);
    }
    let at = Pointers {
        input,
        weights,
        output,
        scratch,
    };
    Ok(native_launches(
        rows,
        in_features,
        out_features,
        layout,
        target_ctas,
        NativeKernel::of(skinny, single_term && prompt_rows(modes)),
        output_kind,
        &at,
    ))
}

impl Nvfp4Route {
    /// The launches of the route as lines of the shape recorder's format, without arguments: the library queues them
    /// itself, so the geometry is what it computes for the shape. `single_term` takes effect on the tile route only.
    pub fn lines(
        self,
        rows: u32,
        in_features: u32,
        out_features: u32,
        sd4: bool,
        target_ctas: u64,
        single_term: bool,
    ) -> Vec<String> {
        let layout = if sd4 { Nvfp4Layout::Sd4 } else { Nvfp4Layout::Plain };
        let at = Pointers {
            input: DevicePtr::NULL,
            weights: DevicePtr::NULL,
            output: DevicePtr::NULL,
            scratch: DevicePtr::NULL,
        };
        let plan = match self {
            Nvfp4Route::DecodeRows { rows: count } => Nvfp4Plan::single(decode_launch(
                count,
                in_features,
                out_features,
                layout,
                target_ctas,
                &at,
            )),
            Nvfp4Route::DecodeGroups { groups } => Nvfp4Plan::single(decode_launch(
                groups * 8,
                in_features,
                out_features,
                layout,
                target_ctas,
                &at,
            )),
            Nvfp4Route::Reference => Nvfp4Plan::single(reference_launch(rows, in_features, out_features, layout, &at)),
            Nvfp4Route::Native { skinny } => native_launches(
                rows,
                in_features,
                out_features,
                layout,
                target_ctas,
                NativeKernel::of(skinny, single_term),
                TileOutput::Projection,
                &at,
            ),
        };
        plan.launches()
            .iter()
            .map(|launch| {
                let [gx, gy, gz] = launch.grid;
                let [bx, by, bz] = launch.block;
                format!(
                    "{} grid={gx},{gy},{gz} block={bx},{by},{bz} smem={}",
                    launch.kernel.name(),
                    launch.shared_bytes
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests;
