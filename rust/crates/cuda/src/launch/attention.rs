//! The attention launches: plain functions from a shape to the launches that run it, in order, with their grids,
//! blocks, dynamic shared bytes and arguments.
//!
//! Each function pushes its [`Launch`]es into the caller's sink as it plans them and allocates nothing. A shape the
//! kernels refuse returns the matching [`PlanError`]; launches already pushed stay pushed. Row-exact execution and exact
//! numerics are explicit values in [`Modes`].

use crate::DevicePtr;
use crate::kernel;
use crate::launch::catalog::{Arguments, KernelId, Launch};
use crate::types::{DEFAULT_FUSED_VERIFY_FROM, FUSED_ROWS, Modes, Partials, PlanError, advance};

/// The format of the KV cache pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheFormat {
    Nvfp4,
    Fp8,
    Bf16,
}

/// The attention kernels over one cache format (`struct attention_kernels`).
struct Kernels {
    append: KernelId,
    prefill: KernelId,
    prefill_exact: KernelId,
    prefill_fold: KernelId,
    decode: KernelId,
    decode_exact: KernelId,
    decode_gqa: KernelId,
    merge: KernelId,
    decode_rows: KernelId,
    decode_gqa_rows: KernelId,
    merge_rows: KernelId,
    /// `fused[t - 2]` serves `t` mma tiles; NVFP4 only.
    fused: Option<[KernelId; 5]>,
}

const NVFP4: Kernels = Kernels {
    append: kernel!("euhedral_attention_kv_append_nvfp4"),
    prefill: kernel!("euhedral_attention_prefill32_nvfp4"),
    prefill_exact: kernel!("euhedral_attention_prefill32_nvfp4_exact"),
    prefill_fold: kernel!("euhedral_attention_prefill_fold_nvfp4"),
    decode: kernel!("euhedral_attention_decode_nvfp4"),
    decode_exact: kernel!("euhedral_attention_decode_nvfp4_exact"),
    decode_gqa: kernel!("euhedral_attention_decode_gqa_nvfp4"),
    merge: kernel!("euhedral_attention_merge_nvfp4"),
    decode_rows: kernel!("euhedral_attention_decode_nvfp4_rows"),
    decode_gqa_rows: kernel!("euhedral_attention_decode_gqa_nvfp4_rows"),
    merge_rows: kernel!("euhedral_attention_merge_nvfp4_rows"),
    fused: Some([
        kernel!("euhedral_attention_decode_gqa_nvfp4_fused2"),
        kernel!("euhedral_attention_decode_gqa_nvfp4_fused3"),
        kernel!("euhedral_attention_decode_gqa_nvfp4_fused4"),
        kernel!("euhedral_attention_decode_gqa_nvfp4_fused5"),
        kernel!("euhedral_attention_decode_gqa_nvfp4_fused6"),
    ]),
};

const BF16: Kernels = Kernels {
    append: kernel!("euhedral_attention_kv_append_bf16"),
    prefill: kernel!("euhedral_attention_prefill32_bf16"),
    prefill_exact: kernel!("euhedral_attention_prefill32_bf16_exact"),
    prefill_fold: kernel!("euhedral_attention_prefill_fold_bf16"),
    decode: kernel!("euhedral_attention_decode_bf16"),
    decode_exact: kernel!("euhedral_attention_decode_bf16_exact"),
    decode_gqa: kernel!("euhedral_attention_decode_gqa_bf16"),
    merge: kernel!("euhedral_attention_merge_bf16"),
    decode_rows: kernel!("euhedral_attention_decode_bf16_rows"),
    decode_gqa_rows: kernel!("euhedral_attention_decode_gqa_bf16_rows"),
    merge_rows: kernel!("euhedral_attention_merge_bf16_rows"),
    fused: None,
};

const FP8: Kernels = Kernels {
    append: kernel!("euhedral_attention_kv_append_fp8"),
    prefill: kernel!("euhedral_attention_prefill32_fp8"),
    prefill_exact: kernel!("euhedral_attention_prefill32_fp8_exact"),
    prefill_fold: kernel!("euhedral_attention_prefill_fold_fp8"),
    decode: kernel!("euhedral_attention_decode_fp8"),
    decode_exact: kernel!("euhedral_attention_decode_fp8_exact"),
    decode_gqa: kernel!("euhedral_attention_decode_gqa_fp8"),
    merge: kernel!("euhedral_attention_merge_fp8"),
    decode_rows: kernel!("euhedral_attention_decode_fp8_rows"),
    decode_gqa_rows: kernel!("euhedral_attention_decode_gqa_fp8_rows"),
    merge_rows: kernel!("euhedral_attention_merge_fp8_rows"),
    fused: None,
};

impl CacheFormat {
    const fn kernels(self) -> &'static Kernels {
        match self {
            CacheFormat::Nvfp4 => &NVFP4,
            CacheFormat::Fp8 => &FP8,
            CacheFormat::Bf16 => &BF16,
        }
    }
}

const QK_NORM_ROPE: KernelId = kernel!("euhedral_attention_qk_norm_rope_bf16");
const QK_NORM_ROPE_ROWS: KernelId = kernel!("euhedral_attention_qk_norm_rope_rows_bf16");

/// The reset of the folded prefill's counters, which runs before each fold launch.
const FOLD_RESET: KernelId = kernel!("euhedral_attention_prefill_fold_reset");
/// The threads of a block of [`FOLD_RESET`], one counter each.
const FOLD_RESET_THREADS: u32 = 256;
/// The dynamic shared bytes of the folded prefill kernel.
const FOLD_SHARED_BYTES: u32 = 67584;
/// The key tiles (32 keys each) of one piece of the folded prefill: a query row's keys are cut into pieces of
/// `32 * FOLD_PIECE_TILES` keys aligned to key 0 (`fa2fold::kPieceTiles`).
pub const FOLD_PIECE_TILES: u64 = 128;
/// The floats of one row-head state of the folded prefill: 256 unnormalised output values, the maximum and the
/// denominator (`fa2fold::kStateFloats`).
const STATE_FLOATS: u64 = 258;
/// The only head dimension the kernels serve (`head_dim == 256` checks).
const HEAD_DIM: u32 = 256;

/// Two FP16 V tiles, the scores and probabilities of each query tile,
/// four raw K and V tiles, the pair table and the mbarriers.
const fn fused_shared_bytes(tiles: u32) -> u32 {
    2 * 16 * 264 * 2 + tiles * 1024 + tiles * 768 + 2 * 4 * 16 * 144 + 1024 + 8 * (12 + 4 * tiles)
}

/// The most key splits a verified row holds partials for (`query_heads * 64 * 258` floats per row).
pub const MAX_VERIFY_SPLITS: u32 = 64;

/// The key splits of the NVFP4 GQA decode kernels (one-row, row twin, fused kernel and merge) for a row of `keys` keys
/// on a grid of `key_heads` KV heads: 32-key splits, at most [`MAX_VERIFY_SPLITS`] and, when `ctas` is not 0, at most
/// `ctas / key_heads` (at least 1), so that the grid fits one wave of `ctas` CTAs. One row at a position and a
/// verified row at the same position take the same count, so they reduce in the same order. The kernels compute the
/// same count from the row's length (`attention_verify_splits`).
pub const fn verify_splits(keys: u32, key_heads: u32, ctas: u32) -> u32 {
    let mut most = MAX_VERIFY_SPLITS;
    if ctas != 0 && key_heads != 0 {
        let wave = ctas / key_heads;
        let wave = if wave == 0 { 1 } else { wave };
        if wave < most {
            most = wave;
        }
    }
    let wanted = keys.div_ceil(32);
    if wanted < most { wanted } else { most }
}

/// The CTA bound of the GQA decode launches over `format`'s cache: one wave of the device (`sm_count` CTAs, the bound
/// of the key splits of every NVFP4 GQA decode launch: the one-row kernel, the row twin, the fused verifier and their
/// merges) for NVFP4, and 0 (no bound, 64 splits) for BF16. `sm_count` 0 gives no bound for NVFP4 either.
pub const fn decode_ctas(format: CacheFormat, sm_count: u32) -> u32 {
    match format {
        CacheFormat::Nvfp4 => sm_count,
        CacheFormat::Fp8 | CacheFormat::Bf16 => 0,
    }
}

fn fused_from_keys(table: &[u32; FUSED_ROWS], rows: u32) -> u32 {
    table.get(rows as usize).copied().unwrap_or(u32::MAX)
}

fn launch(kernel: KernelId, grid: [u32; 3], block: u32, shared_bytes: u32, args: Arguments) -> Launch {
    Launch::new(kernel, grid, [block, 1, 1], shared_bytes, args)
}

/// The shape of `attention_kv_append_{nvfp4,fp8,bf16}`.
#[derive(Clone, Copy, Debug)]
pub struct AppendShape {
    pub query_key: DevicePtr,
    pub gate_value: DevicePtr,
    pub key_cache: DevicePtr,
    pub value_cache: DevicePtr,
    pub position: DevicePtr,
    pub rows: u32,
    pub query_width: u32,
    pub key_value_width: u32,
    /// The host's copy of the position (only validated; the kernel reads `position`).
    pub start_position: u64,
}

/// One launch.
pub fn plan_kv_append(
    format: CacheFormat,
    shape: &AppendShape,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let s = shape;
    if s.query_key.is_null()
        || s.gate_value.is_null()
        || s.key_cache.is_null()
        || s.value_cache.is_null()
        || s.position.is_null()
        || s.rows == 0
        || s.query_width == 0
        || s.key_value_width == 0
        || !s.query_width.is_multiple_of(s.key_value_width)
        || !s.key_value_width.is_multiple_of(256)
        || !s.query_width.is_multiple_of(256)
        || s.start_position > u64::from(u32::MAX) - u64::from(s.rows)
    {
        return Err(PlanError::InvalidArgument);
    }
    let count = u64::from(s.rows) * u64::from(s.key_value_width);
    if count > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.query_key)
        .pointer(s.gate_value)
        .pointer(s.key_cache)
        .pointer(s.value_cache)
        .u32(s.rows)
        .u32(s.query_width)
        .u32(s.key_value_width)
        .pointer(s.position);
    let grid = (count / 256).div_ceil(4) as u32;
    sink(launch(format.kernels().append, [grid, 1, 1], 128, 0, args));
    Ok(())
}

/// The shape of `attention_qk_norm_rope_bf16`.
#[derive(Clone, Copy, Debug)]
pub struct RopeShape {
    pub query_key: DevicePtr,
    pub query_norm: DevicePtr,
    pub key_norm: DevicePtr,
    pub output: DevicePtr,
    pub position: DevicePtr,
    pub rows: u32,
    pub query_heads: u32,
    pub key_value_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub start_position: u64,
    pub epsilon: f32,
    pub rope_theta: f64,
}

/// The QK norm and RoPE launch. The launch modes are `modes`.
pub fn plan_qk_norm_rope(shape: &RopeShape, modes: Modes, sink: &mut impl FnMut(Launch)) -> Result<(), PlanError> {
    plan_rope(shape, 0, modes, sink)
}

fn plan_rope(
    shape: &RopeShape,
    position_offset: u64,
    modes: Modes,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let s = shape;
    let row_exact = modes.row_exact;
    let row_exact_heads = s.rows > 1 && row_exact;
    // past u32 blocks, one row at a time.
    if row_exact_heads
        && !s.query_key.is_null()
        && !s.output.is_null()
        && u64::from(s.rows) * (u64::from(s.query_heads) + u64::from(s.key_value_heads)) > u64::from(u32::MAX)
    {
        let width = (u64::from(s.query_heads) + u64::from(s.key_value_heads)) * u64::from(s.head_dim) * 2;
        for row in 0..s.rows {
            let step = u64::from(row).wrapping_mul(width);
            let one = RopeShape {
                query_key: advance(s.query_key, step),
                output: advance(s.output, step),
                rows: 1,
                start_position: s.start_position.wrapping_add(u64::from(row)),
                ..*s
            };
            plan_rope(&one, position_offset.wrapping_add(u64::from(row)), modes, sink)?;
        }
        return Ok(());
    }
    if s.query_key.is_null()
        || s.query_norm.is_null()
        || s.key_norm.is_null()
        || s.output.is_null()
        || s.position.is_null()
        || s.rows == 0
        || s.query_heads == 0
        || s.key_value_heads == 0
        || !s.query_heads.is_multiple_of(s.key_value_heads)
        || s.head_dim != HEAD_DIM
        || s.rotary_dim == 0
        || s.rotary_dim > s.head_dim
        || (s.rotary_dim & 1) != 0
        || s.start_position > u64::MAX - u64::from(s.rows)
        || !s.epsilon.is_finite()
        || s.epsilon <= 0.0
        || !s.rope_theta.is_finite()
        || s.rope_theta <= 0.0
    {
        return Err(PlanError::InvalidArgument);
    }
    let heads = u64::from(s.query_heads) + u64::from(s.key_value_heads);
    let blocks = u64::from(s.rows) * heads;
    if heads > u64::from(u32::MAX) || blocks > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    let args = Arguments::new()
        .pointer(s.query_key)
        .pointer(s.query_norm)
        .pointer(s.key_norm)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.query_heads)
        .u32(s.key_value_heads)
        .u32(s.head_dim)
        .u32(s.rotary_dim)
        .pointer(s.position)
        .u64(position_offset)
        .f32(s.epsilon)
        .f64(s.rope_theta);
    // a single row keeps one CTA per head; from two rows one CTA per row.
    if s.rows > 1 && !row_exact_heads {
        sink(launch(QK_NORM_ROPE_ROWS, [s.rows, 1, 1], 256, 0, args));
    } else {
        sink(launch(QK_NORM_ROPE, [blocks as u32, 1, 1], s.head_dim, 0, args));
    }
    Ok(())
}

/// The shape of `attention_causal_{nvfp4,fp8,bf16}`.
#[derive(Clone, Copy, Debug)]
pub struct CausalShape {
    pub query_key: DevicePtr,
    pub gate: DevicePtr,
    pub keys: DevicePtr,
    pub values: DevicePtr,
    pub output: DevicePtr,
    /// The decode partials (`query_heads * 64 * 258` floats per row); null when the caller brings none.
    pub scratch: DevicePtr,
    pub position: DevicePtr,
    /// The fold state of the folded prefill; none when the caller brings none ([`Partials::NONE`]).
    pub partials: Partials,
    pub rows: u32,
    pub query_heads: u32,
    pub key_heads: u32,
    pub head_dim: u32,
    pub cache_length: u32,
    /// The host's copy of the quantum's position, which sizes the grids.
    pub start: u64,
}

/// Causal attention over one cache format, with the position check.
pub fn plan_causal(
    format: CacheFormat,
    shape: &CausalShape,
    modes: Modes,
    sm_count: u32,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    plan_causal_with(format, shape, modes, &DEFAULT_FUSED_VERIFY_FROM, sm_count, sink)
}

/// [`plan_causal`] with `fused_from`, the fewest keys at which the fused verifier kernel serves each count of verified
/// rows (`kernels.fused-verify-from`); the default table is [`DEFAULT_FUSED_VERIFY_FROM`]. `sm_count` is the device's
/// streaming multiprocessors, which size the key splits of the NVFP4 GQA decode from 2048 keys ([`verify_splits`]);
/// 0 keeps 64 splits.
pub fn plan_causal_with(
    format: CacheFormat,
    shape: &CausalShape,
    modes: Modes,
    fused_from: &[u32; FUSED_ROWS],
    sm_count: u32,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    if shape.position.is_null() {
        return Err(PlanError::InvalidArgument);
    }
    plan_causal_at(format, shape, 0, modes, fused_from, sm_count, sink)
}

fn plan_causal_at(
    format: CacheFormat,
    shape: &CausalShape,
    position_offset: u64,
    modes: Modes,
    fused_from: &[u32; FUSED_ROWS],
    sm_count: u32,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let kernels = format.kernels();
    let ctas = decode_ctas(format, sm_count);
    let s = shape;
    let rows = s.rows;
    let pointers =
        !s.query_key.is_null() && !s.gate.is_null() && !s.keys.is_null() && !s.values.is_null() && !s.output.is_null();
    // A prompt's rows take the fold at any rows, before the twins and decode.
    let prompt_fold = modes.prompt
        && !modes.row_exact
        && position_offset == 0
        && fold_serves(s.query_heads, s.key_heads, modes.exact_numerics);
    // the row twins.
    if rows > 1
        && !prompt_fold
        && (modes.row_exact || rows <= 8)
        && pointers
        && !s.scratch.is_null()
        && s.query_heads != 0
        && s.key_heads != 0
        && s.query_heads.is_multiple_of(s.key_heads)
        && s.head_dim == HEAD_DIM
        && rows <= 64
        && s.start <= u64::from(s.cache_length)
        && u64::from(rows) <= u64::from(s.cache_length) - s.start
        && s.start + u64::from(rows) <= u64::from(u32::MAX)
        && position_offset == 0
        && !modes.exact_numerics
    {
        plan_row_twins(kernels, s, fused_from, ctas, sink);
        return Ok(());
    }
    // row-exact: one-row decode per row, pointers advanced by the row's byte widths.
    if rows > 1 && modes.row_exact && !s.query_key.is_null() && !s.gate.is_null() && !s.output.is_null() {
        let width = (u64::from(s.query_heads) + u64::from(s.key_heads)) * u64::from(s.head_dim) * 2;
        let out = u64::from(s.query_heads) * u64::from(s.head_dim) * 2;
        for row in 0..rows {
            let one = CausalShape {
                query_key: advance(s.query_key, u64::from(row).wrapping_mul(width)),
                gate: advance(s.gate, u64::from(row).wrapping_mul(width)),
                output: advance(s.output, u64::from(row).wrapping_mul(out)),
                rows: 1,
                start: s.start.wrapping_add(u64::from(row)),
                ..*s
            };
            plan_causal_at(
                format,
                &one,
                position_offset.wrapping_add(u64::from(row)),
                modes,
                fused_from,
                sm_count,
                sink,
            )?;
        }
        return Ok(());
    }
    if !pointers
        || rows == 0
        || s.query_heads == 0
        || s.key_heads == 0
        || !s.query_heads.is_multiple_of(s.key_heads)
        || s.head_dim != HEAD_DIM
        || s.cache_length == 0
        || s.start > u64::from(s.cache_length)
        || u64::from(rows) > u64::from(s.cache_length) - s.start
        || (rows == 1 && !prompt_fold && s.scratch.is_null())
    {
        return Err(PlanError::InvalidArgument);
    }
    let grid = u64::from(rows).div_ceil(32) * u64::from(s.query_heads);
    if grid > u64::from(u32::MAX) || u64::from(s.query_heads) * 64 > u64::from(u32::MAX) {
        return Err(PlanError::SizeOverflow);
    }
    if rows > 1 || prompt_fold {
        return plan_prefill(kernels, s, grid as u32, modes.exact_numerics, prompt_fold, sink);
    }
    plan_decode(kernels, s, position_offset, modes.exact_numerics, ctas, sink);
    Ok(())
}

/// Row j is one-row decode at position `start + j`, all rows in one launch each for
/// decode, the fused verifier, GQA decode and merge.
fn plan_row_twins(
    kernels: &Kernels,
    s: &CausalShape,
    fused_from: &[u32; FUSED_ROWS],
    ctas: u32,
    sink: &mut impl FnMut(Launch),
) {
    let rows = s.rows;
    let (query_heads, key_heads) = (s.query_heads, s.key_heads);
    let group = query_heads / key_heads;
    let from = if group <= 8 { 2048 } else { u32::MAX };
    let first = (s.start as u32).wrapping_add(1);
    let last = (s.start as u32).wrapping_add(rows);
    let row_stride = u64::from(query_heads) * 64 * 258;
    if first < from {
        let below = if last < from { last } else { from - 1 };
        let splits = (below.wrapping_add(47) / 48).min(64);
        let args = Arguments::new()
            .pointer(s.query_key)
            .pointer(s.keys)
            .pointer(s.values)
            .u32(query_heads)
            .u32(key_heads)
            .pointer(s.position)
            .pointer(s.scratch)
            .u64(row_stride)
            .u32(from);
        sink(launch(
            kernels.decode_rows,
            [query_heads.wrapping_mul(splits), rows, 1],
            128,
            0,
            args,
        ));
    }
    if last >= from {
        // the fused kernel serves the rows that share the last row's split partition.
        let tiles = (rows.wrapping_mul(group).wrapping_add(7) / 8).max(2);
        let splits = verify_splits(last, key_heads, ctas);
        let fused_kernel = match kernels.fused {
            Some(fused) if tiles <= 6 && last >= fused_from_keys(fused_from, rows) => Some(fused[(tiles - 2) as usize]),
            _ => None,
        };
        if let Some(kernel) = fused_kernel {
            let args = Arguments::new()
                .pointer(s.query_key)
                .pointer(s.keys)
                .pointer(s.values)
                .u32(query_heads)
                .u32(key_heads)
                .pointer(s.position)
                .pointer(s.scratch)
                .u64(row_stride)
                .u32(rows)
                .u32(from)
                .u32(ctas);
            let grid = key_heads.wrapping_mul(splits);
            sink(launch(
                kernel,
                [grid, 1, 1],
                32 * (2 * tiles + 1),
                fused_shared_bytes(tiles),
                args,
            ));
        }
        let args = Arguments::new()
            .pointer(s.query_key)
            .pointer(s.keys)
            .pointer(s.values)
            .u32(query_heads)
            .u32(key_heads)
            .pointer(s.position)
            .pointer(s.scratch)
            .u64(row_stride)
            .u32(from)
            .u32(u32::from(fused_kernel.is_some()))
            .u32(ctas);
        sink(launch(
            kernels.decode_gqa_rows,
            [key_heads.wrapping_mul(splits), rows, 1],
            96,
            0,
            args,
        ));
    }
    let args = Arguments::new()
        .pointer(s.gate)
        .pointer(s.output)
        .pointer(s.scratch)
        .u32(query_heads)
        .u32(key_heads)
        .pointer(s.position)
        .u64(row_stride)
        .u32(from)
        .u32(ctas);
    sink(launch(kernels.merge_rows, [query_heads, rows, 1], 128, 0, args));
}

/// The key tiles (32 keys) of the unit of query tile `q` (16 rows) of a chunk of `rows` rows at `start` over
/// `cache_length` keys.
fn unit_tiles(q: u64, rows: u32, start: u64, cache_length: u32) -> u64 {
    (start + (16 * (q + 1)).min(u64::from(rows)))
        .min(u64::from(cache_length))
        .div_ceil(32)
}

/// The fewest rows of a chunk that is not a prompt's the folded prefill serves (with a cache of 2048 keys or more); a
/// chunk of 512 rows or more is served whatever its cache.
const FOLD_MIN_ROWS: u32 = 128;

/// Whether the folded prefill serves `query_heads` over `key_heads`: relaxed numerics and a group of 1 to 6 query
/// heads per KV head.
fn fold_serves(query_heads: u32, key_heads: u32, exact_numerics: bool) -> bool {
    key_heads != 0
        && query_heads.is_multiple_of(key_heads)
        && !exact_numerics
        && (1..=6).contains(&(query_heads / key_heads))
}

/// The bytes of fold state a chunk of up to `rows` rows over `key_heads` KV heads of `query_heads` query heads needs:
/// the counters (one ticket and one per unit of 16 rows and a KV head, 4 bytes each, rounded up to 256), then
/// [`STATE_FLOATS`] floats per unit, query head of its group and row. It depends on the rows and heads alone, never
/// on the context or the device. 0 when the folded prefill cannot serve the heads or numerics, or `rows` is 0.
pub fn prefill_partials_bytes(rows: u32, query_heads: u32, key_heads: u32, exact_numerics: bool) -> u64 {
    if rows == 0 || !fold_serves(query_heads, key_heads, exact_numerics) {
        return 0;
    }
    let group = u64::from(query_heads / key_heads);
    let units = u64::from(rows).div_ceil(16) * u64::from(key_heads);
    fold_counter_bytes(units) + units * group * 16 * STATE_FLOATS * 4
}

/// The counter bytes of the fold state of `units` units (`fa2fold::counter_bytes`).
fn fold_counter_bytes(units: u64) -> u64 {
    (4 * (units + 1)).div_ceil(256) * 256
}

/// The work items of a fold launch, one CTA each: per unit, the pieces of [`FOLD_PIECE_TILES`] key tiles its keys
/// span.
fn fold_items(s: &CausalShape) -> u64 {
    (0..u64::from(s.rows).div_ceil(16))
        .map(|q| unit_tiles(q, s.rows, s.start, s.cache_length).div_ceil(FOLD_PIECE_TILES))
        .sum::<u64>()
        * u64::from(s.key_heads)
}

/// More than one row not served by the twins, or the rows of a prompt the fold serves (`prompt_fold`, which may be
/// one row).
///
/// The folded prefill runs for a prompt's rows the fold serves, and for other rows the fold serves when the chunk
/// is 512 rows or more, or 128 rows or more over 2048 keys or more, and the caller brings fold state; the 32-row
/// tile kernel (or its exact twin) runs otherwise. The fold refuses state under [`prefill_partials_bytes`], and a
/// prompt's rows without state, with [`PlanError::InvalidArgument`].
fn plan_prefill(
    kernels: &Kernels,
    s: &CausalShape,
    grid: u32,
    exact: bool,
    prompt_fold: bool,
    sink: &mut impl FnMut(Launch),
) -> Result<(), PlanError> {
    let group = s.query_heads / s.key_heads;
    let wide = s.rows >= 512 || (s.rows >= FOLD_MIN_ROWS && u64::from(s.cache_length) >= 2048);
    let folds = prompt_fold || (fold_serves(s.query_heads, s.key_heads, exact) && wide && !s.partials.ptr.is_null());
    if folds {
        let state = s.partials.ptr;
        if state.is_null() || s.partials.bytes < prefill_partials_bytes(s.rows, s.query_heads, s.key_heads, exact) {
            return Err(PlanError::InvalidArgument);
        }
        let units = u64::from(s.rows).div_ceil(16) * u64::from(s.key_heads);
        let items = u32::try_from(fold_items(s)).map_err(|_| PlanError::SizeOverflow)?;
        let units = u32::try_from(units).map_err(|_| PlanError::SizeOverflow)?;
        let resets = units
            .checked_add(1)
            .ok_or(PlanError::SizeOverflow)?
            .div_ceil(FOLD_RESET_THREADS);
        sink(launch(
            FOLD_RESET,
            [resets, 1, 1],
            FOLD_RESET_THREADS,
            0,
            Arguments::new().pointer(state).u32(units),
        ));
        let args = Arguments::new()
            .pointer(s.query_key)
            .pointer(s.gate)
            .pointer(s.keys)
            .pointer(s.values)
            .pointer(s.output)
            .pointer(state)
            .u32(s.rows)
            .u32(s.query_heads)
            .u32(s.key_heads)
            .u32(s.cache_length)
            .u64(s.start);
        sink(launch(
            kernels.prefill_fold,
            [items, 1, 1],
            32 * (group + 2),
            FOLD_SHARED_BYTES,
            args,
        ));
        return Ok(());
    }
    let args = Arguments::new()
        .pointer(s.query_key)
        .pointer(s.gate)
        .pointer(s.keys)
        .pointer(s.values)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.query_heads)
        .u32(s.key_heads)
        .u32(s.head_dim)
        .u32(s.cache_length)
        .u64(s.start);
    let kernel = if exact { kernels.prefill_exact } else { kernels.prefill };
    sink(launch(kernel, [grid, 1, 1], 128, 0, args));
    Ok(())
}

/// One row, the decode kernel then the merge.
fn plan_decode(
    kernels: &Kernels,
    s: &CausalShape,
    position_offset: u64,
    exact: bool,
    ctas: u32,
    sink: &mut impl FnMut(Launch),
) {
    // each CTA scans about 48 keys.
    let length = (s.start as u32).wrapping_add(1);
    // The sums are u64, so the count does not wrap near u32::MAX keys.
    let mut splits = (u64::from(length) + 47).div_euclid(48).min(64) as u32;
    let mut decode = if exact { kernels.decode_exact } else { kernels.decode };
    let mut grid = s.query_heads.wrapping_mul(splits);
    let mut block = 128;
    // relaxed numerics from 2048 keys: one three-warp tensor-core CTA per (KV head, 32-key split).
    let group = s.query_heads / s.key_heads;
    if !exact && length >= 2048 && group <= 8 {
        splits = verify_splits(length, s.key_heads, ctas);
        decode = kernels.decode_gqa;
        grid = s.key_heads.wrapping_mul(splits);
        block = 96;
    }
    let args = Arguments::new()
        .pointer(s.query_key)
        .pointer(s.gate)
        .pointer(s.keys)
        .pointer(s.values)
        .pointer(s.output)
        .u32(s.rows)
        .u32(s.query_heads)
        .u32(s.key_heads)
        .u32(s.head_dim)
        .pointer(s.position)
        .u64(position_offset)
        .pointer(s.scratch)
        .u32(splits);
    sink(launch(decode, [grid, 1, 1], block, 0, args));
    let merge = Arguments::new()
        .pointer(s.gate)
        .pointer(s.output)
        .pointer(s.scratch)
        .u32(s.query_heads)
        .u32(s.key_heads)
        .u32(splits);
    sink(launch(kernels.merge, [s.query_heads, 1, 1], 128, 0, merge));
}

#[cfg(test)]
#[path = "../../tests/unit/launch/attention.rs"]
mod tests;
