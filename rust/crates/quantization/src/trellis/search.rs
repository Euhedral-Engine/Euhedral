//! The decisions the quantizer takes on the host: the sign vectors, the tiles the global scale is searched on, the
//! candidate scales and the refinement of the best one. Pure functions of their inputs, so the choices are tested
//! without a device.

use std::array::from_fn;
use std::cmp::Ordering;

use euhedral_inference_runtime::java_random::SplittableRandom;

/// The share of the mean Hessian diagonal added as damping, and (twice) per Cholesky retry.
pub const SIGMA_REG: f64 = 0.025;

/// The most times a failed factorization is retried with more damping.
pub const CHOLESKY_RETRIES: u32 = 10;

/// Rows of the Hessian that LDLQ groups: the error of a span is fed back to the earlier rows in one product.
pub(super) const STRIP_SPAN: u32 = 128;

/// Width, in tiles, of the wrapped diagonal the scale search samples.
const DIAGONAL_WIDTH: usize = 3;

/// The coarse candidates: 0.1 to 1.9 in steps of 0.2.
pub(super) const COARSE: usize = 10;

/// The fine candidates around the best coarse one.
pub(super) const FINE: usize = 5;

/// The spacing of the fine candidates.
const FINE_STEP: f64 = 0.075;

/// Every third sample is rounded for the coarse candidates, every sample for the fine ones.
pub(super) const COARSE_STRIDE: u32 = 3;

/// `count` signs, each `1.0` or `-1.0`, from the generator in the order the generator's boolean draws give them.
pub(super) fn signs(random: &mut SplittableRandom, count: usize) -> Vec<f32> {
    (0..count)
        .map(|_| if random.next_boolean() { 1.0 } else { -1.0 })
        .collect()
}

/// How far the feedback of the rounding error grows the weights, by rate: the sampled tiles are scaled up by this so
/// the search sees what LDLQ will round.
pub(super) fn drift(bits: f64) -> f32 {
    let drift: f64 = if bits == 2.0 {
        1.018
    } else if bits == 2.5 {
        1.009
    } else if bits == 3.0 {
        1.004
    } else {
        1.0
    };
    drift as f32
}

/// The tiles the global scale is searched on, as tile coordinates in the `[k / 16, n / 16]` tile grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Samples {
    pub(super) tile_k: Vec<i32>,
    pub(super) tile_n: Vec<i32>,
}

impl Samples {
    pub(super) fn count(&self) -> usize {
        self.tile_k.len()
    }
}

/// How many tiles are sampled from a grid of `tiles_k` by `tiles_n`: a wrapped diagonal of width three plus the
/// highest and the lowest energy tiles.
pub(super) fn sample_count(tiles_k: usize, tiles_n: usize) -> usize {
    let (diagonal, extreme) = diagonal_and_extreme(tiles_k, tiles_n);
    diagonal * DIAGONAL_WIDTH + 2 * extreme
}

fn diagonal_and_extreme(tiles_k: usize, tiles_n: usize) -> (usize, usize) {
    let diagonal = tiles_k.max(tiles_n);
    let total = tiles_k * tiles_n;
    let extreme = (diagonal * DIAGONAL_WIDTH / 16).max(8).min(total.div_ceil(2));
    (diagonal, extreme)
}

/// The sampled tiles: the wrapped diagonal, then the `extreme` highest-energy tiles (highest first), then the
/// `extreme` lowest. Ties in energy are broken by the tile's index.
pub(super) fn sample_tiles(tiles_k: usize, tiles_n: usize, energy: &[f32]) -> Samples {
    let total = tiles_k * tiles_n;
    debug_assert_eq!(energy.len(), total, "one energy per tile");
    let (diagonal, extreme) = diagonal_and_extreme(tiles_k, tiles_n);
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&a, &b| compare(energy[a], energy[b]).then(a.cmp(&b)));
    let samples = diagonal * DIAGONAL_WIDTH + 2 * extreme;
    let (mut tile_k, mut tile_n) = (Vec::with_capacity(samples), Vec::with_capacity(samples));
    for i in 0..diagonal {
        for j in 0..DIAGONAL_WIDTH {
            tile_k.push((i % tiles_k) as i32);
            tile_n.push(((i + j) % tiles_n) as i32);
        }
    }
    for i in 0..extreme {
        let high = order[total - 1 - i];
        tile_k.push((high / tiles_n) as i32);
        tile_n.push((high % tiles_n) as i32);
    }
    for &low in &order[..extreme] {
        tile_k.push((low / tiles_n) as i32);
        tile_n.push((low % tiles_n) as i32);
    }
    Samples { tile_k, tile_n }
}

/// Orders energies with every NaN last, as a total order on the values.
fn compare(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => f64::from(a).total_cmp(&f64::from(b)),
    }
}

/// The coarse candidate scales.
pub(super) fn coarse_scales() -> [f64; COARSE] {
    from_fn(|i| 0.1 + 0.2 * i as f64)
}

/// The index of the smallest error; the first of equal ones.
pub(super) fn smallest(errors: &[f32]) -> usize {
    let mut best = 0;
    for (index, error) in errors.iter().enumerate().skip(1) {
        if *error < errors[best] {
            best = index;
        }
    }
    best
}

/// The fine candidate scales around `center`.
pub(super) fn fine_scales(center: f64) -> [f64; FINE] {
    from_fn(|i| center + FINE_STEP * (i as f64 - 2.0))
}

/// The global scale: the best fine candidate, moved by the minimum of the parabola through it and its neighbours
/// (at most half a step) when it is not at an end, and never below 0.01.
pub(super) fn refined_scale(fine: &[f64; FINE], errors: &[f32]) -> f32 {
    let best = smallest(errors);
    let mut offset = 0.0;
    if best > 0 && best < FINE - 1 {
        let (y0, y1, y2) = (
            f64::from(errors[best - 1]),
            f64::from(errors[best]),
            f64::from(errors[best + 1]),
        );
        let denominator = y0 - 2.0 * y1 + y2;
        offset = if denominator > 0.0 {
            0.5 * (y0 - y2) / denominator
        } else {
            0.0
        };
        offset = offset.clamp(-0.5, 0.5);
    }
    (fine[best] + offset * FINE_STEP).max(0.01) as f32
}

#[cfg(test)]
#[path = "../../tests/unit/trellis/search.rs"]
mod tests;
