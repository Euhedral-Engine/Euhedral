//! The SD4 scale table of a tensor from its per-nearest-code costs, on the host in `f64`: the cost bounds, then a
//! dynamic program over the table's ascending entries.

/// The finite E4M3 magnitudes: codes 0 to 126.
pub const CODES: usize = 127;
/// Entries of a table.
pub const ENTRIES: usize = 16;
/// How many codes above the nearest one a block's scale may be, before it costs the block's whole energy.
pub const ABOVE: usize = 40;

/// The table for costs `costs[nearest][code]` (measured from `below` codes under to [`ABOVE`] over each nearest
/// code), the energy and the block count of each nearest code: the [`ENTRIES`] ascending E4M3 codes that minimise the
/// summed least cost of every nearest code.
///
/// # Panics
/// If `costs` is not [`CODES`] by [`CODES`], or `energy` or `counts` is not [`CODES`] long.
pub fn choose(costs: &[Vec<f64>], energy: &[f64], counts: &[u64], below: usize) -> [u8; ENTRIES] {
    let bounded = bounds(costs, energy, counts, below);
    let table = table(&bounded);
    let mut bytes = [0u8; ENTRIES];
    for (byte, code) in bytes.iter_mut().zip(table) {
        // A code is under 127.
        *byte = code as u8;
    }
    bytes
}

/// Too far above costs the blocks' energy, too far below is not allowed, and a nearest code without blocks costs
/// nothing.
fn bounds(costs: &[Vec<f64>], energy: &[f64], counts: &[u64], below: usize) -> Vec<Vec<f64>> {
    assert!(costs.len() == CODES && costs.iter().all(|row| row.len() == CODES));
    assert!(energy.len() == CODES && counts.len() == CODES);
    (0..CODES)
        .map(|nearest| {
            (0..CODES)
                .map(|code| {
                    let mut cost = costs[nearest][code];
                    if code > nearest + ABOVE {
                        cost = energy[nearest];
                    }
                    if code + below < nearest {
                        cost = f64::INFINITY;
                    }
                    if counts[nearest] == 0 {
                        cost = 0.0;
                    }
                    cost
                })
                .collect()
        })
        .collect()
}

/// The dynamic program over the ascending entries; a tie goes to the earliest choice.
fn table(costs: &[Vec<f64>]) -> [usize; ENTRIES] {
    let n = CODES;
    let mut below = vec![0.0f64; n];
    let mut above = vec![0.0f64; n];
    for b in 0..n {
        for row in &costs[..b] {
            below[b] += row[b];
        }
        for row in &costs[b..] {
            above[b] += row[b];
        }
    }
    let mut segment = vec![vec![f64::INFINITY; n]; n];
    for a in 0..n {
        for b in a + 1..n {
            let mut sum = 0.0f64;
            for row in &costs[a..b] {
                sum += row[a].min(row[b]);
            }
            segment[a][b] = sum;
        }
    }
    let mut best = below;
    let mut previous: Vec<Vec<usize>> = Vec::with_capacity(ENTRIES - 1);
    for _ in 0..ENTRIES - 1 {
        let mut argmin = vec![0usize; n];
        let mut next = vec![0.0f64; n];
        for b in 0..n {
            let mut choice = 0;
            let mut least = best[0] + segment[0][b];
            for a in 1..n {
                let total = best[a] + segment[a][b];
                if total < least {
                    least = total;
                    choice = a;
                }
            }
            argmin[b] = choice;
            next[b] = least;
        }
        previous.push(argmin);
        best = next;
    }
    let mut last = 0;
    for b in 1..n {
        if best[b] + above[b] < best[last] + above[last] {
            last = b;
        }
    }
    let mut table = [0usize; ENTRIES];
    table[0] = last;
    for (index, step) in previous.iter().rev().enumerate() {
        table[index + 1] = step[table[index]];
    }
    table.sort_unstable();
    table
}

#[cfg(test)]
#[path = "../../tests/unit/gptq/sd4.rs"]
mod tests;
