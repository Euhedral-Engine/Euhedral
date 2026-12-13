//! The multiple-choice knapsack: one option per group, the most score under a byte budget.

use std::mem::swap;

use super::error::MixedError;

/// The most options one group may have: a choice is kept as a byte per group and budget step.
const MAX_OPTIONS: usize = 256;

/// The option of each group that maximizes the sum of `score` with the sum of `cost` at most `budget`, by dynamic
/// programming over the budget in steps of `unit` bytes: a cost counts as its nearest whole number of units (halves
/// up), the budget as its whole units. Of equal sums the lowest option of the earliest group that differs wins.
/// Time and memory are `O(groups * options * budget / unit)`.
///
/// Refuses a unit below one byte, score and cost that differ in shape, a negative cost, a count of units that does not
/// fit 31 bits, and, as [`MixedError::BudgetTooSmall`], a budget below the cheapest choices.
pub fn solve(score: &[Vec<f64>], cost: &[Vec<i64>], budget: i64, unit: i64) -> Result<Vec<usize>, MixedError> {
    if unit < 1 {
        return Err(MixedError::invalid("the unit must be at least one byte"));
    }
    if score.len() != cost.len() {
        return Err(MixedError::invalid("score and cost differ in groups"));
    }
    let groups = score.len();
    if budget < 0 {
        return Err(MixedError::BudgetTooSmall(budget));
    }
    let capacity = whole_units(budget / unit)?;
    let mut units: Vec<Vec<usize>> = Vec::with_capacity(groups);
    for i in 0..groups {
        if score[i].len() != cost[i].len() {
            return Err(MixedError::invalid(format!(
                "score and cost differ in options at group {i}"
            )));
        }
        if cost[i].len() > MAX_OPTIONS {
            return Err(MixedError::invalid(format!(
                "group {i} has more than {MAX_OPTIONS} options"
            )));
        }
        let mut row = Vec::with_capacity(cost[i].len());
        for &bytes in &cost[i] {
            if bytes < 0 {
                return Err(MixedError::invalid(format!("group {i} has a negative cost")));
            }
            row.push(whole_units(nearest(bytes as f64 / unit as f64))?);
        }
        units.push(row);
    }
    let mut choice = vec![vec![0u8; capacity + 1]; groups];
    let mut best = vec![0.0f64; capacity + 1];
    let mut next = vec![f64::NEG_INFINITY; capacity + 1];
    for i in 0..groups {
        next.fill(f64::NEG_INFINITY);
        let picked = &mut choice[i];
        for (k, &weight) in units[i].iter().enumerate() {
            let value = score[i][k];
            for b in weight..=capacity {
                let candidate = best[b - weight] + value;
                if candidate > next[b] {
                    next[b] = candidate;
                    picked[b] = k as u8;
                }
            }
        }
        swap(&mut best, &mut next);
    }
    if best[capacity] == f64::NEG_INFINITY {
        return Err(MixedError::BudgetTooSmall(budget));
    }
    let mut result = vec![0usize; groups];
    let mut remaining = capacity;
    for i in (0..groups).rev() {
        result[i] = usize::from(choice[i][remaining]);
        remaining -= units[i][result[i]];
    }
    Ok(result)
}

/// `x` rounded to the nearest whole number, halves up.
fn nearest(x: f64) -> i64 {
    let floor = x.floor();
    (if x - floor >= 0.5 { floor + 1.0 } else { floor }) as i64
}

fn whole_units(count: i64) -> Result<usize, MixedError> {
    i32::try_from(count)
        .ok()
        .and_then(|count| usize::try_from(count).ok())
        .ok_or_else(|| {
            MixedError::invalid(format!(
                "{count} units of the budget do not fit 31 bits: use a larger unit"
            ))
        })
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/knapsack.rs"]
mod tests;
