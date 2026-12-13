//! The front of measured candidates over (KL, prefill microseconds per token, verification microseconds).

use std::cmp::Ordering;

/// What the front compares a measured candidate by.
pub trait Candidate {
    /// The KL divergence against the reference.
    fn kl(&self) -> f64;
    /// Prefill microseconds per token.
    fn prefill(&self) -> f64;
    /// Verification microseconds.
    fn decode(&self) -> f64;
    /// Whether the candidate fits the device.
    fn fits(&self) -> bool;
}

/// The positions in `measured` of the candidates that fit the device and that no other fitting candidate beats in all
/// three measures and in one strictly, by increasing KL. Of candidates equal in all three, the first measured stays
/// and the others are dropped; of equal KL the earlier position comes first.
pub fn front<C: Candidate>(measured: &[C]) -> Vec<usize> {
    let mut front = Vec::new();
    for (at, candidate) in measured.iter().enumerate() {
        if !candidate.fits() {
            continue;
        }
        let dominated = measured.iter().enumerate().any(|(other_at, other)| {
            other_at != at
                && other.fits()
                && (dominates(other, candidate) || (equal(other, candidate) && other_at < at))
        });
        if !dominated {
            front.push(at);
        }
    }
    front.sort_by(|a, b| compare(measured[*a].kl(), measured[*b].kl()));
    front
}

/// A total order with negative zero below zero and every NaN, whatever its sign bit, above every number and equal to
/// every other NaN.
fn compare(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.total_cmp(&b),
    }
}

fn equal<C: Candidate>(a: &C, b: &C) -> bool {
    a.kl() == b.kl() && a.prefill() == b.prefill() && a.decode() == b.decode()
}

fn dominates<C: Candidate>(a: &C, b: &C) -> bool {
    let no_worse = a.kl() <= b.kl() && a.prefill() <= b.prefill() && a.decode() <= b.decode();
    no_worse && !equal(a, b)
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/pareto.rs"]
mod tests;
