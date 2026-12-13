//! The rates a trellis calibration rounds each linear at, checked before the run touches the card or the directory.
//!
//! The allocation of `exl3::allocation` can name a rate the kernels do not have (1, 7 or 8 bits), and the Viterbi
//! scratch must hold one tile of the largest rate the run rounds at (the MTP block's included). Both are refused here,
//! so a run that cannot finish is refused before it starts.

use std::collections::HashMap;

use sha2::{Digest, Sha256};

use super::CalibrateError;
use crate::exl3::MTP_BITS;
use crate::exl3::allocation::{Linear, allocate};
use crate::trellis::Rate;

/// The bits per weight of every budgeted linear of a trellis run, and the target they average to.
#[derive(Clone, Debug, PartialEq)]
pub struct Allocation {
    target: f64,
    /// By tensor name (without `.weight`), sorted by name.
    rates: Vec<(String, f64)>,
}

impl Allocation {
    /// The allocation of `linears` over a `layers`-layer stack for the average `target`, when every rate it names is
    /// one the kernels have and `scratch_bytes` of Viterbi scratch holds one tile of each of them and of the MTP rate.
    pub fn refuse(
        linears: &[Linear],
        layers: usize,
        target: f64,
        scratch_bytes: u64,
    ) -> Result<Allocation, CalibrateError> {
        let allocated =
            allocate(linears, layers, target).map_err(|error| CalibrateError::Invalid(error.to_string()))?;
        let mut rates = allocated;
        rates.sort_by(|left, right| left.0.cmp(&right.0));
        for (name, bits) in &rates {
            Rate::new(*bits).map_err(|error| {
                CalibrateError::Invalid(format!(
                    "--bits {target} gives {name} {bits} bits per weight, which the trellis kernels do not have ({error})"
                ))
            })?;
        }
        let largest = rates
            .iter()
            .map(|(_, bits)| *bits)
            .chain([f64::from(MTP_BITS)])
            .map(|bits| Rate::new(bits).map(|rate| (bits, rate.scratch_bytes(1))))
            .try_fold((0.0, 0), |most: (f64, u64), found| {
                found.map(|found| if found.1 > most.1 { found } else { most })
            })
            .map_err(|error| CalibrateError::Invalid(error.to_string()))?;
        if scratch_bytes < largest.1 {
            return Err(CalibrateError::Invalid(format!(
                "--viterbi-scratch-mib: {scratch_bytes} bytes of Viterbi scratch hold no tile at {} bits (one needs {})",
                largest.0, largest.1
            )));
        }
        Ok(Allocation { target, rates })
    }

    /// The average bits per weight asked for.
    pub fn target(&self) -> f64 {
        self.target
    }

    /// The rate of `tensor`, if it is budgeted.
    pub fn rate(&self, tensor: &str) -> Option<f64> {
        self.rates
            .binary_search_by(|(name, _)| name.as_str().cmp(tensor))
            .ok()
            .map(|at| self.rates[at].1)
    }

    /// Every rate by tensor name, as the writer takes them.
    pub fn by_linear(&self) -> HashMap<String, f64> {
        self.rates.iter().cloned().collect()
    }

    /// Names the allocation in the resume key: another allocation is another run.
    pub fn digest(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(self.target.to_le_bytes());
        for (name, bits) in &self.rates {
            hash.update(name.as_bytes());
            hash.update([0]);
            hash.update(bits.to_le_bytes());
        }
        format!("{:x}", hash.finalize())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
#[path = "../../tests/unit/calibrate/allocation.rs"]
mod tests;
