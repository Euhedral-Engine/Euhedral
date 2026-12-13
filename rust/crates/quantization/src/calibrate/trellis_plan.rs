//! The parts of a trellis layer that touch no device: where a linear's rows sit in the layer's objects, how many lanes
//! the card holds, and the result in the shape the writer takes.
//!
//! The layer's weights live in fused objects (q, k and v in one, gate and up in one). A linear is rounded from its own
//! `[n, k]` buffer, gathered from the object, and its decoded rows go back to where they came from.

use super::CalibrateError;
use crate::exl3::{Quantized as Written, linears::Placement};

/// BF16 bytes of a weight.
const BF16_BYTES: u64 = 2;

/// A run of rows moved between a linear's own buffer and the object that holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowCopy {
    /// The object's name.
    pub object: String,
    /// Byte offset of the first row in the object.
    pub object_offset: u64,
    /// Byte offset of the first row in the linear's own buffer.
    pub linear_offset: u64,
    pub bytes: u64,
}

/// The copies that gather (or, the other way, scatter) the `rows` rows of a linear of `columns` columns, from its
/// placements. Refused unless the placements cover every row exactly once.
pub fn row_copies(placements: &[Placement], rows: u64, columns: u64) -> Result<Vec<RowCopy>, CalibrateError> {
    let row_bytes = BF16_BYTES * columns;
    let mut covered =
        vec![false; usize::try_from(rows).map_err(|_| CalibrateError::Invalid("too many rows".to_owned()))?];
    let mut copies = Vec::with_capacity(placements.len());
    for placement in placements {
        let end = placement.linear_row.checked_add(placement.rows);
        let Some(end) = end.filter(|end| *end <= rows) else {
            return Err(CalibrateError::Failed(format!(
                "{} rows from row {} lie outside a linear of {rows} rows",
                placement.rows, placement.linear_row
            )));
        };
        for row in placement.linear_row..end {
            let seen = &mut covered[row as usize];
            if *seen {
                return Err(CalibrateError::Failed(format!("row {row} of a linear is placed twice")));
            }
            *seen = true;
        }
        copies.push(RowCopy {
            object: placement.object.clone(),
            object_offset: placement.object_row * row_bytes,
            linear_offset: placement.linear_row * row_bytes,
            bytes: placement.rows * row_bytes,
        });
    }
    match covered.iter().position(|seen| !seen) {
        Some(row) => Err(CalibrateError::Failed(format!("row {row} of a linear is in no object"))),
        None => Ok(copies),
    }
}

/// How many linears the card rounds at once: as many as fit in `device` bytes and in `pinned` bytes when each takes
/// `peak_device` and `peak_pinned`, at most `most`. None when not even one fits.
pub fn lanes_that_fit(
    (peak_device, peak_pinned): (u64, u64),
    (device, pinned): (u64, u64),
    most: usize,
) -> Option<usize> {
    let by = |capacity: u64, peak: u64| capacity.checked_div(peak).unwrap_or(u64::MAX);
    let fit = by(device, peak_device).min(by(pinned, peak_pinned));
    let fit = usize::try_from(fit.min(most as u64)).unwrap_or(most);
    (fit >= 1).then_some(fit)
}

/// The bytes a layer holds on the card while it is rounded, besides its own weights and Hessians: a gathered copy of
/// each quantized linear's weight and its decoded result, from the linears' `numel`.
pub fn held_bytes(numel: impl IntoIterator<Item = u64>) -> u64 {
    numel.into_iter().map(|numel| 2 * BF16_BYTES * numel).sum()
}

/// The result the writer takes: the packed words as the signed 16-bit values the file stores.
pub fn written(trellis: Vec<u16>, suh: Vec<u16>, svh: Vec<u16>) -> Written {
    Written {
        trellis: trellis.into_iter().map(|word| word as i16).collect(),
        suh,
        svh,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
#[path = "../../tests/unit/calibrate/trellis_plan.rs"]
mod tests;
