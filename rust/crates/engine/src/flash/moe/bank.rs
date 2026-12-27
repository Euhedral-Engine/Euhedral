//! Per-expert tiles for calibrated prefill over a published immutable bank.

use super::block::BlockPlan;
use super::ops::CALIBRATED_MMA_MIN_ROWS;
use super::routing::{ITEM_PAIRS, Routing};

pub(super) fn split(plan: &BlockPlan) -> (u32, u32) {
    let (mut mma, mut scalar) = (0, 0);
    for i in 0..plan.active() {
        if let Some((_, rows)) = plan.expert_pairs(i) {
            if rows >= CALIBRATED_MMA_MIN_ROWS {
                mma += rows.div_ceil(ITEM_PAIRS);
            } else {
                scalar += 1;
            }
        }
    }
    (mma, scalar)
}

/// Use one item per tile, exactly as in the ordinary description. MMA spans come first and each short expert
/// occupies one trailing item. The compact pair table, routing weights and per-row reduction order remain intact.
pub(super) fn write_tiles(routing: &Routing, mut put: impl FnMut(usize, u32)) -> Result<(), &'static str> {
    let layout = routing.layout();
    let capacity = (layout.pairs_offset() - layout.items_offset()) / 16;
    let mut index = 0usize;
    for mma in [true, false] {
        for i in 0..routing.active_experts() {
            let expert = routing.active_expert(i).ok_or("missing expert")?;
            let (first, rows) = routing.expert_pairs(i).ok_or("missing pair span")?;
            if expert >= 256 || rows == 0 || first.checked_add(rows).is_none_or(|end| end > routing.pair_count()) {
                return Err("invalid resident pair span");
            }
            if (rows >= CALIBRATED_MMA_MIN_ROWS) != mma {
                continue;
            }
            for tile in 0..rows.div_ceil(ITEM_PAIRS) {
                if index >= capacity {
                    return Err("too many resident expert tiles");
                }
                let start = layout.items_offset() / 4 + index * 4;
                for (offset, value) in [expert, first, rows, tile].into_iter().enumerate() {
                    put(start + offset, value);
                }
                index += 1;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../../tests/unit/flash/moe/bank.rs"]
mod tests;
