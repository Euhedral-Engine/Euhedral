//! The device work of one window: its inputs decoded, every depth's forward pass, the draft head's cross-entropy and,
//! when training, the backward passes. Planned on the host from the addresses of the lane's buffers; nothing here
//! touches a device.

use super::error::RunError;
use super::settings::{HEAD_ROWS, Window};
use crate::mtp::{
    Drafter, Window as Span, Work, plan_cross_entropy, plan_float_to_bf16, plan_head_gradient, plan_head_logits,
    plan_q3_embedding_rows,
};
use crate::training::{plan_bf16_to_float, plan_zero};

/// What a window does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Forward, losses and gradients.
    Train,
    /// Forward and the draft head's argmaxes.
    Evaluate,
}

/// The device addresses and sizes a window's work is planned over.
#[derive(Clone, Debug)]
pub struct Addresses {
    /// The width of the hidden state.
    pub hidden: u32,
    /// The draft head's rows.
    pub draft_rows: u32,
    /// The drafts unrolled.
    pub depths: u32,
    /// What the head's gradient is scaled by: one over the lineages of an update.
    pub scale: f32,
    /// The draft head, BF16 `[draft_rows, hidden]`.
    pub head: u64,
    /// The Q3 embedding table, and the bytes in which its scales start.
    pub table: u64,
    pub scale_offset: u64,
    /// The base model's hidden rows of the window, BF16 `[rows, hidden]`, and as FP32.
    pub hidden_bf16: u64,
    pub hidden_input: u64,
    /// The input token of each draft, `[depths, rows]`, and the draft-head row each draft is trained towards.
    pub ids: u64,
    pub labels: u64,
    /// What the head returns: each draft's argmax and label log-probability `[depths, rows]`, and the summed loss of
    /// each depth (a double).
    pub predicted: u64,
    pub label_log_probabilities: u64,
    pub loss: u64,
    /// The embedding of each depth's input tokens, FP32 `[rows, hidden]`.
    pub embedded: Vec<u64>,
    /// A depth's output as BF16, the head's logits as FP32 for a chunk of rows, and as BF16.
    pub head_input: u64,
    pub logits: u64,
    pub logits_bf16: u64,
}

/// Plans `window` in `mode`: an unlabelled window runs depth 1 only (it writes the sequence's keys and values), a
/// labelled one every depth and the head's losses, and a training one the backward passes and the head's gradient.
pub fn plan(drafter: &mut Drafter, at: &Addresses, window: &Window, mode: Mode) -> Result<Vec<Work>, RunError> {
    let (count, hidden) = (window.count, at.hidden);
    let span = Span {
        position: u64::from(window.a),
        first_key: u64::from(window.first_key),
        count,
    };
    let rows = u64::from(count);
    let mut work = vec![Work::Steps(plan_bf16_to_float(
        at.hidden_bf16,
        rows * u64::from(hidden),
        at.hidden_input,
    )?)];
    for (depth, embedded) in at.embedded.iter().enumerate() {
        let ids = at.ids + 4 * depth as u64 * rows;
        work.push(Work::Steps(plan_q3_embedding_rows(
            at.table,
            ids,
            count,
            hidden,
            at.scale_offset,
            *embedded,
        )?));
    }
    let depths = if window.labelled { at.depths } else { 1 };
    let mut outputs = Vec::new();
    let mut input = at.hidden_input;
    for depth in 1..=depths {
        let forward = drafter.forward(depth, &span, input, at.embedded[depth as usize - 1])?;
        work.extend(forward.work);
        outputs.push(forward.output);
        input = forward.output;
    }
    if !window.labelled {
        return Ok(work);
    }
    let (training, scale) = (mode == Mode::Train, if mode == Mode::Train { at.scale } else { 0.0 });
    work.push(Work::Steps(plan_zero(at.loss, u64::from(depths) * 2)?));
    if training {
        work.extend(drafter.start_backward(&span)?);
    }
    for depth in 1..=depths {
        head(drafter, at, &mut work, depth, outputs[depth as usize - 1], count, scale)?;
    }
    if training {
        for depth in (1..=depths).rev() {
            work.extend(drafter.backward(depth, &span)?);
        }
    }
    Ok(work)
}

/// Depth `depth`'s cross-entropy against the draft head: argmax and label log-probabilities, the loss and, when `scale`
/// is not 0, the gradient into the depth's output gradient.
fn head(
    drafter: &Drafter,
    at: &Addresses,
    work: &mut Vec<Work>,
    depth: u32,
    output: u64,
    count: u32,
    scale: f32,
) -> Result<(), RunError> {
    let (hidden, draft_rows) = (u64::from(at.hidden), at.draft_rows);
    let offset = 4 * u64::from(depth - 1) * u64::from(count);
    work.push(Work::Steps(plan_float_to_bf16(
        output,
        u64::from(count) * hidden,
        at.head_input,
    )?));
    let mut first = 0;
    while first < count {
        let rows = HEAD_ROWS.min(count - first);
        let label = offset + 4 * u64::from(first);
        work.push(Work::Head(plan_head_logits(
            at.head,
            at.head_input + 2 * u64::from(first) * hidden,
            at.logits,
            rows,
            at.hidden,
            draft_rows,
        )?));
        work.push(Work::Steps(plan_cross_entropy(
            at.logits,
            rows,
            draft_rows,
            at.labels + label,
            scale,
            at.loss + 8 * u64::from(depth - 1),
            at.predicted + label,
            at.label_log_probabilities + label,
        )?));
        if scale != 0.0 {
            work.push(Work::Steps(plan_float_to_bf16(
                at.logits,
                u64::from(rows) * u64::from(draft_rows),
                at.logits_bf16,
            )?));
            let gradient = drafter
                .output_gradient(depth)
                .ok_or_else(|| RunError::Broken(format!("depth {depth} has no output gradient")))?;
            work.push(Work::Head(plan_head_gradient(
                at.head,
                at.logits_bf16,
                gradient + 4 * u64::from(first) * hidden,
                rows,
                at.hidden,
                draft_rows,
            )?));
        }
        first += rows;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
#[path = "../../../tests/unit/mtp/train/window.rs"]
mod tests;
