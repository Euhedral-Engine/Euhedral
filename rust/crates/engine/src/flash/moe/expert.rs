//! The expert stage of one expert of a block: the expert's kernels, once the expert is held, and the closing of its
//! lease behind a marker of the lane that read it.
//!
//! The `index`-th expert stage runs the `index`-th expert of the block's plan, behind the fetch stage of the same
//! index. It writes the lease's device address into the slot of the block's description, queues the copy of the slot and
//! the two expert kernels after the copy that fills the expert's slot in the cache, and fences the lease behind its own
//! marker, so the cache does not refill the slot before the kernels have read it. A stage past the block's experts, or
//! of a stopped quantum, completes without work and gives back a lease it was handed.
//!
//! A lease is dropped only once nothing queued reads its slot: after the fence, or, when the stage failed after it may
//! have queued part of its work, at the quantum's retirement ([`Stage::retired`]), by which the device has stopped.
//! The quantum's abandonment ([`Stage::abandoned`]) comes before that and drops only a lease no queued work reads: one
//! that was never run, or whose submission asked to retry.

use std::sync::Arc;

use euhedral_graph::{Stage, StageCx, StageError, Submitted, Timeline};
use euhedral_inference_cuda::DevicePtr;

use super::block::BlockPlan;
use super::host::{ExpertInput, MoeHost, MoeWork};
use super::layer::MoeLayer;
use super::source::HeldExpert;
use crate::stages::fatal;

/// Runs `submit` over the expert `lease` of slot `index` and settles the lease by how it ended: fenced behind the
/// marker of the submission and dropped when it ended with one; kept in its slot when `submit` asked for a retry
/// (nothing was queued, and the same stage runs again); kept apart, to be dropped at retirement, when it failed.
pub(super) fn settle(
    plan: &BlockPlan,
    index: u32,
    lease: Box<dyn HeldExpert>,
    submit: impl FnOnce(&dyn HeldExpert) -> Result<Submitted, StageError>,
) -> Result<Submitted, StageError> {
    let mut unsettled = Unsettled {
        plan,
        index,
        lease: Some(lease),
    };
    let outcome = match unsettled.lease.as_deref() {
        Some(lease) => submit(lease),
        None => return Err(fatal("the expert's lease was lost before its submission")),
    };
    let Some(mut lease) = unsettled.lease.take() else {
        return Err(fatal("the expert's lease was lost during its submission"));
    };
    match outcome {
        Ok(submitted) => {
            if let Some(marker) = submitted.marker {
                lease.fence_after(marker);
            }
            Ok(submitted)
        }
        Err(StageError::Retry) => {
            plan.hold(index, lease);
            Err(StageError::Retry)
        }
        Err(error) => {
            plan.hold_queued(index, lease);
            Err(error)
        }
    }
}

/// A lease whose submission is running: when the submission unwinds, the lease goes to the leases queued work may read,
/// as for a failed submission, instead of being dropped unfenced.
struct Unsettled<'a> {
    plan: &'a BlockPlan,
    index: u32,
    lease: Option<Box<dyn HeldExpert>>,
}

impl Drop for Unsettled<'_> {
    fn drop(&mut self) {
        if let Some(lease) = self.lease.take() {
            self.plan.hold_queued(self.index, lease);
        }
    }
}

/// The expert stage of the `index`-th expert of a layer's block.
#[derive(Debug)]
pub struct MoeExpert {
    layer: Arc<MoeLayer>,
    index: u32,
    input: ExpertInput,
}

impl MoeExpert {
    pub fn new(layer: Arc<MoeLayer>, index: u32) -> Self {
        Self {
            layer,
            index,
            input: ExpertInput::Gather,
        }
    }

    pub(in crate::flash) fn indexed(layer: Arc<MoeLayer>, index: u32) -> Self {
        Self {
            layer,
            index,
            input: ExpertInput::Indexed,
        }
    }
}

impl<Q: MoeHost> Stage<Q> for MoeExpert {
    fn run(&self, quantum: &Q, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        let plan = quantum.block_plan()?;
        if plan.grouped(self.index) {
            return Ok(Submitted::done());
        }
        let Some((first_item, item_count)) = plan.items(self.index).filter(|_| !quantum.stopped()) else {
            drop(plan.take(self.index));
            return Ok(Submitted::done());
        };
        let lease = plan.take(self.index).ok_or_else(|| {
            fatal(format!(
                "layer {}: expert slot {} is named by the block but not held",
                self.layer.index(),
                self.index
            ))
        })?;
        quantum.check_staging(self.layer.shape().layout())?;
        settle(plan, self.index, lease, |lease| {
            let work = if self.layer.shape().has_calibrated_experts() {
                let (first_pair, rows) = plan
                    .expert_pairs(self.index)
                    .ok_or_else(|| fatal(format!("the plan has no pair span for expert slot {}", self.index)))?;
                // SAFETY: the lease owns this device slot until the submission is fenced or retired.
                let record = unsafe { DevicePtr::from_raw(lease.device_address()) };
                MoeWork::Calibrated {
                    input: self.input,
                    record,
                    first_pair,
                    rows,
                    pairs: plan.pairs(),
                }
            } else {
                for (word, value) in self
                    .layer
                    .shape()
                    .layout()
                    .slot_words(self.index, lease.device_address())
                {
                    quantum.put_word(word, value);
                }
                MoeWork::Expert {
                    index: self.index,
                    first_item,
                    item_count,
                    pairs: plan.pairs(),
                }
            };
            quantum.queue(cx, &self.layer, &lease.ready().into_iter().collect::<Vec<_>>(), work)
        })
    }

    fn abandoned(&self, quantum: &Q, home: Option<&(dyn Timeline + 'static)>) {
        // The home lane retires behind work that failed after it was queued on another lane, so that the device has
        // stopped reading the leases kept for retirement.
        if let Some(home) = home {
            quantum.await_unmarked(home);
        }
        if let Ok(plan) = quantum.block_plan() {
            plan.release_idle(self.index);
        }
    }

    fn retired(&self, quantum: &Q, _committed: bool) {
        if let Ok(plan) = quantum.block_plan() {
            plan.release_queued(self.index);
        }
    }
}

#[cfg(test)]
mod tests;
