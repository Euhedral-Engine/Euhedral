//! The one-row MoE fast path. One owner turn snapshots the available leases. The device stage submits contiguous
//! ready runs without waiting for misses, and the ordinary per-slot stages handle everything else.

use std::array;
use std::iter;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use euhedral_graph::{Gate, GateRef, Marker, Stage, StageCx, StageError, Submitted, Timeline};
use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_runtime::Handoff;

use super::block::BlockPlan;
use super::host::{MoeHost, MoeWork};
use super::layer::MoeLayer;
use super::source::{Arrived, HeldExpert, ReadyArrival};
use crate::residency::experts::ExpertId;
use crate::stages::fatal;

#[derive(Debug)]
pub struct MoeFetchAll(pub Arc<MoeLayer>);

struct ReadyBatch {
    remaining: AtomicUsize,
    gate: Handoff<Gate>,
    arrivals: [Handoff<Arrived>; 8],
    plan: Arc<BlockPlan>,
}

impl ReadyBatch {
    fn arrived(&self, index: usize, arrival: Option<Arrived>) {
        if let Some(arrival) = arrival {
            self.arrivals[index].send(arrival);
        }
        if self.remaining.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        let Some(gate) = self.gate.take() else { return };
        let mut failure = None;
        for (index, arrival) in self.arrivals.iter().enumerate() {
            match arrival.take() {
                Some(Arrived::Held(lease)) => self.plan.hold(index as u32, lease),
                Some(Arrived::Failed(why)) => {
                    failure.get_or_insert(why);
                }
                Some(Arrived::Cancelled) | None => {}
            }
        }
        if let Some(why) = failure {
            gate.fail(fatal(format!("claiming ready experts: {why}")));
        } else {
            gate.release();
        }
    }
}

impl<Q: MoeHost> Stage<Q> for MoeFetchAll {
    fn pass_gate(&self, quantum: &Q, gate: GateRef<'_>) -> bool {
        let plan = match quantum.block_plan() {
            Ok(plan) => plan,
            Err(error) => {
                gate.hold().fail(error);
                return false;
            }
        };
        let count = plan.active() as usize;
        if plan.rows() != 1 || count == 0 || quantum.stopped() {
            return true;
        }
        if count > 8 {
            gate.hold()
                .fail(fatal(format!("{count} active experts exceed the ready packet")));
            return false;
        }
        let batch = Arc::new(ReadyBatch {
            remaining: AtomicUsize::new(count),
            gate: Handoff::empty(),
            arrivals: array::from_fn(|_| Handoff::empty()),
            plan: Arc::clone(plan),
        });
        batch.gate.send(gate.hold());
        let experts = array::from_fn(|index| {
            let expert = plan.expert(index as u32)?;
            let batch = Arc::clone(&batch);
            let arrival: ReadyArrival = Box::new(move |result| batch.arrived(index, result));
            Some((
                ExpertId {
                    bank: self.0.bank(),
                    expert,
                },
                arrival,
            ))
        });
        self.0.source().claim_ready(experts, quantum.cancel_flag());
        false
    }

    fn run(&self, _quantum: &Q, _cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        Ok(Submitted::done())
    }
}

/// The contiguous runs in a mask, with each start and length in ascending ordinal order.
pub(super) fn runs(mut mask: u8) -> impl Iterator<Item = (usize, usize)> {
    iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let start = mask.trailing_zeros();
        let width = (mask >> start).trailing_ones();
        mask &= !((((1u16 << width) - 1) << start) as u8);
        Some((start as usize, width as usize))
    })
}

#[derive(Debug)]
pub struct MoeGroup(pub Arc<MoeLayer>);

struct GroupLeases<'a> {
    plan: &'a BlockPlan,
    leases: [Option<Box<dyn HeldExpert>>; 8],
}

impl Drop for GroupLeases<'_> {
    fn drop(&mut self) {
        for (index, lease) in self.leases.iter_mut().enumerate() {
            if let Some(lease) = lease.take() {
                self.plan.hold_queued(index as u32, lease);
            }
        }
    }
}

impl<Q: MoeHost> Stage<Q> for MoeGroup {
    fn run(&self, quantum: &Q, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        let plan = quantum.block_plan()?;
        let active = plan.active();
        if quantum.stopped() || plan.rows() != 1 || active > 8 {
            return Ok(Submitted::done());
        }
        let ready = (0..active).fold(0u8, |mask, index| mask | (u8::from(plan.ready(index)) << index));
        let mask = runs(ready)
            .filter(|&(_, width)| width > 1)
            .fold(0u8, |mask, (start, width)| {
                mask | ((((1u16 << width) - 1) << start) as u8)
            });
        if mask == 0 {
            return Ok(Submitted::done());
        }
        if (0..active).any(|index| plan.expert_pairs(index) != Some((index, 1))) {
            return Ok(Submitted::done());
        }
        quantum.check_staging(self.0.shape().layout())?;
        let mut batch = GroupLeases {
            plan,
            leases: array::from_fn(|i| {
                if mask & (1 << i) != 0 {
                    plan.take(i as u32)
                } else {
                    None
                }
            }),
        };
        let mut waits = smallvec::SmallVec::<[Marker; 8]>::new();
        let mut records = [DevicePtr::NULL; 8];
        for (index, lease) in batch.leases.iter().enumerate() {
            if mask & (1 << index) == 0 {
                continue;
            }
            let lease = lease
                .as_ref()
                .ok_or_else(|| fatal(format!("group lost lease for slot {index}")))?;
            // SAFETY: batch retains this lease across submission and fences or retires it on every exit.
            records[index] = unsafe { DevicePtr::from_raw(lease.device_address()) };
            if let Some(marker) = lease.ready() {
                waits.push(marker);
            }
        }
        let result = quantum.queue(cx, &self.0, &waits, MoeWork::CalibratedGroups { records, mask });
        match result {
            Ok(submitted) => {
                let marker = submitted
                    .marker
                    .ok_or_else(|| fatal("the grouped expert submission had no marker"))?;
                for lease in &mut batch.leases {
                    if let Some(lease) = lease.as_mut() {
                        lease.fence_after(marker);
                    }
                    drop(lease.take());
                }
                plan.mark_grouped(mask);
                Ok(submitted)
            }
            Err(StageError::Retry) => {
                for (index, lease) in batch.leases.iter_mut().enumerate() {
                    if let Some(lease) = lease.take() {
                        plan.hold(index as u32, lease);
                    }
                }
                Err(StageError::Retry)
            }
            Err(error) => Err(error),
        }
    }

    fn abandoned(&self, quantum: &Q, home: Option<&(dyn Timeline + 'static)>) {
        if let Some(home) = home {
            quantum.await_unmarked(home);
        }
        if let Ok(plan) = quantum.block_plan() {
            for index in 0..plan.width() {
                plan.release_idle(index);
            }
        }
    }

    fn retired(&self, quantum: &Q, _committed: bool) {
        if let Ok(plan) = quantum.block_plan() {
            for index in 0..plan.width() {
                plan.release_queued(index);
            }
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/flash/moe/group.rs"]
mod tests;
