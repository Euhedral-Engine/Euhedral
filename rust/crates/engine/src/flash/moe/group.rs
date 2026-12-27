//! The one-row and verification MoE ready groups. One owner turn snapshots the available leases. The device stage submits contiguous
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
    arrivals: [Handoff<Arrived>; 16],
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
        if !eligible(quantum, plan) || count == 0 || quantum.stopped() {
            return true;
        }
        if count > if plan.rows() == 1 { 8 } else { 16 } {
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
        for start in (0..count).step_by(8) {
            let experts = array::from_fn(|i| {
                let index = start + i;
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
        }
        false
    }

    fn run(&self, _quantum: &Q, _cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        Ok(Submitted::done())
    }
}

fn eligible(quantum: &impl MoeHost, plan: &BlockPlan) -> bool {
    plan.rows() == 1 || (plan.rows() == 2 && quantum.verifies())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PairRun {
    pub(super) first: u32,
    pub(super) rows: usize,
    slots: u16,
}

/// Largest contiguous ready runs of whole expert spans, within the CUDA packet width.
pub(super) fn pair_runs(plan: &BlockPlan, ready: u16) -> Option<smallvec::SmallVec<[PairRun; 8]>> {
    let mut result = smallvec::SmallVec::new();
    let mut pending = PairRun {
        first: 0,
        rows: 0,
        slots: 0,
    };
    let mut next = 0;
    for index in 0..plan.active() {
        let (first, rows) = plan.expert_pairs(index)?;
        if first != next || !(1..=2).contains(&rows) {
            return None;
        }
        next = first.checked_add(rows)?;
        let bit = 1 << index;
        let held = ready & bit != 0;
        if !held || pending.rows + rows as usize > 8 {
            if pending.slots.count_ones() >= 2 {
                result.push(pending);
            }
            pending = PairRun {
                first,
                rows: 0,
                slots: 0,
            };
        }
        if held {
            if pending.rows == 0 {
                pending.first = first;
            }
            pending.rows += rows as usize;
            pending.slots |= bit;
        }
    }
    if pending.slots.count_ones() >= 2 {
        result.push(pending);
    }
    (next == plan.pairs()).then_some(result)
}

pub(super) fn pair_records(
    plan: &BlockPlan,
    records: &[DevicePtr; 16],
    run: PairRun,
) -> Result<[DevicePtr; 8], StageError> {
    if !(2..=8).contains(&run.rows) {
        return Err(fatal("invalid grouped packet width"));
    }
    let mut packet = [DevicePtr::NULL; 8];
    let mut filled = 0;
    for (slot, &record) in records.iter().enumerate() {
        if run.slots & (1 << slot) == 0 {
            continue;
        }
        let (first, rows) = plan
            .expert_pairs(slot as u32)
            .ok_or_else(|| fatal("invalid expert span"))?;
        if first != run.first + filled as u32
            || !(1..=2).contains(&rows)
            || filled + rows as usize > run.rows
            || record.is_null()
        {
            return Err(fatal("invalid grouped pair packet"));
        }
        for entry in &mut packet[filled..filled + rows as usize] {
            *entry = record;
        }
        filled += rows as usize;
    }
    if filled != run.rows {
        return Err(fatal("incomplete grouped pair packet"));
    }
    Ok(packet)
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
    leases: [Option<Box<dyn HeldExpert>>; 16],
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
        if quantum.stopped() || !eligible(quantum, plan) || active > if plan.rows() == 1 { 8 } else { 16 } {
            return Ok(Submitted::done());
        }
        let ready = (0..active).fold(0u16, |mask, index| mask | (u16::from(plan.ready(index)) << index));
        let mask = if plan.rows() == 1 {
            if (0..active).any(|index| plan.expert_pairs(index) != Some((index, 1))) {
                return Ok(Submitted::done());
            }
            runs(ready as u8)
                .filter(|&(_, width)| width > 1)
                .fold(0u16, |mask, (start, width)| mask | (((1u16 << width) - 1) << start))
        } else {
            let Some(groups) = pair_runs(plan, ready) else {
                return Ok(Submitted::done());
            };
            groups.iter().fold(0, |bits, run| bits | run.slots)
        };
        if mask == 0 {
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
        let mut records = [DevicePtr::NULL; 16];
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
        let work = if plan.rows() == 1 {
            MoeWork::CalibratedGroups {
                records: array::from_fn(|slot| records[slot]),
                mask: mask as u8,
            }
        } else {
            MoeWork::CalibratedD2Groups { records, mask }
        };
        let result = quantum.queue(cx, &self.0, &waits, work);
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
