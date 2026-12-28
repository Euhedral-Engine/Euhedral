//! A host-only gather admitted at the ordinary quantum boundary.
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU8, Ordering},
};

use euhedral_graph::Gate;
use euhedral_inference_cuda::PooledPinned;
use euhedral_inference_model::error::PlanError;
use euhedral_inference_model::residency::{
    accounting::{MemoryAccount, PlanReservation},
    consumers::Consumer,
    flash::FlashPlan,
};
use euhedral_inference_runtime::Handoff;
use euhedral_io::IoMemory;
use euhedral_memory::Claim;

use super::{GatherEnd, PARTS, PleGatherStage, PleIdsStage, PleRows, direct, fatal, part_range};
use crate::generation::CancelHandle;

const COMPLETE: u8 = 1;
const SUBSCRIBED: u8 = 2;

#[derive(Debug)]
pub(super) struct PartGate {
    result: OnceLock<Result<(), String>>,
    waiter: Handoff<GatherEnd>,
    claimed: AtomicBool,
    edges: AtomicU8,
}

impl PartGate {
    pub(super) fn new() -> Self {
        Self {
            result: OnceLock::new(),
            waiter: Handoff::empty(),
            claimed: AtomicBool::new(false),
            edges: AtomicU8::new(0),
        }
    }

    pub(super) fn outcome(&self) -> Option<&Result<(), String>> {
        self.result.get()
    }

    pub(super) fn subscribe(&self, end: GatherEnd) -> Result<(), &'static str> {
        if self.claimed.swap(true, Ordering::AcqRel) {
            return Err("prepared part already subscribed");
        }
        self.waiter.send(end);
        if self.edges.fetch_or(SUBSCRIBED, Ordering::AcqRel) & COMPLETE != 0 {
            self.deliver();
        }
        Ok(())
    }

    pub(super) fn settle(&self, result: Result<(), String>) {
        if self.result.set(result).is_ok() && self.edges.fetch_or(COMPLETE, Ordering::AcqRel) & SUBSCRIBED != 0 {
            self.deliver();
        }
    }

    fn deliver(&self) {
        // The second edge acquires the first edge's publication.
        if let (Some(end), Some(result)) = (self.waiter.take(), self.result.get()) {
            end(result.clone().map_err(fatal));
        }
    }
}

#[derive(Debug)]
pub(in crate::flash) struct Allowance {
    _claim: Claim,
    live: AtomicBool,
    quarantined: AtomicBool,
}

impl Allowance {
    /// Optional host workspace must never change the ordinary device or prefill admission.
    pub(in crate::flash) fn admit_optional(
        account: &MemoryAccount,
        plan: &FlashPlan,
        route_device: u64,
        ordinary_host: u64,
        headroom: Option<(usize, usize)>,
    ) -> Result<(PlanReservation, Option<Arc<Self>>), PlanError> {
        Self::admit_optional_using(account, plan, route_device, ordinary_host, headroom, Self::claim)
    }

    fn admit_optional_using(
        account: &MemoryAccount,
        plan: &FlashPlan,
        route_device: u64,
        ordinary_host: u64,
        headroom: Option<(usize, usize)>,
        claim: impl FnOnce(&mut PlanReservation, usize) -> Option<Arc<Self>>,
    ) -> Result<(PlanReservation, Option<Arc<Self>>), PlanError> {
        if let Some((pinned, host)) = headroom
            && let Some((reservation, allowance)) =
                Self::admit_with_plan(account, plan, route_device, ordinary_host, pinned, host, claim)
        {
            return Ok((reservation, Some(allowance)));
        }
        account
            .admit_flash_with(plan, route_device, ordinary_host)
            .map(|reservation| (reservation, None))
    }

    /// Adds the allowance to the startup plan before taking a lease from the shared HostWeights consumer.
    fn admit_with_plan(
        account: &MemoryAccount,
        plan: &FlashPlan,
        route_device: u64,
        route_host: u64,
        pinned_headroom: usize,
        host_headroom: usize,
        claim: impl FnOnce(&mut PlanReservation, usize) -> Option<Arc<Self>>,
    ) -> Option<(PlanReservation, Arc<Self>)> {
        let (pinned, total) = extra_host_charge()?;
        if pinned_headroom < pinned || host_headroom < total {
            return None;
        }
        let mut reservation = account
            .admit_flash_with(plan, route_device, route_host.checked_add(total as u64)?)
            .ok()?;
        let allowance = claim(&mut reservation, pinned_headroom)?;
        Some((reservation, allowance))
    }

    /// The supplied pinned headroom is the startup planner's remaining pinned budget.
    fn claim(reservation: &mut PlanReservation, pinned_headroom: usize) -> Option<Arc<Self>> {
        let (pinned, total) = extra_host_charge()?;
        if pinned_headroom < pinned {
            return None;
        }
        let claim = reservation.claim(Consumer::HostWeights, total as u64).ok()?;
        Some(Arc::new(Self {
            _claim: claim,
            live: AtomicBool::new(false),
            quarantined: AtomicBool::new(false),
        }))
    }

    pub(in crate::flash) fn quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Acquire)
    }

    /// The host has shut down. A still-charged extra seat or a quarantined transport cannot be freed.
    pub(in crate::flash) fn released_after_shutdown(&self) -> bool {
        !self.live.load(Ordering::Acquire) && !self.quarantined()
    }

    fn take(self: &Arc<Self>) -> Option<Arc<Seat>> {
        if self.quarantined() {
            return None;
        }
        self.live
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .ok()?;
        let seat = Arc::new(Seat {
            allowance: Arc::clone(self),
            extra: AtomicBool::new(true),
        });
        (!self.quarantined()).then_some(seat)
    }
}

#[derive(Debug)]
pub(super) struct Seat {
    allowance: Arc<Allowance>,
    extra: AtomicBool,
}

impl Seat {
    /// After accepted admission the ordinary reservation covers these same loans.
    fn release_extra(&self) {
        if self.extra.swap(false, Ordering::AcqRel) {
            self.allowance.live.store(false, Ordering::Release);
        }
    }

    pub(super) fn quarantine(&self) {
        self.allowance.quarantined.store(true, Ordering::Release);
    }
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.release_extra();
    }
}

/// Only the host stages needed for hashing and filing PLE records can outlive publication.
pub(in crate::flash) struct Source {
    ids: Arc<PleIdsStage>,
    gathers: [Arc<PleGatherStage>; PARTS],
}

impl Source {
    pub(in crate::flash) fn new(ids: &Arc<PleIdsStage>, gathers: &[Arc<PleGatherStage>]) -> Option<Self> {
        let gathers: &[Arc<PleGatherStage>; PARTS] = gathers.try_into().ok()?;
        if gathers
            .iter()
            .enumerate()
            .any(|(part, gather)| gather.part != part || !gather.supports_prepared())
        {
            return None;
        }
        Some(Self {
            ids: Arc::clone(ids),
            gathers: gathers.clone(),
        })
    }

    pub(in crate::flash) fn prepare(
        &self,
        allowance: &Arc<Allowance>,
        context: [i32; 2],
        epoch: Arc<()>,
        start: u32,
        tokens: &[u32],
        request: &CancelHandle,
        cancel: CancelHandle,
        publication: Arc<super::publication::Publication>,
    ) -> Option<PreparedOffer> {
        PreparedOffer::after_publication(
            allowance,
            context,
            epoch,
            start,
            tokens,
            request,
            cancel,
            &self.ids,
            &self.gathers,
            publication,
        )
    }
}

#[derive(Debug)]
pub(in crate::flash) struct PreparedOffer {
    epoch: Arc<()>,
    start: u32,
    tokens: Box<[u32]>,
    cancel: CancelHandle,
    committed: bool,
    admitted: bool,
    rows: Arc<PleRows>,
}

impl PreparedOffer {
    /// A refusal before submission permits ordinary gather. Once submitted, the result owns its completion.
    fn after_publication(
        allowance: &Arc<Allowance>,
        context: [i32; 2],
        epoch: Arc<()>,
        start: u32,
        tokens: &[u32],
        request_cancel: &CancelHandle,
        cancel: CancelHandle,
        ids: &PleIdsStage,
        gathers: &[Arc<PleGatherStage>],
        publication: Arc<super::publication::Publication>,
    ) -> Option<Self> {
        if request_cancel.is_cancelled() || cancel.is_cancelled() || !supports_rows(tokens.len()) {
            return None;
        }
        let mut rows = PleRows::new(context.into());
        rows.prepared = Some(Box::new(std::array::from_fn(|_| Arc::new(PartGate::new()))));
        let seat = allowance.take()?;
        rows.prepared_seat = Some(Arc::clone(&seat));
        rows.publication.set(publication).ok()?;
        ids.hash(&rows, tokens, tokens.len()).ok()?;
        let count = rows.ids()?.len();
        if !direct::fits(tokens.len(), count) {
            return None;
        }
        let loans: Vec<_> = gathers
            .iter()
            .map(|gather| {
                gather
                    .pool
                    .acquire(part_range(count, gather.part).len() * direct::WIDTH)
                    .map(|loan| Loan {
                        pinned: loan,
                        seat: Arc::clone(&seat),
                        _files: Arc::clone(&gather.table),
                    })
            })
            .collect::<Result<_, _>>()
            .ok()?;
        let rows = Arc::new(rows);
        let read_cancel = direct::ReadCancel::prepared(request_cancel.clone(), cancel.clone());
        for (ordinal, (gather, loan)) in gathers.iter().zip(loans).enumerate() {
            let part = gather.part;
            let gate = Arc::clone(&rows.prepared.as_ref()?[part]);
            let end: GatherEnd = Box::new(move |result| {
                gate.settle(result.map_err(|error| format!("{error:?}")));
            });
            if let Err(error) = gather.start_split_with_loan(Arc::clone(&rows), end, read_cancel.clone(), loan) {
                if ordinal == 0 {
                    return None;
                }
                if let Some(gates) = rows.prepared.as_ref() {
                    gates[part].settle(Err(format!("{error:?}")));
                }
                cancel.cancel();
            }
        }
        Some(Self {
            epoch,
            start,
            tokens: tokens.into(),
            cancel,
            committed: false,
            admitted: false,
            rows,
        })
    }

    /// The sequence owner marks this only after successful graph retirement and state commit.
    pub(in crate::flash) fn predecessor_committed(&mut self) {
        self.committed = true;
    }

    /// Called only after the ordinary owner has accepted predecessor retirement and committed context.
    pub(in crate::flash) fn admit(
        &mut self,
        epoch: &Arc<()>,
        committed_start: u32,
        context: &[i32],
        tokens: &[u32],
    ) -> Result<Arc<PleRows>, &'static str> {
        if self.admitted {
            return Err("prepared gather already admitted");
        }
        let rows = &self.rows;
        if !self.committed
            || self.cancel.is_cancelled()
            || !Arc::ptr_eq(epoch, &self.epoch)
            || committed_start != self.start
            || rows.context.as_ref() != context
            || self.tokens.as_ref() != tokens
        {
            return Err("prepared gather does not match the committed successor");
        }
        self.admitted = true;
        Ok(Arc::clone(rows))
    }

    /// The previous ordinary graph retired, and launch installed these same rows as its successor.
    pub(in crate::flash) fn accepted_as_current(&self, _accepted: &crate::flash::release_handoff::AcceptedStart) {
        assert!(self.admitted, "only admitted rows can become the current gather");
        if let Some(seat) = &self.rows.prepared_seat {
            seat.release_extra();
        }
    }

    pub(in crate::flash) fn publication(&self) -> Option<Arc<super::publication::Publication>> {
        self.rows.publication.get().cloned()
    }

    pub(in crate::flash) fn cancel(&self) {
        self.cancel.cancel();
    }

    #[cfg(test)]
    pub(in crate::flash) fn drained(&self) -> bool {
        Arc::strong_count(&self.rows) == 1
            && self
                .rows
                .prepared
                .as_ref()
                .is_some_and(|parts| parts.iter().all(|part| part.result.get().is_some()))
    }
}

/// A speculative part keeps its charge and file handles even if the transport loses its slot.
#[derive(Debug)]
pub(super) struct Loan {
    pinned: PooledPinned,
    seat: Arc<Seat>,
    _files: Arc<super::NgramRows>,
}

impl Loan {
    pub(super) fn pinned(&self) -> &PooledPinned {
        &self.pinned
    }
}

// SAFETY: only the pinned allocation is exposed and it remains stationary while owned by this loan.
unsafe impl IoMemory for Loan {
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.pinned.as_mut_ptr()
    }

    fn len(&self) -> usize {
        self.pinned.len()
    }
}

impl direct::GatherLoan for Loan {
    fn quarantine(&self) {
        self.seat.quarantine();
    }
}

pub(in crate::flash) fn supports_rows(rows: usize) -> bool {
    // The next part uses the same pinned size class as the qualified full-width part.
    (4097..=7936).contains(&rows)
}

/// The enclosing owner must claim this allowance before creating a speculative gather.
pub(in crate::flash) fn extra_host_charge() -> Option<(usize, usize)> {
    const ROWS: usize = 7936;
    let (pinned, arrays_and_reads) = super::NgramRows::fp8_gather_bytes(ROWS * 16, direct::WIDTH)?;
    let part_metadata = size_of::<Loan>()
        + size_of::<super::GatheredPart>()
        + size_of::<(Arc<PleRows>, usize)>()
        + size_of::<GatherEnd>()
        + size_of::<Arc<Handoff<Gate>>>()
        + size_of::<Handoff<Gate>>()
        + 2 * size_of::<usize>()
        + size_of::<Gate>();
    let metadata = size_of::<Allowance>() + size_of::<Seat>() + 2 * size_of::<usize>()
        + 2 * size_of::<usize>()
        + size_of::<PleRows>()
        + PARTS * (size_of::<PartGate>() + 3 * size_of::<usize>())
        + size_of::<PreparedOffer>()
        + size_of::<Vec<Loan>>()
        + size_of::<Source>() + 2 * size_of::<usize>()
        + 2 * size_of::<usize>()
        + 4 * size_of::<i32>()
        // One copy in the armed successor and one in the offer while publication runs.
        + 2 * ROWS * size_of::<u32>()
        // Controller, two publication gates, request identity and the two notification captures.
        + 2048
        + PARTS * part_metadata;
    Some((pinned, pinned + arrays_and_reads + metadata))
}

#[cfg(test)]
#[path = "../../../tests/unit/flash/ple/prepared_gate.rs"]
pub(in crate::flash) mod tests;
