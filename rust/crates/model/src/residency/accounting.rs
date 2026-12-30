//! The account of the engine's memory: one admitted reservation of the process's memory planner, from which every
//! allocation of the startup takes a claim and holds it for as long as it lives.
//!
//! The plan names its consumers ([`ResidencyPlan::consumers`]):
//! the same list is what the memory planner admits, so the reservation and the plan cannot differ. An allocation
//! takes its claim from [`PlanReservation::claim`] before it allocates, so that one larger than the plan fails the
//! startup and names its consumer. At shutdown [`MemoryAccount::close`] ends the owner of the claims: whatever one
//! still holds is a leak, and is reported.
//!
//! What the reservation holds beyond the claims (the part of the runtime reserve nothing allocates: the kernel
//! modules and RustEE's own allocations) belongs to the account's own owner, not to the holders, so it is no leak.

use std::fmt;
use std::sync::Arc;

use euhedral_memory::{
    Claim, LeakReport, LocationId, LocationKind, LocationSpec, OwnerId, OwnerSpec, Placed, PlanRequest, Planner,
    Priority, Reservation, Scope, TierPool,
};
use thiserror::Error;

use super::consumers::{Consumer, ConsumerBytes, plan_items};
use super::flash::FlashPlan;
use super::planner::{CAPACITY_CAP, LocationBytes, ResidencyPlan};
use crate::error::PlanError;

/// The most slots one expert pool numbers: the capacity of the index of its free slots.
pub const MAX_EXPERT_SLOTS: u32 = u32::MAX - 1;

/// An allocation the account refused.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AccountError {
    /// An allocation of `consumer` larger than what the plan admitted for it.
    #[error(
        "the {consumer} needs {bytes} bytes and the plan admitted {left} bytes more for it{}",
        setting_to_raise(*consumer)
    )]
    Exceeds { consumer: Consumer, bytes: u64, left: u64 },
    /// The bytes of the expert slots asked for do not fit 64 bits.
    #[error("{count} expert slots of {slot_bytes} bytes overflow 64 bits")]
    ExpertSlotsOverflow { count: u32, slot_bytes: u64 },
    /// An expert pool of no slots, or of slots of no bytes.
    #[error("an expert pool needs at least one slot of at least one byte, not {count} slots of {slot_bytes} bytes")]
    EmptyExpertPool { count: u32, slot_bytes: u64 },
    /// More expert slots than a pool numbers.
    #[error("{count} expert slots are more than a pool holds ({MAX_EXPERT_SLOTS})")]
    TooManyExpertSlots { count: u32 },
    /// The memory planner has no device budget for the expert pool, whatever the plan admitted.
    #[error("the planner has no budget for {count} expert slots of {slot_bytes} bytes on the device")]
    NoExpertBudget { count: u32, slot_bytes: u64 },
}

/// The setting that raises what `consumer` is admitted, as the refusal's advice.
fn setting_to_raise(consumer: Consumer) -> &'static str {
    match consumer {
        Consumer::RuntimeReserve => " (raise memory.runtime-reserve)",
        _ => "",
    }
}

/// The process's memory planner and the owners the engine's allocations are accounted to.
pub struct MemoryAccount {
    planner: Arc<Planner>,
    /// The owner the plan's reservation is accounted to.
    owner: OwnerId,
    /// A child of `owner`: the claims of the allocations. What it holds when it ends is a leak.
    holders: OwnerId,
    host: LocationId,
    pageable: LocationId,
    device: LocationId,
}

impl fmt::Debug for MemoryAccount {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("MemoryAccount").finish_non_exhaustive()
    }
}

impl MemoryAccount {
    /// An account of a device with `device_capacity` bytes. The capacities a plan is admitted against are the ones it
    /// was made against: [`MemoryAccount::admit`] sets them, the host's from the plan's own host budget.
    pub fn open(device_capacity: u64) -> MemoryAccount {
        let planner = Planner::with_owners(
            [
                LocationSpec {
                    kind: LocationKind::HostPinned,
                    capacity: 0,
                    reserve: 0,
                },
                LocationSpec {
                    kind: LocationKind::Device { ordinal: 0 },
                    capacity: device_capacity,
                    reserve: 0,
                },
                LocationSpec {
                    kind: LocationKind::HostPageable,
                    capacity: 0,
                    reserve: 0,
                },
            ],
            2,
        );
        let (host, device) = (LocationId(0), LocationId(1));
        let owner = planner.open_owner(OwnerSpec::new("engine memory", Priority(0), Scope::Plan(0)));
        let holders =
            planner.open_owner(OwnerSpec::new("engine allocations", Priority(0), Scope::Plan(0)).child_of(owner));
        MemoryAccount {
            planner,
            owner,
            holders,
            host,
            pageable: LocationId(2),
            device,
        }
    }

    /// Admits `plan`: reserves its consumers at the capacities it was made against (the device bytes it was made
    /// against, and the host account's). The decision was made when the plan was; this reserves it, and refuses when
    /// the two disagree.
    pub fn admit(&self, plan: &ResidencyPlan) -> Result<PlanReservation, PlanError> {
        self.admit_consumers(plan.consumers(), plan.host_budget_bytes, plan.budget_bytes)
    }

    /// Admits a Flash-Next `plan`: the consumers it lists, against the device bytes it was made against. It was made
    /// within the host budget, which the account holds the host to as it does a dense plan of an unknown one: the
    /// bytes it asks for.
    pub fn admit_flash(&self, plan: &FlashPlan) -> Result<PlanReservation, PlanError> {
        self.admit_consumers(plan.consumers(), None, plan.device.free)
    }

    /// Admits a Flash plan and additional startup-owned resources in the same reservation.
    /// The caller checks these charges against the plan's available host and device capacity.
    pub fn admit_flash_with(&self, plan: &FlashPlan, device: u64, host: u64) -> Result<PlanReservation, PlanError> {
        let mut consumers = plan.consumers();
        for consumer in &mut consumers {
            let extra = match (consumer.consumer, consumer.host) {
                (Consumer::Scratch, false) => device,
                (Consumer::HostWeights, true) => host,
                _ => 0,
            };
            consumer.bytes = consumer
                .bytes
                .checked_add(extra)
                .ok_or_else(|| PlanError::Unsupported("Flash startup memory charge overflows".into()))?;
        }
        self.admit_consumers(consumers, None, plan.device.free)
    }

    fn admit_consumers(
        &self,
        consumers: Vec<ConsumerBytes>,
        host_budget_bytes: Option<u64>,
        budget_bytes: u64,
    ) -> Result<PlanReservation, PlanError> {
        let (mut host_bytes, mut device_bytes, mut pageable_bytes) = (0u64, 0u64, 0u64);
        for asked in &consumers {
            let total = if asked.pageable() {
                &mut pageable_bytes
            } else if asked.host {
                &mut host_bytes
            } else {
                &mut device_bytes
            };
            *total = total
                .checked_add(asked.bytes)
                .ok_or_else(|| PlanError::Unsupported("memory consumer sum overflows".into()))?;
        }
        // An unknown host budget allowed no spill: the host holds what the plan admits there (the prefix arena and
        // any host pages), no more.
        host_bytes
            .checked_add(pageable_bytes)
            .ok_or_else(|| PlanError::Unsupported("combined host charge overflows".into()))?;
        self.planner.set_capacity(self.pageable, pageable_bytes);
        let host_budget = host_budget_bytes.unwrap_or(host_bytes);
        self.planner
            .set_capacity(self.host, host_budget.min(CAPACITY_CAP.max(host_bytes)));
        self.planner
            .set_capacity(self.device, budget_bytes.min(CAPACITY_CAP.max(device_bytes)));
        let request = PlanRequest {
            owner: self.owner,
            items: plan_items(&consumers, self.host, self.device, self.pageable),
        };
        let admission = self
            .planner
            .admit(&request)
            .map_err(|shortfall| PlanError::NotAdmitted(shortfall.to_string()))?;
        if let Some(dropped) = admission.dropped().next() {
            return Err(PlanError::NotAdmitted(format!(
                "the {} was dropped",
                consumers[dropped].consumer
            )));
        }
        let placed = |location: LocationId| admission.bytes.get(usize::from(location.0)).copied().unwrap_or(0);
        let admitted = LocationBytes {
            host: placed(self.host) + placed(self.pageable),
            device: placed(self.device),
        };
        debug_assert!(admission.placed.iter().all(|placed| *placed == Placed::Preferred));
        let Some(reservation) = admission.reservation else {
            return Err(PlanError::NotAdmitted(
                "the memory planner ordered give-backs and made no reservation".to_string(),
            ));
        };
        Ok(PlanReservation {
            reservation,
            holders: self.holders,
            host: self.host,
            pageable: self.pageable,
            device: self.device,
            left: consumers,
            admitted,
        })
    }

    /// The pool of `count` slots of `slot_bytes` at the device address `base`, for the expert cache: the plan's
    /// expert-cache bytes are taken from `reservation` and given back at once, as the pool claims its slots itself
    /// (elastically, so the planner can order free ones back). Refuses a pool the plan admitted fewer bytes for, and
    /// one the planner has not the budget for.
    pub fn expert_pool(
        &self,
        reservation: &mut PlanReservation,
        base: u64,
        slot_bytes: u64,
        count: u32,
    ) -> Result<Arc<TierPool>, AccountError> {
        if count == 0 || slot_bytes == 0 {
            return Err(AccountError::EmptyExpertPool { count, slot_bytes });
        }
        if count > MAX_EXPERT_SLOTS {
            return Err(AccountError::TooManyExpertSlots { count });
        }
        let bytes = slot_bytes
            .checked_mul(u64::from(count))
            .ok_or(AccountError::ExpertSlotsOverflow { count, slot_bytes })?;
        drop(reservation.claim(Consumer::ExpertCache, bytes)?);
        TierPool::new(&self.planner, self.holders, self.device, base, slot_bytes, count)
            .ok_or(AccountError::NoExpertBudget { count, slot_bytes })
    }

    /// The owner of the claims the allocations hold: what the expert cache leases its slots for.
    pub fn holders(&self) -> OwnerId {
        self.holders
    }

    /// Ends the account: the claims still held by the allocations are leaks. Whatever the reservation still holds is
    /// given back and is none. Run it once the allocations are freed. Takes `&self` because the account is shared
    /// with the frames of the engine; a second call finds nothing to report.
    pub fn close(&self) -> LeakReport {
        let report = self.planner.end_owner(self.holders);
        // The reservation's own bytes, which no allocation took: not a leak.
        self.planner.end_owner(self.owner);
        report
    }

    /// The bytes the account's owners hold now, per location.
    pub fn held(&self) -> LocationBytes {
        let snapshot = self.planner.snapshot();
        LocationBytes {
            host: snapshot.used(self.host) + snapshot.used(self.pageable),
            device: snapshot.used(self.device),
        }
    }
}

/// The plan's admitted reservation: what each consumer may still take.
#[derive(Debug)]
pub struct PlanReservation {
    reservation: Reservation,
    holders: OwnerId,
    host: LocationId,
    pageable: LocationId,
    device: LocationId,
    left: Vec<ConsumerBytes>,
    admitted: LocationBytes,
}

impl PlanReservation {
    /// The bytes admitted, per location.
    pub fn admitted(&self) -> LocationBytes {
        self.admitted
    }

    /// The bytes `consumer` may still claim. For the expert cache, these are the device slots.
    pub fn left(&self, consumer: Consumer) -> u64 {
        self.left
            .iter()
            .filter(|asked| asked.consumer == consumer && !asked.pageable())
            .map(|asked| asked.bytes)
            .sum()
    }

    /// A claim of `bytes` of `consumer`'s share, to be held for as long as the allocation it accounts for. Refused,
    /// naming the consumer, when the plan has not that many bytes left for it: the allocation is larger than planned.
    pub fn claim(&mut self, consumer: Consumer, bytes: u64) -> Result<Claim, AccountError> {
        self.take(consumer, bytes, false)
    }

    /// Claims the ordinary expert tier, independently of the device slots claimed through `claim`.
    pub fn claim_expert_ram(&mut self, bytes: u64) -> Result<Claim, AccountError> {
        self.take(Consumer::ExpertCache, bytes, true)
    }

    fn take(&mut self, consumer: Consumer, bytes: u64, pageable: bool) -> Result<Claim, AccountError> {
        let refused = |left: u64| AccountError::Exceeds { consumer, bytes, left };
        let Some(asked) = self
            .left
            .iter_mut()
            .find(|asked| asked.consumer == consumer && asked.pageable() == pageable)
        else {
            return Err(refused(0));
        };
        if bytes > asked.bytes {
            return Err(refused(asked.bytes));
        }
        let location = asked.location(self.host, self.device, self.pageable);
        let Some(claim) = self.reservation.take(self.holders, location, bytes, consumer.name()) else {
            return Err(refused(asked.bytes));
        };
        asked.bytes -= bytes;
        Ok(claim)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/residency/accounting.rs"]
mod tests;
