//! What the stages of one layer's MoE block hand to one another within a quantum.
//!
//! [`BlockPlan`] is the part the host stages share: the plan stage publishes which experts the block names, the fetch
//! stages put the leases they were given into its slots, and the expert stages take them. Every field has one writer
//! at a time, ordered by the graph's edges (plan before fetch before expert), so they are atomics and hand-off cells
//! and nothing locks. [`MoeStaging`] is the pinned host memory the router's choice arrives in and the description
//! leaves from.
//!
//! The quantum carries one [`MoeBlock`] for all its layers: a layer's plan stage starts only after the previous layer's
//! finish stage has run, and the router that follows it waits for the device (a completion edge), so the previous block's
//! copies from and to the staging memory have retired.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use euhedral_graph::StageError;
use euhedral_inference_cuda::{CudaError, PinnedBuffer, PinnedPool, PooledPinned};

use super::routing::{DescriptorLayout, Routing};
use super::source::HeldExpert;
use crate::flash::FlashError;
use crate::stages::fatal;
use euhedral_inference_runtime::Handoff;

/// The experts of one planned block and the leases of those that arrived.
#[derive(Debug)]
pub struct BlockPlan {
    live_quantum: AtomicBool,
    rows: AtomicU32,
    pairs: AtomicU32,
    active: AtomicU32,
    grouped: AtomicU32,
    experts: Box<[AtomicU32]>,
    item_starts: Box<[AtomicU32]>,
    pair_starts: Box<[AtomicU32]>,
    held: Box<[Handoff<Box<dyn HeldExpert>>]>,
    /// Leases of submissions that may have queued work. Release requires the retirement of their readers, either
    /// before publishing the next layer or when the quantum retires.
    queued: Box<[Handoff<Box<dyn HeldExpert>>]>,
}

impl BlockPlan {
    /// A plan for blocks of at most `max_active` experts, with no expert named.
    pub fn new(max_active: u32) -> Self {
        let width = max_active as usize;
        Self {
            live_quantum: AtomicBool::new(false),
            rows: AtomicU32::new(0),
            pairs: AtomicU32::new(0),
            active: AtomicU32::new(0),
            grouped: AtomicU32::new(0),
            experts: (0..width).map(|_| AtomicU32::new(0)).collect(),
            item_starts: (0..=width).map(|_| AtomicU32::new(0)).collect(),
            pair_starts: (0..=width).map(|_| AtomicU32::new(0)).collect(),
            held: (0..width).map(|_| Handoff::empty()).collect(),
            queued: (0..width).map(|_| Handoff::empty()).collect(),
        }
    }

    pub(in crate::flash) fn claim_quantum(&self) -> bool {
        self.live_quantum
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    pub(in crate::flash) fn release_quantum(&self) {
        self.live_quantum.store(false, Ordering::Release);
    }

    /// The most experts the plan holds.
    pub fn width(&self) -> u32 {
        self.experts.len() as u32
    }

    /// Publishes the grouping of a block and returns the previous block's leases after its readers retire.
    /// [`BlockPlan::publish_none`] publishes a block of no rows. A routing that names more experts than this plan holds
    /// is refused and clears the plan.
    pub fn publish(&self, routing: &Routing) -> Result<(), FlashError> {
        self.release_all();
        self.grouped.store(0, Ordering::Relaxed);
        let active = routing.active_experts();
        if active > self.width() {
            self.publish_none();
            return Err(FlashError::refused(
                "moe block",
                format!(
                    "a block of {active} experts exceeds the {} its plan holds",
                    self.width()
                ),
            ));
        }
        for index in 0..active {
            let at = index as usize;
            self.experts[at].store(routing.active_expert(index).unwrap_or(0), Ordering::Relaxed);
            self.item_starts[at].store(routing.item_start(index).unwrap_or(0), Ordering::Relaxed);
            self.pair_starts[at].store(
                routing.expert_pairs(index).map_or(0, |(first, _)| first),
                Ordering::Relaxed,
            );
        }
        let last = active.saturating_sub(1);
        let items = routing.item_start(last).unwrap_or(0) + routing.item_count(last).unwrap_or(0);
        self.item_starts[active as usize].store(items, Ordering::Relaxed);
        self.rows.store(routing.rows(), Ordering::Relaxed);
        self.pair_starts[active as usize].store(routing.pair_count(), Ordering::Relaxed);
        self.pairs.store(routing.pair_count(), Ordering::Relaxed);
        self.active.store(active, Ordering::Release);
        Ok(())
    }

    /// Publishes a block that names no expert (a quantum of no rows).
    pub fn publish_none(&self) {
        self.release_all();
        self.grouped.store(0, Ordering::Relaxed);
        self.rows.store(0, Ordering::Relaxed);
        self.pairs.store(0, Ordering::Relaxed);
        self.active.store(0, Ordering::Release);
    }

    /// The experts the block names.
    pub fn active(&self) -> u32 {
        self.active.load(Ordering::Acquire)
    }

    pub fn rows(&self) -> u32 {
        self.rows.load(Ordering::Relaxed)
    }

    /// The pairs of the block that were not padding.
    pub fn pairs(&self) -> u32 {
        self.pairs.load(Ordering::Relaxed)
    }

    /// The id of the `index`-th active expert, in ascending order.
    pub fn expert(&self, index: u32) -> Option<u32> {
        (index < self.active()).then(|| self.experts[index as usize].load(Ordering::Relaxed))
    }

    /// The first work item of the `index`-th active expert and how many it has.
    pub fn items(&self, index: u32) -> Option<(u32, u32)> {
        if index >= self.active() {
            return None;
        }
        let first = self.item_starts[index as usize].load(Ordering::Relaxed);
        let end = self.item_starts[index as usize + 1].load(Ordering::Relaxed);
        end.checked_sub(first).map(|count| (first, count))
    }

    /// The first pair and row count owned by an active expert.
    pub fn expert_pairs(&self, index: u32) -> Option<(u32, u32)> {
        if index >= self.active() {
            return None;
        }
        let first = self.pair_starts[index as usize].load(Ordering::Relaxed);
        let end = self.pair_starts[index as usize + 1].load(Ordering::Relaxed);
        end.checked_sub(first).map(|count| (first, count))
    }

    /// Stores the lease of the `index`-th active expert for its expert stage. A lease that cannot be stored (no such
    /// slot) is dropped.
    pub fn hold(&self, index: u32, lease: Box<dyn HeldExpert>) {
        if let Some(slot) = self.held.get(index as usize) {
            slot.send(lease);
        }
    }

    /// Takes the lease of the `index`-th active expert, if it arrived and was not taken.
    pub fn take(&self, index: u32) -> Option<Box<dyn HeldExpert>> {
        self.held.get(index as usize)?.take()
    }

    /// Keeps the lease of the `index`-th active expert, whose submission failed after it may have queued work that
    /// reads the slot, until [`BlockPlan::release_queued`]. A lease that cannot be stored is dropped.
    pub fn hold_queued(&self, index: u32, lease: Box<dyn HeldExpert>) {
        if let Some(slot) = self.queued.get(index as usize) {
            slot.send(lease);
        }
    }

    pub(super) fn mark_grouped(&self, mask: u16) {
        self.grouped.store(u32::from(mask), Ordering::Release);
    }

    pub(super) fn grouped(&self, index: u32) -> bool {
        index < 16 && self.grouped.load(Ordering::Acquire) & (1 << index) != 0
    }

    pub(super) fn ready(&self, index: u32) -> bool {
        self.held.get(index as usize).is_some_and(Handoff::is_set)
    }

    /// Drops the lease of the `index`-th active expert that no queued work reads, when the quantum is abandoned.
    pub fn release_idle(&self, index: u32) {
        drop(self.take(index));
    }

    /// Drops every lease of the `index`-th active expert, at the quantum's retirement, when the device has stopped.
    pub fn release_queued(&self, index: u32) {
        self.release_idle(index);
        drop(self.queued.get(index as usize).and_then(Handoff::take));
    }

    /// Whether the `index`-th active expert's lease is held, in either place.
    #[cfg(test)]
    pub(crate) fn is_held(&self, index: u32) -> bool {
        [&self.held, &self.queued]
            .iter()
            .any(|slots| slots.get(index as usize).is_some_and(Handoff::is_set))
    }

    /// Drops every lease still held. The caller must cover their last queued readers before using this operation.
    pub fn release_all(&self) {
        self.held.iter().chain(&self.queued).for_each(|slot| drop(slot.take()));
    }
}

impl Drop for BlockPlan {
    fn drop(&mut self) {
        self.release_all();
    }
}

/// The pinned host memory of a block: the router's ids and weights as the device copies them, and the description the
/// plan stage writes and copies to the device. Words the host reads or writes while a copy may be in flight go through
/// atomics.
#[derive(Debug)]
pub struct MoeStaging {
    ids: PooledPinned,
    weights: PooledPinned,
    descriptor: PooledPinned,
    routing: Handoff<Box<Routing>>,
    layout: DescriptorLayout,
}

impl MoeStaging {
    /// The staging of blocks of `layout`'s extents, in loans of `pool`.
    pub fn new(pool: &Arc<PinnedPool>, layout: DescriptorLayout) -> Result<Self, CudaError> {
        let [ids, weights, descriptor] = layout.staging_bytes();
        let routing = Handoff::empty();
        routing.send(Box::new(Routing::new(layout)));
        Ok(Self {
            ids: pool.acquire(ids)?,
            weights: pool.acquire(weights)?,
            descriptor: pool.acquire(descriptor)?,
            routing,
            layout,
        })
    }

    /// The extents the staging memory was sized for.
    pub(crate) fn layout(&self) -> &DescriptorLayout {
        &self.layout
    }

    /// The pinned memory the router's ids are copied into.
    pub(crate) fn ids(&self) -> &PinnedBuffer {
        self.ids.buffer()
    }

    /// The pinned memory the router's weights are copied into.
    pub(crate) fn weights(&self) -> &PinnedBuffer {
        self.weights.buffer()
    }

    /// The pinned memory of the description the device copies in.
    pub(crate) fn descriptor(&self) -> &PinnedBuffer {
        self.descriptor.buffer()
    }

    /// The router's `i`-th expert id, as the device copied it.
    pub(crate) fn id(&self, i: usize) -> i32 {
        self.ids.buffer().word(i).load(Ordering::Relaxed) as i32
    }

    /// The router's `i`-th routing weight (BF16 bits), as the device copied it.
    pub(crate) fn weight(&self, i: usize) -> u16 {
        let word = self.weights.buffer().word(i / 2).load(Ordering::Relaxed);
        (word >> (16 * (i % 2))) as u16
    }

    /// Takes the grouping scratch for one block's plan; the plan stage gives it back with [`MoeStaging::give_back`].
    pub(crate) fn take_routing(&self) -> Result<Box<Routing>, StageError> {
        self.routing
            .take()
            .ok_or_else(|| fatal("two plan stages of one quantum ran together: the routing scratch is in use"))
    }

    pub(crate) fn give_back(&self, routing: Box<Routing>) {
        self.routing.send(routing);
    }
}

/// The state for one live quantum's MoE layers. The step claims it on submission and releases it when the quantum
/// retires.
#[derive(Debug)]
pub struct MoeBlock {
    plan: Arc<BlockPlan>,
    staging: MoeStaging,
}

impl MoeBlock {
    /// Builds a block with the capacity of `staging`. The caller's layout must match the staging layout.
    pub fn new(staging: MoeStaging, layout: &DescriptorLayout) -> Result<Self, FlashError> {
        if staging.layout() != layout {
            return Err(FlashError::refused(
                "moe block",
                format!(
                    "the caller requested {layout:?}, but the staging has {:?}",
                    staging.layout()
                ),
            ));
        }
        Ok(Self {
            plan: Arc::new(BlockPlan::new(staging.layout().max_active())),
            staging,
        })
    }

    pub fn plan(&self) -> &Arc<BlockPlan> {
        &self.plan
    }

    pub fn staging(&self) -> &MoeStaging {
        &self.staging
    }
}

#[cfg(test)]
mod tests;
