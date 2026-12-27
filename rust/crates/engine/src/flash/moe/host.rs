//! What the MoE stages that keep state across a block read and write of the quantum they run for, and the device work
//! they queue through it.
//!
//! The stages are written against [`MoeHost`], so their contracts (which lease goes where, what a refusal leaves
//! behind, what an idle stage does) are tested with a fake host that needs no device. [`FlashQuantum`] is the host of the
//! real engine: it keeps the block's hand-over ([`MoeBlock`]) and queues the work as launches of a stage.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use euhedral_graph::{Marker, StageCx, StageError, Submitted, Timeline};
use euhedral_inference_cuda::{DevicePtr, KernelOps};

use super::block::BlockPlan;
use super::layer::MoeLayer;
use super::routing::{DescriptorLayout, Routing};
use crate::flash::quantum::FlashQuantum;
use crate::stages::{Launch, await_failed, fatal, run_stage};
use euhedral_inference_model::flash::sequence::{Op, queue_all};

/// The graph selects one source for all gate/up projections before the mixed buffer is published.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertInput {
    Gather,
    Indexed,
}

/// The device work of a MoE stage that depends on the block's plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeWork {
    /// The copy of the `index`-th slot address to the device, then the gate-up and the down kernels over `item_count`
    /// work items from `first_item`, for a block of `pairs` pairs.
    Expert {
        index: u32,
        first_item: u32,
        item_count: u32,
        pairs: u32,
    },
    /// One calibrated expert over a contiguous sorted pair span.
    Calibrated {
        input: ExpertInput,
        record: DevicePtr,
        first_pair: u32,
        rows: u32,
        pairs: u32,
    },
    /// Contiguous groups of ready one-row expert pairs.
    CalibratedGroups {
        records: [DevicePtr; 8],
        mask: u8,
    },
    /// Uploads the description, excluding the slot table reserved for status on resident prefill.
    Description,
    CalibratedD2Groups {
        records: [DevicePtr; 16],
        mask: u16,
    },
}

/// What the plan, fetch and expert stages read of the quantum they run for.
pub trait MoeHost: Send + Sync {
    /// Whether the published bank supplies every expert in this prefill.
    fn resident_prefill(&self) -> bool {
        false
    }
    /// Whether this work is an explicitly admitted verifier quantum.
    fn verifies(&self) -> bool;
    /// The experts the quantum's current block names and the leases of those that arrived.
    fn block_plan(&self) -> Result<&Arc<BlockPlan>, StageError>;

    /// Whether the quantum's request was cancelled, so that its experts are not needed.
    fn stopped(&self) -> bool {
        self.cancel_flag().load(Ordering::Relaxed)
    }

    /// The flag of the quantum's request: a request for an expert that carries it ends once it is set.
    fn cancel_flag(&self) -> Arc<AtomicBool>;

    /// The rows of the quantum.
    fn rows(&self) -> usize;

    /// Whether the quantum's staging memory is the size `layout` needs; the stages that write it refuse otherwise.
    fn check_staging(&self, layout: &DescriptorLayout) -> Result<(), StageError>;

    /// Takes the grouping scratch for one block's plan; [`MoeHost::give_back`] returns it.
    fn take_routing(&self) -> Result<Box<Routing>, StageError>;

    fn give_back(&self, routing: Box<Routing>);

    /// The router's `i`-th expert id and its routing weight (BF16 bits), as the device copied them.
    fn router_pick(&self, i: usize) -> (i32, u16);

    /// Stores one word of the block's description, in the memory the device copies it from.
    fn put_word(&self, word: usize, value: u32);

    /// Orders `home`, the lane the quantum retires on, behind the work that failed after it was queued on any lane.
    fn await_unmarked(&self, home: &dyn Timeline);

    /// Queues `work` of `layer` behind the markers `waits`. `Err(Retry)` means that nothing was queued: the expert stage
    /// keeps the lease in its slot for the retry, and any other error that work may have been queued.
    fn queue(
        &self,
        cx: &StageCx<'_>,
        layer: &MoeLayer,
        waits: &[Marker],
        work: MoeWork,
    ) -> Result<Submitted, StageError>;
}

/// `MoeWork` as the launch of a stage.
struct Queued<'a> {
    layer: &'a MoeLayer,
    waits: &'a [Marker],
    work: MoeWork,
}

impl Launch<FlashQuantum> for Queued<'_> {
    fn waits(&self, _quantum: &FlashQuantum) -> Vec<Marker> {
        self.waits.to_vec()
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let layout = self.layer.shape().layout();
        let descriptor = quantum.moe_block().staging().descriptor();
        match self.work {
            MoeWork::Expert {
                index,
                first_item,
                item_count,
                pairs,
            } => {
                let [gate_up, down] = self
                    .layer
                    .expert_launches(first_item, item_count, pairs)
                    .map_err(fatal)?;
                let ops = [
                    Op::Upload {
                        destination: self.layer.slot_address(index),
                        source: descriptor,
                        offset: layout.slot_offset(index),
                        bytes: 8,
                    },
                    Op::Launch(gate_up),
                    Op::Launch(down),
                ];
                queue_all(&ops, kernels)
            }
            MoeWork::Calibrated {
                input,
                record,
                first_pair,
                rows,
                pairs,
            } => {
                let exact = kernels.exact_numerics() || kernels.row_exact();
                if input == ExpertInput::Indexed {
                    let ops = self
                        .layer
                        .indexed_launches(record, first_pair, rows, pairs, quantum.rows_u32()?, exact)
                        .map_err(fatal)?
                        .map(Op::Launch);
                    return queue_all(&ops, kernels).map_err(fatal);
                }
                let ops = self
                    .layer
                    .calibrated_launches(record, first_pair, rows, pairs, exact)
                    .map_err(fatal)?
                    .map(Op::Launch);
                queue_all(&ops, kernels)
            }
            MoeWork::CalibratedGroups { records, mask } => {
                let pairs = quantum.block_plan()?.pairs();
                let mut ops = smallvec::SmallVec::<[Op<'_>; 24]>::new();
                for (start, width) in super::group::runs(mask) {
                    let launches = self
                        .layer
                        .grouped_calibrated_launches(&records[start..start + width], start as u32, pairs)
                        .map_err(fatal)?;
                    ops.extend(launches.map(Op::Launch));
                }
                queue_all(&ops, kernels)
            }
            MoeWork::CalibratedD2Groups { records, mask } => {
                let plan = quantum.block_plan()?;
                let groups =
                    super::group::pair_runs(plan, mask).ok_or_else(|| fatal("invalid verification expert spans"))?;
                let mut ops = smallvec::SmallVec::<[Op<'_>; 32]>::new();
                for run in groups {
                    let packet = super::group::pair_records(plan, &records, run)?;
                    let launches = self
                        .layer
                        .grouped_calibrated_launches(&packet[..run.rows], run.first, plan.pairs())
                        .map_err(fatal)?;
                    ops.extend(launches.map(Op::Launch));
                }
                queue_all(&ops, kernels)
            }
            MoeWork::Description => {
                let offset = if quantum.resident_prefill() {
                    layout.items_offset()
                } else {
                    0
                };
                Op::Upload {
                    destination: self.layer.descriptor().offset(offset as u64),
                    source: descriptor,
                    offset,
                    bytes: layout.bytes() - offset,
                }
                .queue(kernels)
            }
        }
        .map_err(fatal)
    }
}

impl MoeHost for FlashQuantum {
    fn resident_prefill(&self) -> bool {
        self.bank_prefill.is_some()
    }
    fn verifies(&self) -> bool {
        FlashQuantum::verifies(self)
    }

    fn block_plan(&self) -> Result<&Arc<BlockPlan>, StageError> {
        Ok(self.moe_block().plan())
    }

    fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(self.cancel.flag())
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn check_staging(&self, layout: &DescriptorLayout) -> Result<(), StageError> {
        let staged = self.moe_block().staging().layout();
        if staged != layout {
            return Err(fatal(format!(
                "the quantum's staging is sized for {staged:?}, not for the layer's {layout:?}"
            )));
        }
        Ok(())
    }

    fn take_routing(&self) -> Result<Box<Routing>, StageError> {
        self.moe_block().staging().take_routing()
    }

    fn give_back(&self, routing: Box<Routing>) {
        self.moe_block().staging().give_back(routing);
    }

    fn router_pick(&self, i: usize) -> (i32, u16) {
        let staging = self.moe_block().staging();
        (staging.id(i), staging.weight(i))
    }

    fn put_word(&self, word: usize, value: u32) {
        self.moe_block()
            .staging()
            .descriptor()
            .word(word)
            .store(value, Ordering::Relaxed);
    }

    fn await_unmarked(&self, home: &dyn Timeline) {
        await_failed(self, Some(home));
    }

    fn queue(
        &self,
        cx: &StageCx<'_>,
        layer: &MoeLayer,
        waits: &[Marker],
        work: MoeWork,
    ) -> Result<Submitted, StageError> {
        run_stage(&Queued { layer, waits, work }, self, cx)
    }
}
