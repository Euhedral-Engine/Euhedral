//! One position-independent submission per GDN layer of resident, single-row Qwen4 decode.
//! Only the sequence's static graph can address these recordings. Attention still takes its chunk
//! placement from the quantum, and the head copies the layer statuses into that quantum's staging.

use std::mem::size_of;
use std::sync::{Arc, OnceLock};

use euhedral_gpu::cuda::{CudaGpu, CudaGraph, CudaKernel};
use euhedral_gpu::{Args, Enqueue, GraphHold, Launch as Geometry, SharedGraphCache};
use euhedral_graph::{LaneId, Stage, StageCx, StageError, Submitted};
use euhedral_inference_cuda::launch::catalog::MAX_ARGUMENTS;
use euhedral_inference_cuda::launch::ops::RusteeOps;
use euhedral_inference_edrl::FlashLayerType;
use euhedral_inference_model::residency::flash::DEFAULT_RUNTIME_RESERVE_BYTES;
use euhedral_inference_model::workspace::Workspace;

use super::block::{BlockStage, EndInject};
use super::moe::stages::MoeDeviceSubmission;
use super::quantum::{FlashQuantum, PromptArithmetic};
use super::static_bank::{BankView, LAYERS};
use crate::quantum::whole::{Launches, Site, run_held};
use crate::stages::{Launch, StageQuantum, fatal};

/// The layer mask is shared by the admission, dependency plan and stage builder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Layers(u64);

impl Layers {
    pub(super) fn admit(
        kinds: &[FlashLayerType],
        runtime: u64,
        host: u64,
        exact: bool,
        captures_per_view: u32,
    ) -> Self {
        // The driver owns the executable pool inside the existing runtime reserve.
        if captures_per_view == 0 || exact || runtime < DEFAULT_RUNTIME_RESERVE_BYTES || kinds.len() != LAYERS {
            return Self::default();
        }
        let mut layers = Self::default();
        for (index, kind) in kinds.iter().enumerate() {
            if matches!(kind, FlashLayerType::GatedDeltaNet) {
                layers.0 |= 1 << index;
            }
        }
        if layers.host_bytes() <= host {
            layers
        } else {
            Self::default()
        }
    }

    pub(super) fn contains(self, layer: usize) -> bool {
        layer < LAYERS && self.0 & (1 << layer) != 0
    }

    fn count(self) -> usize {
        self.0.count_ones() as usize
    }

    pub(super) fn host_bytes(self) -> u64 {
        // Qwen4 MoE inventory requires contiguous BF16 for all fixed projections. Each is
        // one launch even with a split reduction. Two six-op mixers, ten GDN ops and one
        // injection precede nine routed ops, five shared ops, two finish ops and one injection.
        // Round the recording vectors to their next capacity. Every argument is a word and
        // a layout slot (offset, size, alignment). No tensor maps, host transfers or update pass.
        const SLOTS: usize = (23usize + 16 + 1).next_power_of_two();
        const NODE: usize = size_of::<usize>() + size_of::<(CudaKernel, Geometry, Args)>();
        const WORDS: usize = MAX_ARGUMENTS * (size_of::<u64>() + size_of::<(u32, u16, u16)>());
        let bytes = size_of::<CudaGraph>() + SLOTS * (NODE + WORDS) + size_of::<OnceLock<GraphHold>>();
        (self.count() * bytes) as u64
    }
}

/// Private to a single stepper, which binds the compiled kernels, layer weights, state, bank and scratch
/// for its entire life. A new stepper always records anew, even if a former address gets reused.
#[derive(Debug)]
pub(super) struct Recordings {
    gpu: Arc<CudaGpu>,
    cache: SharedGraphCache<CudaGpu, usize>,
    bank: BankView,
    workspace: Arc<Workspace>,
    layers: Layers,
}

impl Recordings {
    pub(super) fn new(
        layers: Layers,
        gpu: &Arc<CudaGpu>,
        bank: BankView,
        workspace: &Arc<Workspace>,
    ) -> Option<Arc<Self>> {
        if layers.count() == 0 {
            return None;
        }
        let cache = SharedGraphCache::with_capacity(layers.count());
        // GDN uses no token position. Router choices and status change in the device buffers;
        // neither the selected experts nor the pinned status destination are launch arguments.
        cache.set_replay_as_recorded(true);
        Some(Arc::new(Self {
            gpu: Arc::clone(gpu),
            cache,
            bank,
            workspace: Arc::clone(workspace),
            layers,
        }))
    }

    pub(super) fn begin(self: &Arc<Self>) -> Run {
        Run {
            owner: Arc::clone(self),
            holds: (0..self.layers.count()).map(|_| OnceLock::new()).collect(),
        }
    }
}

/// A separate hold for every submission, retained by the quantum through failed or canceled retirement.
#[derive(Debug)]
pub(super) struct Run {
    owner: Arc<Recordings>,
    holds: Box<[OnceLock<GraphHold>]>,
}

pub(super) struct ResidentLayer {
    pub index: usize,
    pub block: Arc<BlockStage>,
    pub experts: MoeDeviceSubmission,
    pub end: Arc<EndInject>,
}

struct Body<'a>(&'a ResidentLayer, &'a FlashQuantum);

impl Launches<CudaGpu> for Body<'_> {
    fn launch<E: Enqueue<Kernel = CudaKernel>>(&mut self, queue: &mut E) -> Result<(), StageError> {
        let Self(layer, quantum) = *self;
        let lanes = quantum.lanes();
        let mut ops = RusteeOps::new(queue, lanes.kernels(), lanes.modes(false, false))
            .with_pdl(false)
            .with_resident_decode(quantum.resident_decode());
        layer.block.launch(quantum, &mut ops)?;
        layer.experts.launch(quantum, &mut ops)?;
        layer.end.launch(quantum, &mut ops)
    }
}

impl Stage<FlashQuantum> for ResidentLayer {
    fn run(&self, quantum: &FlashQuantum, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        quantum.check_prepared()?;
        let run = quantum
            .replay
            .as_ref()
            .ok_or_else(|| fatal("missing resident GDN recordings"))?;
        let owner = &run.owner;
        let bank = quantum.static_route.ok_or_else(|| fatal("missing resident GDN bank"))?;
        let mode = quantum.submit_mode();
        let lanes = quantum.lanes();
        if !owner.layers.contains(self.index)
            || quantum.rows != 1
            || quantum.logits_rows != 1
            || quantum.verifies()
            || quantum.bank_prefill.is_some()
            || quantum.prompt_arithmetic != PromptArithmetic::Ordinary
            || mode.row_exact
            || mode.prompt
            || mode.pdl
            || lanes.modes(false, false).exact_numerics
            || bank.arena != owner.bank.arena
            || bank.table != owner.bank.table
            || !Arc::ptr_eq(&owner.workspace, &quantum.workspace)
            || cx.lane != Some(LaneId(0))
        {
            return Err(fatal("resident GDN submission does not match its recording scope"));
        }
        let lane = lanes.get(LaneId(0)).ok_or_else(|| fatal("missing GDN home lane"))?;
        let slot = (owner.layers.0 & ((1 << self.index) - 1)).count_ones() as usize;
        let hold = &run.holds[slot];
        if hold.get().is_some() {
            return Err(fatal("resident GDN layer already submitted"));
        }
        let waits: Vec<_> = cx
            .waits
            .iter()
            .copied()
            .chain(self.block.waits(quantum))
            .chain(self.experts.waits(quantum))
            .chain(self.end.waits(quantum))
            .filter(|marker| marker.lane != LaneId(0))
            .collect();
        let site = Site {
            gpu: &*owner.gpu,
            lane: &**lane,
            waits: &waits,
        };
        let (_, marker) = run_held(&site, &owner.cache, self.index, &mut Body(self, quantum), hold)?;
        Ok(Submitted::marker(marker))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/flash/replay.rs"]
mod tests;
