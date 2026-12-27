//! The layer's nodes around its block.
//!
//! A [`BlockStage`] is the mix of the streams for the block, the block, the injection of its output into
//! the streams, and the mix that feeds the MoE block, as one stage. The block is a [`BlockBody`]: GDN is
//! [`super::gdn::GdnBody`]; sparse attention supplies its own. [`EndInject`] injects what the MoE block wrote, and
//! [`FinalMix`] mixes the last row for the output head.

use std::fmt::Debug;
use std::sync::Arc;

use euhedral_graph::StageError;
use euhedral_inference_cuda::{DevicePtr, KernelOps};
use euhedral_inference_model::flash::chunk::ChunkAt;

use super::FlashError;
use super::hyper::{HyperScratch, HyperShape, HyperWeights};
use super::prefix::GdnPrefix;
use super::quantum::PromptArithmetic;
use crate::flash::quantum::FlashQuantum;
use crate::stages::{Launch, fatal};
use euhedral_inference_model::flash::buffers::Expansion;
use euhedral_inference_model::flash::buffers::{FlashRegions, ScratchSizes, StreamShape};
use euhedral_inference_model::flash::sequence::{Op, OpList, queue_all};

/// What a block is called with.
#[derive(Clone, Copy, Debug)]
pub struct BlockCall {
    /// The mixed rows the block reads and the rows it writes: `[rows, hidden]` each.
    pub input: DevicePtr,
    pub output: DevicePtr,
    pub rows: u32,
    /// Whether the lane runs the exact-numerics kernels.
    pub exact: bool,
    /// The scratch of the block in flight ([`FlashRegions::layer_scratch`]).
    pub scratch: DevicePtr,
    /// The expansion scratch of the NVFP4 linears' native route.
    pub expansion: Expansion,
    /// Where the rows lie in their sequence.
    pub chunk: ChunkAt,
}

/// The token mixer of a layer between its two hyper-connection sites.
pub trait BlockBody: Send + Sync + Debug {
    /// The operations of the block for `call`, in the order they are queued.
    fn ops(&self, call: &BlockCall) -> Result<OpList<'static>, FlashError>;

    /// The operations for a one-row prompt.
    fn singleton_prompt_ops(&self, call: &BlockCall) -> Result<OpList<'static>, FlashError> {
        self.ops(call)
    }

    /// The exact operator sequence for the two rows of a verifier.
    fn verify_ops(&self, call: &BlockCall, _prefix: Option<GdnPrefix>) -> Result<OpList<'static>, FlashError> {
        self.ops(call)
    }

    /// The bytes of layer scratch the block takes for `rows` rows.
    fn scratch_bytes(&self, rows: u32) -> u64;

    /// The bytes of expansion scratch its NVFP4 linears take for `rows` rows.
    fn expansion_bytes(&self, rows: u32) -> u64;
}

/// The stream shape of `hyper`.
fn stream_shape(hyper: &HyperShape) -> Result<StreamShape, FlashError> {
    StreamShape::new(hyper.hidden(), hyper.streams())
}

/// Refuses `regions` that do not fit `hyper`'s streams and mix scratch.
fn require_hyper(stage: &'static str, hyper: &HyperShape, regions: &FlashRegions, rows: u32) -> Result<(), FlashError> {
    regions.require(
        stage,
        stream_shape(hyper)?,
        ScratchSizes {
            hyper: hyper.scratch_bytes(rows),
            ..ScratchSizes::default()
        },
    )
}

/// The rows of `quantum`, within the regions' capacity.
fn rows_of(quantum: &FlashQuantum, regions: &FlashRegions) -> Result<u32, StageError> {
    let rows = quantum.rows_u32()?;
    if rows > regions.capacity_rows() {
        return Err(fatal(format!(
            "a quantum of {rows} rows exceeds the {} rows the flash regions hold",
            regions.capacity_rows()
        )));
    }
    Ok(rows)
}

/// The mix for the block, the block, its injection, and the mix for the MoE block.
#[derive(Debug)]
pub struct BlockStage {
    hyper: HyperShape,
    attention_site: HyperWeights,
    moe_site: HyperWeights,
    body: Arc<dyn BlockBody>,
    regions: FlashRegions,
    /// The layer's place among the layers of the sequence's cache, when its body reads one.
    kv_layer: Option<usize>,
    layer: usize,
}

impl BlockStage {
    /// The stage of a layer whose sites are `attention_site` (before the block) and `moe_site` (after it).
    pub fn new(
        hyper: HyperShape,
        attention_site: HyperWeights,
        moe_site: HyperWeights,
        body: Arc<dyn BlockBody>,
        regions: FlashRegions,
    ) -> Result<Self, FlashError> {
        if attention_site.inject.is_none() || moe_site.inject.is_none() {
            return Err(FlashError::refused(
                "block stage",
                "both sites of a layer carry an injection projection".to_owned(),
            ));
        }
        let capacity = regions.capacity_rows();
        regions.require(
            "block stage",
            stream_shape(&hyper)?,
            ScratchSizes {
                hyper: hyper.scratch_bytes(capacity),
                layer: body.scratch_bytes(capacity),
                expansion: body.expansion_bytes(capacity),
            },
        )?;
        Ok(Self {
            hyper,
            attention_site,
            moe_site,
            body,
            regions,
            kv_layer: None,
            layer: 0,
        })
    }

    pub(super) fn with_layer(mut self, layer: usize) -> Self {
        self.layer = layer;
        self
    }

    /// The stage of a layer whose block reads the page tables of layer `layer` of the quantum's cache.
    pub fn with_kv_layer(mut self, layer: usize) -> Self {
        self.kv_layer = Some(layer);
        self
    }

    /// The operations for `rows` rows of a sequence's first chunk, in order: the mix for the block, the block, the
    /// injection, the mix for MoE.
    pub fn ops(&self, rows: u32, exact: bool) -> Result<OpList<'static>, FlashError> {
        self.ops_at(rows, exact, ChunkAt::default())
    }

    /// The operations for `rows` rows at `chunk`.
    pub fn ops_at(&self, rows: u32, exact: bool, chunk: ChunkAt) -> Result<OpList<'static>, FlashError> {
        self.build_ops(rows, exact, chunk, PromptArithmetic::Ordinary, |body, call| {
            body.ops(call)
        })
    }

    fn build_ops(
        &self,
        rows: u32,
        exact: bool,
        chunk: ChunkAt,
        arithmetic: PromptArithmetic,
        body_ops: impl FnOnce(&dyn BlockBody, &BlockCall) -> Result<OpList<'static>, FlashError>,
    ) -> Result<OpList<'static>, FlashError> {
        let regions = &self.regions;
        let scratch = self.hyper.scratch(regions.hyper_scratch, rows);
        let mut list = self.hyper.mix_for_rows(
            &self.attention_site,
            regions.state,
            &scratch,
            regions.mixed,
            rows,
            exact,
            arithmetic.projection(),
        )?;
        list.extend(body_ops(
            self.body.as_ref(),
            &BlockCall {
                input: regions.mixed,
                output: regions.block_output,
                rows,
                exact,
                scratch: regions.layer_scratch,
                expansion: regions.expansion_scratch(),
                chunk,
            },
        )?);
        list.push(
            self.hyper
                .inject(regions.state, regions.block_output, &scratch, regions.state, rows)?,
        );
        list.extend(self.hyper.mix_for_rows(
            &self.moe_site,
            regions.state,
            &scratch,
            regions.mixed,
            rows,
            exact,
            arithmetic.projection(),
        )?);
        Ok(list)
    }
}

impl Launch<FlashQuantum> for BlockStage {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let rows = rows_of(quantum, &self.regions)?;
        let chunk = self.chunk_of(quantum)?;
        let exact = kernels.exact_numerics();
        let ops = if let Some(checkpoint) = quantum.checkpoint() {
            self.build_ops(rows, exact, chunk, PromptArithmetic::Ordinary, |body, call| {
                body.verify_ops(call, checkpoint.gdn(self.layer))
            })
        } else if quantum.prompt_arithmetic.for_lane(kernels) == PromptArithmetic::Singleton {
            self.build_ops(rows, exact, chunk, PromptArithmetic::Singleton, |body, call| {
                body.singleton_prompt_ops(call)
            })
        } else {
            self.ops_at(rows, exact, chunk)
        }
        .map_err(fatal)?;
        queue_all(&ops, kernels).map_err(fatal)
    }
}

impl BlockStage {
    /// Where the quantum's rows lie: for a layer that reads the cache, the start and the page tables of the layer from
    /// the quantum's chunk placement, which the sequence's owner supplies with the tail slot.
    fn chunk_of(&self, quantum: &FlashQuantum) -> Result<ChunkAt, StageError> {
        let Some(layer) = self.kv_layer else {
            return Ok(ChunkAt::default());
        };
        quantum.chunk_placement().at(layer).map_err(fatal)
    }
}

/// The injection of the MoE block's output into the streams (`Stages.EndInject`), by the raw weights of the MoE site's
/// mix.
#[derive(Debug)]
pub struct EndInject {
    hyper: HyperShape,
    regions: FlashRegions,
}

impl EndInject {
    /// Refuses regions of another stream shape or with too little mix scratch.
    pub fn new(hyper: HyperShape, regions: FlashRegions) -> Result<Self, FlashError> {
        require_hyper("end inject", &hyper, &regions, regions.capacity_rows())?;
        Ok(Self { hyper, regions })
    }

    /// The injection of `rows` rows.
    pub fn op(&self, rows: u32) -> Result<Op<'static>, FlashError> {
        let regions = &self.regions;
        let scratch = self.hyper.scratch(regions.hyper_scratch, rows);
        self.hyper
            .inject(regions.state, regions.block_output, &scratch, regions.state, rows)
    }
}

impl Launch<FlashQuantum> for EndInject {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let rows = rows_of(quantum, &self.regions)?;
        let op = self.op(rows).map_err(fatal)?;
        op.queue(kernels).map_err(fatal)
    }
}

/// The final mixer over the last row (`Stages.Head`'s mix): the streams of the quantum's last row mixed into
/// [`FlashRegions::final_mixed`], with no injection.
#[derive(Debug)]
pub struct FinalMix {
    hyper: HyperShape,
    site: HyperWeights,
    regions: FlashRegions,
}

impl FinalMix {
    /// The final mixer, whose site has no injection projection.
    pub fn new(hyper: HyperShape, site: HyperWeights, regions: FlashRegions) -> Result<Self, FlashError> {
        if site.inject.is_some() {
            return Err(FlashError::refused(
                "final mix",
                "the final mixer has no injection projection".to_owned(),
            ));
        }
        require_hyper("final mix", &hyper, &regions, 1)?;
        Ok(Self { hyper, site, regions })
    }

    /// The operations over the last of `rows` rows.
    pub fn ops(&self, rows: u32, exact: bool) -> Result<OpList<'static>, FlashError> {
        if rows == 0 {
            return Err(FlashError::refused(
                "final mix",
                "a final mix takes at least one row, got 0".to_owned(),
            ));
        }
        self.ops_for_row(rows - 1, exact)
    }

    pub(super) fn ops_for_row(&self, row: u32, exact: bool) -> Result<OpList<'static>, FlashError> {
        let width = u64::from(self.hyper.state_width());
        let last = self.regions.state.offset(u64::from(row) * width * 2);
        let scratch: HyperScratch = self.hyper.scratch(self.regions.hyper_scratch, 1);
        self.hyper
            .mix(&self.site, last, &scratch, self.regions.final_mixed, 1, exact)
    }
}

impl Launch<FlashQuantum> for FinalMix {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0 || quantum.verifies()
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        if self.idle(quantum) {
            return Ok(());
        }
        let rows = rows_of(quantum, &self.regions)?;
        let ops = self.ops(rows, kernels.exact_numerics()).map_err(fatal)?;
        queue_all(&ops, kernels).map_err(fatal)
    }
}

eager!(BlockStage, EndInject, FinalMix);

#[cfg(test)]
mod tests;
