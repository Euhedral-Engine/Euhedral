//! The Flash-Next model step as one plan for a row bucket: the dense stages,
//! the layer's block, its mixture of experts and the end injection for every layer in order, then the final
//! mix and the head. A step runs as a quantum on the graph of its bucket: [`Buckets::bucket_for`] chooses the bucket
//! of a row count, [`FlashStep`] holds one RustEE graph per bucket, and [`FlashStep::start`] starts a quantum on the
//! graph of its bucket behind the quantum before it on the workspace.
//!
//! One quantum at a time per workspace: the layer scratch, the streams and the logits are shared by every quantum,
//! so a new quantum's first stage (the embedding, node 0, which writes the streams) waits for the sink (the head,
//! the last node, whose marker covers the quantum's device work) of the quantum before it ([`dependencies`]). The
//! host roots of the n-gram embedding touch only the quantum's own state and need no such edge.
//!
//! Resident GDN layers can replay individually. The full step stays a stage graph. It has host stages (the
//! expert fetches, the plan that reads the route's copy), a device-completion edge, kernel arguments the host
//! decides from the route (an expert's pair range, the finish's pair count) and the position as a kernel argument in
//! the sparse attention, so no one body holds for every quantum of a key.
//! The one-row calibrated graph claims ready experts in a batch before the ordinary per-expert stages.

use std::fmt;
use std::sync::Arc;

use euhedral_graph::{EdgeKind, ExternalEdge, GraphError, LaneId, QuantumOutcome, Stage, StageGraph, StageId};
use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel;
use euhedral_inference_cuda::launch::moe_ops::CALIBRATED_MAX_ROWS;
use euhedral_inference_edrl::FlashConfig;
use euhedral_inference_model::flash_config::LARGEST_PREFILL_CHUNK_TOKENS;
use euhedral_inference_model::residency::layout::PAGE_TOKENS;
use smallvec::SmallVec;
use thiserror::Error;

use crate::runtime::{Drains, GraphSeat};

use super::FlashError;
use super::assembly::StaticStages;
use super::plan::{DensePlan, NodeKind};
use crate::flash::quantum::FlashQuantum;
use crate::quantum::{Dependency, Predecessor, Started, external_edges, no_slot_readers};

const OP: &str = "step";

/// The rows up to which the middle bucket serves.
pub(super) const MIDDLE_BUCKET: u32 = 16;

const INDEXED_EXPERTS: u32 = 256;
const INDEXED_TOP_K: u32 = 8;

/// The calibrated workspace admits at most 65,535 routed pairs. Keep the chunk on a KV page boundary.
pub(super) const MAX_INDEXED_PREFILL_CHUNK_TOKENS: u64 =
    CALIBRATED_MAX_ROWS as u64 / INDEXED_TOP_K as u64 / PAGE_TOKENS * PAGE_TOKENS;

pub(super) fn indexed_prefill_shape(config: &FlashConfig) -> bool {
    config.qwen4_moe.is_some()
        && config.text.hidden_size == 2048
        && config.moe.num_experts == INDEXED_EXPERTS
        && config.moe.experts_per_token == INDEXED_TOP_K
        && config.moe.intermediate_size == 512
}

/// Both projections must resolve. A narrow expert still needs the scalar kernel when others use MMA.
pub(super) fn indexed_prefill_kernels(resolved: impl Fn(Qwen4Kernel) -> bool) -> bool {
    [Qwen4Kernel::IndexedGateUp, Qwen4Kernel::IndexedMmaGateUp]
        .into_iter()
        .all(resolved)
}

/// The row buckets of a model, and the width of the MoE block of each.
///
/// A bucket is the row count a plan is built for: 1 for a decode row, `min(16, max_rows)` up to 16 rows, and `max_rows`
/// above. Its MoE block names at most `min(experts, bucket * experts_per_token)` experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buckets {
    max_rows: u32,
    experts: u32,
    experts_per_token: u32,
    indexed_prefill: bool,
    resident_prefill: bool,
    compact_prompt: bool,
}

impl Buckets {
    /// The buckets of a step of at most `max_rows` rows (the residency plan's prefill chunk) over a model of `experts`
    /// experts, `experts_per_token` of them chosen for each row.
    pub fn new(max_rows: u32, experts: u32, experts_per_token: u32) -> Result<Self, FlashError> {
        for (name, value) in [
            ("rows", max_rows),
            ("experts", experts),
            ("experts per token", experts_per_token),
        ] {
            if value == 0 {
                return Err(FlashError::refused(OP, format!("a step of 0 {name}")));
            }
        }
        if experts_per_token > experts {
            return Err(FlashError::refused(
                OP,
                format!("{experts_per_token} experts per token of {experts} experts"),
            ));
        }
        Ok(Self {
            max_rows,
            experts,
            experts_per_token,
            indexed_prefill: false,
            resident_prefill: false,
            compact_prompt: false,
        })
    }

    /// Builds the bucket capabilities shared by startup admission and graph assembly.
    pub(super) fn for_graph(
        max_rows: u32,
        config: &FlashConfig,
        published: bool,
        native: bool,
        exact: bool,
        resolved: impl Fn(Qwen4Kernel) -> bool,
    ) -> Result<Self, FlashError> {
        Ok(
            Self::new(max_rows, config.moe.num_experts, config.moe.experts_per_token)?
                .with_prefill_kernels(&resolved)
                .with_resident_prefill(config, published, native, exact, resolved),
        )
    }

    /// Records whether graph assembly can use the shared prefill pack.
    pub(super) fn with_prefill_kernels(mut self, resolved: impl Fn(Qwen4Kernel) -> bool) -> Self {
        self.indexed_prefill = indexed_prefill_kernels(resolved);
        self
    }

    /// A published bank replaces the largest indexed graph. Smaller buckets and verification keep their graphs.
    pub(super) fn with_resident_prefill(
        mut self,
        config: &FlashConfig,
        published: bool,
        native: bool,
        exact: bool,
        resolved: impl Fn(Qwen4Kernel) -> bool,
    ) -> Self {
        use Qwen4Kernel::*;
        self.resident_prefill = published
            && native
            && !exact
            && self.indexed(config, self.max_rows)
            && [
                BankCheck,
                BankGateMma,
                BankGateScalar,
                BankPackDown,
                BankDownMma,
                BankDownScalar,
            ]
            .into_iter()
            .all(resolved);
        self
    }

    /// All ordinary prompt buckets need the resident table when there is no native cache.
    /// One-token decode continues to enter the separate static graph.
    pub(super) fn compact_prompts(mut self) -> Result<Self, FlashError> {
        if !self.resident_prefill || self.max_rows > super::compact_route::MAX_PREFILL_ROWS {
            return Err(FlashError::refused(OP, "compact prompt graph was not admitted"));
        }
        self.compact_prompt = true;
        Ok(self)
    }

    fn indexed(&self, config: &FlashConfig, bucket: u32) -> bool {
        let rows = u64::from(bucket);
        self.indexed_prefill
            && (LARGEST_PREFILL_CHUNK_TOKENS..=MAX_INDEXED_PREFILL_CHUNK_TOKENS).contains(&rows)
            && rows.is_multiple_of(PAGE_TOKENS)
            && self.experts == INDEXED_EXPERTS
            && self.experts_per_token == INDEXED_TOP_K
            && indexed_prefill_shape(config)
    }

    /// Only prompt chunks can exceed the middle bucket. Decode takes one row and verification takes two.
    pub(super) fn uses_bank(&self, rows: u32, prefill: bool, verification: bool) -> Result<bool, FlashError> {
        if self.compact_prompt {
            self.bucket_for(rows)?;
            if verification || (!prefill && rows != 1) {
                return Err(FlashError::refused(OP, "unsupported compact prompt or decode"));
            }
            return Ok(prefill);
        }
        let resident = self.resident_prefill && rows > MIDDLE_BUCKET;
        if resident && (!prefill || verification) {
            return Err(FlashError::refused(
                OP,
                format!("{rows} rows exceed the {MIDDLE_BUCKET}-row non-prompt bucket on a resident graph"),
            ));
        }
        Ok(resident)
    }

    /// The bucket of a step of `rows` rows. A step of no rows, or of more than the largest bucket, is refused with
    /// the count and the limit.
    pub fn bucket_for(&self, rows: u32) -> Result<u32, FlashError> {
        if rows == 0 {
            return Err(FlashError::refused(OP, "a step of 0 rows".to_owned()));
        }
        if rows > self.max_rows {
            return Err(FlashError::refused(
                OP,
                format!("a step of {rows} rows exceeds the largest bucket of {}", self.max_rows),
            ));
        }
        Ok(match rows {
            1 => 1,
            2..=MIDDLE_BUCKET => MIDDLE_BUCKET.min(self.max_rows),
            _ => self.max_rows,
        })
    }

    /// Where the bucket of a step of `rows` rows is among the [`sizes`](Buckets::sizes): the place of its graph, which
    /// [`FlashStep`] builds in that order. Refuses what [`bucket_for`](Buckets::bucket_for) refuses, and a count that
    /// does not fit 32 bits.
    pub fn index_for(&self, rows: usize) -> Result<usize, FlashError> {
        let rows = u32::try_from(rows).map_err(|_| FlashError::refused(OP, format!("a step of {rows} rows")))?;
        let bucket = self.bucket_for(rows)?;
        self.sizes()
            .iter()
            .position(|size| *size == bucket)
            .ok_or_else(|| FlashError::refused(OP, format!("no graph for the bucket of {bucket} rows")))
    }

    /// The distinct buckets, ascending.
    pub fn sizes(&self) -> SmallVec<[u32; 3]> {
        let mut sizes: SmallVec<[u32; 3]> = [1, MIDDLE_BUCKET.min(self.max_rows), self.max_rows]
            .into_iter()
            .collect();
        sizes.dedup();
        sizes
    }

    /// The experts the MoE block of a `bucket` names at most (`MoeLayer`'s expert width).
    pub fn expert_width(&self, bucket: u32) -> u32 {
        self.experts.min(bucket.saturating_mul(self.experts_per_token))
    }

    /// The plan of the step of `bucket` rows. A row count that is not one of the [`sizes`](Buckets::sizes) is refused.
    pub fn plan(&self, config: &FlashConfig, bucket: u32) -> Result<DensePlan, FlashError> {
        if !self.sizes().contains(&bucket) {
            return Err(FlashError::refused(
                OP,
                format!("{bucket} rows is not one of the buckets {:?}", self.sizes()),
            ));
        }
        if self.compact_prompt {
            return DensePlan::with_resident_prefill(config);
        }
        let width = self.expert_width(bucket);
        if bucket == 1 && config.qwen4_moe.is_some() && (2..=8).contains(&width) {
            return DensePlan::with_grouped_moe(config, width);
        }
        if self.indexed(config, bucket) {
            if self.resident_prefill {
                return DensePlan::with_resident_prefill(config);
            }
            return DensePlan::with_indexed_moe(config, width);
        }
        DensePlan::with_moe(config, width)
    }

    /// The verifier has its own graph with at most two tokens' experts. Its stages reuse the middle bucket's
    /// workspace and descriptor capacity.
    pub(super) fn verification_plan(&self, config: &FlashConfig) -> Result<(u32, DensePlan), FlashError> {
        let bucket = self.bucket_for(2)?;
        let width = self.expert_width(2);
        if config.qwen4_moe.is_none() || !(2..=8).contains(&self.experts_per_token) {
            return Err(FlashError::refused(
                OP,
                format!(
                    "Flash verification needs calibrated Qwen4 MoE with at most eight experts per token, got {}",
                    self.experts_per_token,
                ),
            ));
        }
        Ok((bucket, DensePlan::with_verification_moe(config, width)?))
    }

    /// The stage whose marker covers the device work of a step of `bucket` rows: what a [`Started`] names as its sink,
    /// so that the quantum after it waits for the right stage of the graph of its own bucket.
    pub fn sink(&self, config: &FlashConfig, bucket: u32) -> Result<StageId, FlashError> {
        sink_of(&self.plan(config, bucket)?)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum GraphIndex {
    Ordinary(usize),
    Verification,
    Static,
}

fn graph_index(buckets: &Buckets, rows: usize, verification: bool) -> Result<GraphIndex, FlashError> {
    if verification {
        if rows != 2 {
            return Err(FlashError::refused(
                OP,
                format!("Flash verification takes two rows, got {rows}"),
            ));
        }
        buckets.bucket_for(2)?;
        return Ok(GraphIndex::Verification);
    }
    Ok(GraphIndex::Ordinary(buckets.index_for(rows)?))
}

/// The edges a quantum starts with behind the quantum before it on the workspace (`after` is that quantum, or empty
/// when it retired): the embedding waits for its sink, and nothing else of the quantum waits for it.
pub fn dependencies(after: &[Predecessor<'_>]) -> SmallVec<[Dependency; 16]> {
    external_edges(&[], after)
}

/// The stage whose marker covers a quantum's device work: the last node of `plan`; refused for a plan of no node.
pub fn sink_of(plan: &DensePlan) -> Result<StageId, FlashError> {
    plan.nodes()
        .len()
        .checked_sub(1)
        .map(StageId)
        .ok_or_else(|| FlashError::refused(OP, "a plan of no node".to_string()))
}

/// What builds the RustEE stage of a node.
pub trait NodeStages {
    /// The stage of the node `kind` in the plan of `bucket` rows.
    fn stage(&self, bucket: u32, kind: NodeKind) -> Result<Arc<dyn Stage<FlashQuantum>>, FlashError>;
}

/// The stages of `plan`, one for each node in node order: the order of the graph's stage ids.
pub fn stages_of(
    plan: &DensePlan,
    bucket: u32,
    source: &dyn NodeStages,
) -> Result<Vec<Arc<dyn Stage<FlashQuantum>>>, FlashError> {
    plan.nodes()
        .iter()
        .map(|node| source.stage(bucket, node.kind))
        .collect()
}

/// What stops a step from being built or started.
#[derive(Debug, Error)]
pub enum StepError {
    #[error(transparent)]
    Flash(#[from] FlashError),
    #[error(transparent)]
    Graph(#[from] GraphError),
}

/// The graph of one bucket and the stage that ends it.
struct BucketGraph {
    bucket: u32,
    graph: Arc<StageGraph<FlashQuantum>>,
    sink: StageId,
}

/// The step's graphs, one for each bucket, on one home lane.
#[derive(Debug)]
pub struct FlashStep {
    buckets: Buckets,
    graphs: Vec<BucketGraph>,
    verifier: Option<BucketGraph>,
    static_route: Option<BucketGraph>,
}

impl fmt::Debug for BucketGraph {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BucketGraph")
            .field("bucket", &self.bucket)
            .field("sink", &self.sink)
            .finish_non_exhaustive()
    }
}

impl FlashStep {
    /// The graph of every bucket of `buckets` for `config`, its device stages on lane `home`, run on `seat`.
    /// `retire` receives each quantum, with its outcome, once its device work has completed.
    pub fn new(
        config: &FlashConfig,
        buckets: Buckets,
        seat: &GraphSeat,
        home: LaneId,
        source: &dyn NodeStages,
        retire: impl Fn(FlashQuantum, QuantumOutcome) + Send + Sync + 'static,
    ) -> Result<Self, StepError> {
        let retire: Arc<dyn Fn(FlashQuantum, QuantumOutcome) + Send + Sync> = Arc::new(retire);
        let mut graphs = Vec::new();
        for bucket in buckets.sizes() {
            let plan = buckets.plan(config, bucket)?;
            graphs.push(Self::build_graph(
                &plan,
                bucket,
                seat,
                home,
                source,
                Arc::clone(&retire),
            )?);
        }
        Ok(Self {
            buckets,
            graphs,
            verifier: None,
            static_route: None,
        })
    }

    /// Installs the dedicated graph before an owner has admitted any verification work.
    pub fn install_verifier(
        &mut self,
        config: &FlashConfig,
        seat: &GraphSeat,
        home: LaneId,
        source: &dyn NodeStages,
        retire: impl Fn(FlashQuantum, QuantumOutcome) + Send + Sync + 'static,
    ) -> Result<(), StepError> {
        if self.verifier.is_some() {
            return Err(FlashError::refused(OP, "the Flash verification graph is already installed").into());
        }
        let (bucket, plan) = self.buckets.verification_plan(config)?;
        self.verifier = Some(Self::build_graph(&plan, bucket, seat, home, source, Arc::new(retire))?);
        Ok(())
    }

    pub(super) fn install_static_route(
        &mut self,
        config: &FlashConfig,
        seat: &GraphSeat,
        home: LaneId,
        source: &StaticStages<'_>,
        retire: impl Fn(FlashQuantum, QuantumOutcome) + Send + Sync + 'static,
    ) -> Result<(), StepError> {
        let plan = DensePlan::with_device_routing(config, source.replay)?;
        self.static_route = Some(Self::build_graph(&plan, 1, seat, home, source, Arc::new(retire))?);
        Ok(())
    }

    fn build_graph(
        plan: &DensePlan,
        bucket: u32,
        seat: &GraphSeat,
        home: LaneId,
        source: &dyn NodeStages,
        retire: Arc<dyn Fn(FlashQuantum, QuantumOutcome) + Send + Sync>,
    ) -> Result<BucketGraph, StepError> {
        let mut spec = plan.spec(home)?;
        seat.fit(&mut spec, usize::from(home.0)..usize::from(home.0) + 1);
        let graph = StageGraph::new(
            spec,
            stages_of(plan, bucket, source)?,
            seat.runtime.clone(),
            &seat.lattice,
            seat.partitions,
            move |mut quantum, outcome| {
                quantum.release_moe();
                retire(quantum, outcome);
            },
        )?;
        Ok(BucketGraph {
            bucket,
            graph,
            sink: sink_of(plan)?,
        })
    }

    /// Every stage graph of the step, to be drained by the teardown.
    pub(crate) fn layers(&self) -> Vec<Arc<dyn Drains>> {
        self.graphs
            .iter()
            .chain(self.verifier.iter())
            .chain(self.static_route.iter())
            .map(|entry| Arc::clone(&entry.graph) as Arc<dyn Drains>)
            .collect()
    }

    /// Starts `quantum`, whose input record the owner has prepared, on the graph of its bucket, behind `after` (the
    /// quantum before it on the workspace, until it retires).
    pub fn start(&self, quantum: FlashQuantum, after: &[&Started]) -> Result<Started, (StepError, Box<FlashQuantum>)> {
        self.start_at_dispatch(quantum, after, || {})
    }

    pub(super) fn start_at_dispatch(
        &self,
        mut quantum: FlashQuantum,
        after: &[&Started],
        dispatching: impl FnOnce(),
    ) -> Result<Started, (StepError, Box<FlashQuantum>)> {
        let index = if quantum.static_route.is_some() && quantum.rows() == 1 && !quantum.verifies() {
            Ok(GraphIndex::Static)
        } else {
            graph_index(&self.buckets, quantum.rows(), quantum.verifies())
        };
        let entry = index.and_then(|index| {
            match index {
                GraphIndex::Ordinary(index) => self.graphs.get(index),
                GraphIndex::Verification => self.verifier.as_ref(),
                GraphIndex::Static => self.static_route.as_ref(),
            }
            .ok_or_else(|| {
                FlashError::refused(
                    OP,
                    format!(
                        "no Flash graph for {} rows with verification={}",
                        quantum.rows(),
                        quantum.verifies(),
                    ),
                )
            })
        });
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => return Err((error.into(), Box::new(quantum))),
        };
        let serial = quantum.id();
        let predecessors: SmallVec<[Predecessor<'_>; 4]> = after
            .iter()
            .map(|previous| Predecessor {
                root: previous.root,
                sink: previous.sink,
                slot_readers: &previous.slot_readers,
            })
            .collect();
        let external = dependencies(&predecessors).into_iter().map(|edge| ExternalEdge {
            from: after[edge.predecessor].reference.clone(),
            from_stage: edge.from_stage,
            to_stage: edge.to_stage,
            kind: EdgeKind::Submission,
        });
        if !quantum.claim_moe() {
            return Err((
                FlashError::refused(OP, "the MoE block belongs to another live quantum").into(),
                Box::new(quantum),
            ));
        }
        // The graph has one compute lane, the step's home, so no hash has a lane to pick.
        dispatching();
        let reference = entry.graph.start(quantum, external, None).map_err(|mut refused| {
            refused.quantum.release_moe();
            (refused.error.into(), Box::new(refused.quantum))
        })?;
        Ok(Started {
            serial,
            reference,
            root: StageId(0),
            sink: entry.sink,
            slot_readers: no_slot_readers(),
        })
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/step_verifier.rs"]
mod verifier_tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/compact_buckets.rs"]
mod compact_buckets_tests;
