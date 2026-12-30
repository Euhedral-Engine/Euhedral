//! The device stages of a layer's MoE block that run once per block: the router, the shared expert, the plan and the
//! finish. The per-expert stages are in [`super::fetch`] and [`super::expert`].
//!
//! Route copies the router's choice to pinned memory; the plan stage, behind a device-completion edge from it, reads
//! that choice on the host, groups the pairs by expert and copies the description to the device. Neither the plan nor
//! anything after it waits in a frame: the edge fires when the copies are done.

use std::sync::Arc;

use euhedral_graph::{Marker, Stage, StageCx, StageError, Submitted};
use euhedral_inference_cuda::KernelOps;

use super::host::{MoeHost, MoeWork};
use super::layer::MoeLayer;
use crate::flash::FlashError;
use crate::flash::quantum::FlashQuantum;
use crate::flash::static_bank::{LAYERS, STATUS_BYTES, UPLOAD_BYTES};
use crate::stages::{Launch, fatal};
use euhedral_inference_model::flash::sequence::{Op, queue_all};

/// The rows of `quantum`, within what `layer` routes.
fn rows_of(quantum: &FlashQuantum, layer: &MoeLayer) -> Result<u32, StageError> {
    check_rows(quantum.rows_u32()?, layer)
}

/// `rows`, when `layer` routes that many.
pub(super) fn check_rows(rows: u32, layer: &MoeLayer) -> Result<u32, StageError> {
    if rows > layer.max_rows() {
        return Err(fatal(format!(
            "a quantum of {rows} rows exceeds the {} rows layer {} routes",
            layer.max_rows(),
            layer.index()
        )));
    }
    Ok(rows)
}

/// The router: the experts of each row and their weights, copied to pinned memory.
#[derive(Debug)]
pub struct MoeRoute {
    layer: Arc<MoeLayer>,
}

impl MoeRoute {
    pub fn new(layer: Arc<MoeLayer>) -> Self {
        Self { layer }
    }
}

impl Launch<FlashQuantum> for MoeRoute {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let rows = rows_of(quantum, &self.layer)?;
        quantum.check_staging(self.layer.shape().layout())?;
        let staging = quantum.moe_block().staging();
        let (ids, weights) = self.layer.router_outputs();
        let top_k = self.layer.shape().layout().top_k() as usize;
        let pairs = rows as usize * top_k;
        let [logits, router] = self
            .layer
            .route_launches_for_rows(
                rows,
                kernels.exact_numerics(),
                quantum.prompt_arithmetic.for_lane(kernels).projection(),
            )
            .map_err(fatal)?;
        let ops = [
            Op::Launch(logits),
            Op::Launch(router),
            Op::Readback {
                destination: staging.ids(),
                offset: 0,
                source: ids,
                bytes: 4 * pairs,
            },
            Op::Readback {
                destination: staging.weights(),
                offset: 0,
                source: weights,
                bytes: 2 * pairs,
            },
        ];
        queue_all(&ops, kernels).map_err(fatal)
    }
}

/// Routes and applies the immutable calibrated bank without publishing a host route.
#[derive(Debug)]
pub(crate) struct MoeDeviceRoute(pub Arc<MoeLayer>);

impl Launch<FlashQuantum> for MoeDeviceRoute {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        if rows_of(quantum, &self.0)? != 1 {
            return Err(fatal("device expert routing requires one row"));
        }
        let bank = quantum
            .static_route
            .ok_or_else(|| fatal("missing device expert bank"))?;
        let [logits, router] = self.0.route_launches(1, kernels.exact_numerics()).map_err(fatal)?;
        queue_all(&[Op::Launch(logits), Op::Launch(router)], kernels).map_err(fatal)?;
        if let Some(compact) = &quantum.compact {
            return self.0.compact_static_ops(bank, compact, kernels).map_err(fatal);
        }
        if bank.arena == 0 {
            return Err(fatal("compact singleton has no typed bank owner"));
        }
        let route = self.0.static_ops(bank).map_err(fatal)?;
        queue_all(&route, kernels).map_err(fatal)
    }
}

/// The shared expert, beside the routed ones.
#[derive(Debug)]
pub struct MoeShared {
    layer: Arc<MoeLayer>,
}

impl MoeShared {
    pub fn new(layer: Arc<MoeLayer>) -> Self {
        Self { layer }
    }
}

impl Launch<FlashQuantum> for MoeShared {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let rows = rows_of(quantum, &self.layer)?;
        let ops = self
            .layer
            .shared_ops_for_rows(
                rows,
                kernels.exact_numerics(),
                quantum.prompt_arithmetic.for_lane(kernels).projection(),
            )
            .map_err(fatal)?;
        queue_all(&ops, kernels).map_err(fatal)
    }
}

/// The plan: groups the block's (row, expert) pairs by expert on the host and copies the description to the device.
#[derive(Debug)]
pub struct MoePlan {
    layer: Arc<MoeLayer>,
}

impl MoePlan {
    pub fn new(layer: Arc<MoeLayer>) -> Self {
        Self { layer }
    }
}

impl<Q: MoeHost> Stage<Q> for MoePlan {
    /// Plans the block and publishes it, then queues the copy. The plan is made again when the copy is retried
    /// (nothing was queued), which changes nothing: no expert is fetched before this stage submits.
    fn run(&self, quantum: &Q, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        let plan = quantum.block_plan()?;
        if quantum.rows() == 0 {
            plan.publish_none();
            return Ok(Submitted::done());
        }
        let rows = u32::try_from(quantum.rows())
            .map_err(|_| fatal(format!("{} rows exceed a launch", quantum.rows())))
            .and_then(|rows| check_rows(rows, &self.layer))?;
        quantum.check_staging(self.layer.shape().layout())?;
        let mut routing = quantum.take_routing()?;
        let planned = routing.plan(rows, |i| quantum.router_pick(i).0, |i| quantum.router_pick(i).1);
        if let Err(error) = planned {
            quantum.give_back(routing);
            return Err(fatal(format!("layer {}: {error}", self.layer.index())));
        }
        routing.fill(&mut |word, value| quantum.put_word(word, value));
        if quantum.resident_prefill()
            && let Err(error) = super::bank::write_tiles(&routing, |word, value| quantum.put_word(word, value))
        {
            quantum.give_back(routing);
            return Err(fatal(error));
        }
        let published = plan.publish(&routing);
        quantum.give_back(routing);
        published.map_err(|error| fatal(format!("layer {}: {error}", self.layer.index())))?;
        quantum.queue(cx, &self.layer, &[], MoeWork::Description)
    }
}

/// The ordered sum of the experts' outputs, combined with the shared expert's gated output into the block's output.
#[derive(Debug)]
pub struct MoeFinish {
    layer: Arc<MoeLayer>,
    indexed: bool,
}

impl MoeFinish {
    pub fn new(layer: Arc<MoeLayer>) -> Self {
        Self { layer, indexed: false }
    }

    pub(in crate::flash) fn indexed(layer: Arc<MoeLayer>) -> Self {
        Self { layer, indexed: true }
    }
}

impl Launch<FlashQuantum> for MoeFinish {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let rows = rows_of(quantum, &self.layer)?;
        let plan = quantum.moe_block().plan();
        if let Some(bank) = quantum.bank_prefill {
            if !self.indexed
                || quantum.static_route.is_some()
                || quantum.verifies()
                || kernels.exact_numerics()
                || kernels.row_exact()
            {
                return Err(fatal("incompatible resident prefill launch"));
            }
            if quantum.stopped() {
                return Ok(());
            }
            if let Some(compact) = &quantum.compact {
                self.layer
                    .compact_prefill_ops(bank, compact, plan, rows, kernels)
                    .map_err(fatal)?;
            } else {
                if bank.arena == 0 {
                    return Err(fatal("compact prefill has no typed bank owner"));
                }
                let ops = self
                    .layer
                    .bank_ops(bank, plan, rows, quantum.fused_weight_combine)
                    .map_err(fatal)?;
                queue_all(&ops, kernels).map_err(fatal)?;
            }
            // Ordered after the descriptor upload. Retire the status copy even on chunks that skip the head.
            if self.layer.index() as usize + 1 == LAYERS {
                Op::Readback {
                    destination: quantum.moe_block().staging().descriptor(),
                    offset: 0,
                    source: bank.table.offset(UPLOAD_BYTES as u64),
                    bytes: STATUS_BYTES,
                }
                .queue(kernels)
                .map_err(fatal)?;
            }
            return Ok(());
        }
        let ops = if self.indexed {
            if quantum.static_route.is_some() || quantum.verifies() || rows != plan.rows() {
                return Err(fatal("incompatible indexed expert finish plan"));
            }
            self.layer.indexed_finish_ops(rows, plan.pairs())
        } else {
            let pairs = if quantum.static_route.is_some() {
                8
            } else {
                plan.pairs()
            };
            self.layer.finish_ops(rows, pairs)
        }
        .map_err(fatal)?;
        queue_all(&ops, kernels).map_err(fatal)
    }
}

/// Publishes the layer-wide mixed pack on the same readiness edge as the router.
#[derive(Debug)]
pub(in crate::flash) struct MoePack(Arc<MoeLayer>);

impl MoePack {
    pub(in crate::flash) fn new(layer: Arc<MoeLayer>) -> Result<Self, FlashError> {
        layer.pack_mixed(layer.max_rows())?;
        Ok(Self(layer))
    }
}

impl Launch<FlashQuantum> for MoePack {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.rows == 0
    }
    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let launch = self.0.pack_mixed(rows_of(quantum, &self.0)?).map_err(fatal)?;
        queue_all(&[Op::Launch(launch)], kernels).map_err(fatal)
    }
}

/// The routed projection, shared projection and finish are one home-lane submission.
pub(crate) struct MoeDeviceSubmission {
    route: MoeDeviceRoute,
    shared: MoeShared,
    finish: MoeFinish,
}

impl MoeDeviceSubmission {
    pub(crate) fn new(layer: &Arc<MoeLayer>) -> Self {
        Self {
            route: MoeDeviceRoute(Arc::clone(layer)),
            shared: MoeShared::new(Arc::clone(layer)),
            finish: MoeFinish::new(Arc::clone(layer)),
        }
    }

    /// Each projection group and the finish share one submission. After a refusal only the accepted prefix can retire.
    #[inline]
    fn submit<Q: ?Sized>(
        &self,
        queue: &mut Q,
        route: impl FnOnce(&MoeDeviceRoute, &mut Q) -> Result<(), StageError>,
        shared: impl FnOnce(&MoeShared, &mut Q) -> Result<(), StageError>,
        finish: impl FnOnce(&MoeFinish, &mut Q) -> Result<(), StageError>,
    ) -> Result<(), StageError> {
        route(&self.route, queue)?;
        shared(&self.shared, queue)?;
        finish(&self.finish, queue)
    }
}

impl Launch<FlashQuantum> for MoeDeviceSubmission {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        self.route.idle(quantum)
    }

    fn waits(&self, quantum: &FlashQuantum) -> Vec<Marker> {
        let mut waits = self.route.waits(quantum);
        waits.extend(self.shared.waits(quantum));
        waits.extend(self.finish.waits(quantum));
        waits
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        if self.idle(quantum) {
            return Ok(());
        }
        if quantum.verifies() {
            return Err(fatal("verification requires its own expert plan"));
        }
        self.submit(
            kernels,
            |route, queue| route.launch(quantum, queue),
            |shared, queue| shared.launch(quantum, queue),
            |finish, queue| finish.launch(quantum, queue),
        )
    }
}

eager!(MoeRoute, MoeDeviceSubmission, MoeShared, MoeFinish, MoePack);

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../../../tests/unit/flash/moe/submission.rs"]
mod submission_tests;
