//! One MoE layer's configuration: its shape, weights and device scratch, and the operations of each of its steps.
//!
//! The steps are pure: given the rows and the plan of a block they list the launches and copies a stage queues, so a
//! test reads them as lines and the stages ([`super::stages`], [`super::expert`]) only choose when to queue them.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;

use euhedral_inference_cuda::DevicePtr;
use smallvec::smallvec;

use super::ops::{self, ExpertGeometry, ExpertItems, ROUTER_MAX_EXPERTS, ROUTER_MAX_TOP_K};
use super::routing::DescriptorLayout;
use super::source::ExpertSource;
use crate::flash::FlashError;
use crate::flash::load::FixedLinear;
use crate::flash::ops::{Bf16Rows, linear_bf16_for_rows};
use crate::flash::static_bank::BankView;
use crate::flash::step::{MAX_INDEXED_PREFILL_CHUNK_TOKENS, MIDDLE_BUCKET};
use euhedral_inference_cuda::shapes::Launch;
use euhedral_inference_model::flash::buffers::Weight;
use euhedral_inference_model::flash::buffers::{Carver, FlashRegions, ScratchSizes};
use euhedral_inference_model::flash::sequence::{Op, OpList};
use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;

/// The rows from which the shared expert's down projection reads the activations padded to a multiple of 256 values:
/// fewer rows take the unpadded weight.
pub const PREFILL_ROWS: u32 = 8;

/// The full resident prefill width qualified for fused weighting and ordered combine.
pub(in crate::flash) const FUSED_WEIGHT_COMBINE_ROWS: u32 = 7_936;

const BF16: u64 = 2;

/// The extents of a layer's MoE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeShape {
    layout: DescriptorLayout,
    geometry: ExpertGeometry,
    shared_inter: u32,
    calibrated: Option<CalibratedExperts>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CalibratedExperts {
    scale_bits: [u32; 2],
    scratch_per_pair: u64,
}

impl MoeShape {
    /// Refuses a shared expert whose width is not a positive multiple of 16, and a layout the router cannot serve: more
    /// than [`ROUTER_MAX_EXPERTS`] experts, more than [`ROUTER_MAX_TOP_K`] picks, or more picks than experts.
    pub fn new(layout: DescriptorLayout, geometry: ExpertGeometry, shared_inter: u32) -> Result<Self, FlashError> {
        let (experts, top_k) = (layout.experts(), layout.top_k());
        if experts > ROUTER_MAX_EXPERTS || top_k > ROUTER_MAX_TOP_K || top_k > experts {
            return Err(FlashError::refused(
                "moe shape",
                format!(
                    "{experts} experts with {top_k} picks per row: the router takes at most {ROUTER_MAX_EXPERTS} experts and {ROUTER_MAX_TOP_K} picks, never more than the experts"
                ),
            ));
        }
        if shared_inter == 0 || !shared_inter.is_multiple_of(16) {
            return Err(FlashError::refused(
                "moe shape",
                format!("the shared expert's width must be a positive multiple of 16, got {shared_inter}"),
            ));
        }
        Ok(Self {
            layout,
            geometry,
            shared_inter,
            calibrated: None,
        })
    }

    /// Selects the calibrated expert route and proves its maximum launch shape.
    pub fn with_calibrated_experts(mut self, scale_bits: [u32; 2]) -> Result<Self, FlashError> {
        let [gate_up, down] = scale_bits.map(f32::from_bits);
        ops::check_calibrated_scales(gate_up, down)?;
        ops::calibrated_expert_scratch_bytes(self.layout.max_pairs(), self.geometry)?;
        self.calibrated = Some(CalibratedExperts {
            scale_bits,
            scratch_per_pair: ops::calibrated_expert_scratch_bytes(1, self.geometry)?,
        });
        Ok(self)
    }

    pub fn has_calibrated_experts(&self) -> bool {
        self.calibrated.is_some()
    }

    pub fn layout(&self) -> &DescriptorLayout {
        &self.layout
    }

    pub fn geometry(&self) -> &ExpertGeometry {
        &self.geometry
    }

    pub fn hidden(&self) -> u32 {
        self.geometry.hidden()
    }

    pub fn shared_inter(&self) -> u32 {
        self.shared_inter
    }

    /// The shared expert's width rounded up to what the padded down projection reads.
    pub fn padded_width(&self) -> u32 {
        self.shared_inter.next_multiple_of(256)
    }
}

/// The weights of a layer's MoE block that stay on the device: the router, the shared expert and its gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeWeights {
    /// The router `[experts][hidden]`, BF16.
    pub router: Weight,
    pub shared_gate: FixedLinear,
    pub shared_up: FixedLinear,
    pub shared_down: FixedLinear,
    /// The shared down projection over inputs padded to [`MoeShape::padded_width`], for blocks of many rows.
    pub shared_down_padded: Option<FixedLinear>,
    /// The shared expert's gate `[1][hidden]`, BF16.
    pub shared_expert_gate: Weight,
}

/// Where a layer's device scratch lies: carved, in this order, from the block scratch of the regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeScratch {
    logits: DevicePtr,
    ids: DevicePtr,
    route_weights: DevicePtr,
    shared_gate: DevicePtr,
    shared_up: DevicePtr,
    shared_act: DevicePtr,
    shared: DevicePtr,
    routed: DevicePtr,
    gate_raw: DevicePtr,
    descriptor: DevicePtr,
    experts: DevicePtr,
    gathered: DevicePtr,
    calibrated: DevicePtr,
}

impl MoeScratch {
    /// The bytes the scratch of `shape` occupies.
    pub fn bytes(shape: &MoeShape) -> u64 {
        Self::carve(DevicePtr::NULL, shape).1
    }

    fn carve(base: DevicePtr, shape: &MoeShape) -> (Self, u64) {
        let layout = &shape.layout;
        let (rows, pairs) = (u64::from(layout.max_rows()), u64::from(layout.max_pairs()));
        let (hidden, inter, padded) = (
            u64::from(shape.hidden()),
            u64::from(shape.shared_inter),
            u64::from(shape.padded_width()),
        );
        let mut carver = Carver::new(base);
        let scratch = Self {
            logits: carver.take(rows * u64::from(layout.experts()) * BF16),
            ids: carver.take(pairs * 4),
            route_weights: carver.take(pairs * BF16),
            shared_gate: carver.take(rows * inter * BF16),
            shared_up: carver.take(rows * inter * BF16),
            shared_act: carver.take(rows * padded * BF16),
            shared: carver.take(rows * hidden * BF16),
            routed: carver.take(rows * hidden * BF16),
            gate_raw: carver.take(rows * BF16),
            descriptor: carver.take(layout.bytes() as u64),
            experts: carver.take(if shape.has_calibrated_experts() {
                pairs * hidden * BF16
            } else {
                shape.geometry.scratch_bytes(layout.max_pairs())
            }),
            gathered: carver.take(shape.calibrated.map_or(0, |_| pairs * hidden * BF16)),
            calibrated: carver.take(shape.calibrated.map_or(0, |route| pairs * route.scratch_per_pair)),
        };
        (scratch, carver.bytes())
    }
}

/// The step a stage is of, for the words of its refusals.
const LAYER: &str = "moe layer";

/// The shared state of one layer's MoE stages: what they run, where, and from which cache they take experts.
pub struct MoeLayer {
    shape: MoeShape,
    weights: MoeWeights,
    scratch: MoeScratch,
    regions: FlashRegions,
    device: Nvfp4Device,
    bank: u32,
    index: u32,
    source: Arc<dyn ExpertSource>,
}

impl Debug for MoeLayer {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter
            .debug_struct("MoeLayer")
            .field("layer", &self.index)
            .field("bank", &self.bank)
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl MoeLayer {
    /// The MoE block of layer `index`, whose routed experts are bank `bank` of `source`. Refuses regions that hold
    /// fewer rows, other streams or less scratch than the block needs.
    pub fn new(
        index: u32,
        bank: u32,
        shape: MoeShape,
        weights: MoeWeights,
        regions: FlashRegions,
        device: Nvfp4Device,
        source: Arc<dyn ExpertSource>,
    ) -> Result<Self, FlashError> {
        let rows = shape.layout.max_rows();
        if regions.capacity_rows() < rows {
            return Err(FlashError::refused(
                LAYER,
                format!(
                    "layer {index} routes up to {rows} rows, the regions hold {}",
                    regions.capacity_rows()
                ),
            ));
        }
        if regions.shape().hidden != shape.hidden() {
            return Err(FlashError::refused(
                LAYER,
                format!(
                    "layer {index} is {} wide, the regions {}",
                    shape.hidden(),
                    regions.shape().hidden
                ),
            ));
        }
        let held = regions.sizes();
        let needed = Self::scratch_sizes(&shape, &weights, &device);
        regions.require(LAYER, regions.shape(), needed).map_err(|error| {
            FlashError::refused(
                LAYER,
                format!(
                    "layer {index}: {error} (the regions hold {} bytes of block scratch, {} of expansion)",
                    held.layer, held.expansion
                ),
            )
        })?;
        let (scratch, _) = MoeScratch::carve(regions.layer_scratch, &shape);
        Ok(Self {
            shape,
            weights,
            scratch,
            regions,
            device,
            bank,
            index,
            source,
        })
    }

    /// The block scratch and expansion scratch a layer of `shape` needs from the regions, for sizing them.
    pub fn scratch_sizes(shape: &MoeShape, weights: &MoeWeights, device: &Nvfp4Device) -> ScratchSizes {
        ScratchSizes {
            hyper: 0,
            layer: MoeScratch::bytes(shape),
            expansion: Self::expansion_bytes(shape, weights, device),
        }
    }

    fn expansion_bytes(shape: &MoeShape, weights: &MoeWeights, device: &Nvfp4Device) -> u64 {
        let (rows, hidden, inter) = (shape.layout.max_rows(), shape.hidden(), shape.shared_inter);
        let expansion = |weight: FixedLinear, k, n| weight.expansion_bytes(device, rows, k, n);
        let padded = weights
            .shared_down_padded
            .map_or(0, |weight| expansion(weight, shape.padded_width(), hidden));
        padded
            .max(expansion(weights.shared_down, inter, hidden))
            .max(expansion(weights.shared_gate, hidden, inter))
            .max(expansion(weights.shared_up, hidden, inter))
    }

    pub fn shape(&self) -> &MoeShape {
        &self.shape
    }

    /// The layer's number, for the words of a failure.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The bank of the expert cache that holds the layer's routed experts.
    pub fn bank(&self) -> u32 {
        self.bank
    }

    pub fn source(&self) -> &Arc<dyn ExpertSource> {
        &self.source
    }

    /// The device address of the block's description.
    pub fn descriptor(&self) -> DevicePtr {
        self.scratch.descriptor
    }

    /// The device addresses the router's results are copied from.
    pub fn router_outputs(&self) -> (DevicePtr, DevicePtr) {
        (self.scratch.ids, self.scratch.route_weights)
    }

    /// The router's linear and the router itself, for `rows` rows of the block input.
    pub fn route_launches(&self, rows: u32, exact: bool) -> Result<[Launch; 2], FlashError> {
        self.route_launches_for_rows(rows, exact, Bf16Rows::Ordinary)
    }

    pub(in crate::flash) fn route_launches_for_rows(
        &self,
        rows: u32,
        exact: bool,
        geometry: Bf16Rows,
    ) -> Result<[Launch; 2], FlashError> {
        let (layout, scratch) = (&self.shape.layout, &self.scratch);
        Ok([
            linear_bf16_for_rows(
                self.regions.mixed,
                self.weights.router.address,
                scratch.logits,
                rows,
                self.shape.hidden(),
                layout.experts(),
                exact,
                geometry,
            )?,
            ops::router(
                scratch.logits,
                scratch.ids,
                scratch.route_weights,
                rows,
                layout.experts(),
                layout.top_k(),
            )?,
        ])
    }

    /// The shared expert and its gate for `rows` rows.
    pub fn shared_ops(&self, rows: u32, exact: bool) -> Result<OpList<'static>, FlashError> {
        self.shared_ops_for_rows(rows, exact, Bf16Rows::Ordinary)
    }

    pub(in crate::flash) fn shared_ops_for_rows(
        &self,
        rows: u32,
        exact: bool,
        geometry: Bf16Rows,
    ) -> Result<OpList<'static>, FlashError> {
        let (shape, weights, scratch) = (&self.shape, &self.weights, &self.scratch);
        let (hidden, inter) = (shape.hidden(), shape.shared_inter);
        let (input, expansion) = (self.regions.mixed, self.regions.expansion_scratch());
        let mut list: OpList<'static> = smallvec![
            weights.shared_gate.project_for_rows(
                &self.device,
                input,
                scratch.shared_gate,
                rows,
                hidden,
                inter,
                expansion,
                exact,
                geometry,
            )?,
            weights.shared_up.project_for_rows(
                &self.device,
                input,
                scratch.shared_up,
                rows,
                hidden,
                inter,
                expansion,
                exact,
                geometry,
            )?,
        ];
        match weights.shared_down_padded.filter(|_| rows > PREFILL_ROWS) {
            Some(padded) => {
                let width = shape.padded_width();
                list.push(Op::Launch(ops::swiglu_padded(
                    scratch.shared_gate,
                    scratch.shared_up,
                    scratch.shared_act,
                    rows,
                    inter,
                    width,
                )?));
                list.push(padded.project_for_rows(
                    &self.device,
                    scratch.shared_act,
                    scratch.shared,
                    rows,
                    width,
                    hidden,
                    expansion,
                    exact,
                    geometry,
                )?);
            }
            None => {
                list.push(Op::Launch(ops::swiglu(
                    scratch.shared_gate,
                    scratch.shared_up,
                    scratch.shared_act,
                    rows * inter,
                )?));
                list.push(weights.shared_down.project_for_rows(
                    &self.device,
                    scratch.shared_act,
                    scratch.shared,
                    rows,
                    inter,
                    hidden,
                    expansion,
                    exact,
                    geometry,
                )?);
            }
        }
        list.push(Op::Launch(linear_bf16_for_rows(
            input,
            weights.shared_expert_gate.address,
            scratch.gate_raw,
            rows,
            hidden,
            1,
            exact,
            geometry,
        )?));
        Ok(list)
    }

    /// The device address of the `index`-th slot of the description, where the expert's record address is written.
    pub fn slot_address(&self, index: u32) -> DevicePtr {
        self.scratch
            .descriptor
            .offset(self.shape.layout.slot_offset(index) as u64)
    }

    /// The expert launches of an expert that has `item_count` work items from `first_item`, in a block of `pairs`
    /// pairs: the gate and up projections with their activation, then the down projection.
    pub fn expert_launches(&self, first_item: u32, item_count: u32, pairs: u32) -> Result<[Launch; 2], FlashError> {
        let (layout, scratch) = (&self.shape.layout, &self.scratch);
        let description = |offset: usize| scratch.descriptor.offset(offset as u64);
        let items = ExpertItems {
            slots: description(layout.slots_offset()),
            items: description(layout.items_offset() + 16 * first_item as usize),
            item_count,
            pairs: description(layout.pairs_offset()),
        };
        let geometry = &self.shape.geometry;
        let act = scratch.experts;
        let weighted = act.offset(geometry.weighted_offset(pairs));
        Ok([
            ops::expert_gate_up(geometry, &items, self.regions.mixed, act)?,
            ops::expert_down(geometry, &items, act, weighted)?,
        ])
    }

    /// The indexed graph owns the gathered region until its last expert retires.
    pub(super) fn pack_mixed(&self, rows: u32) -> Result<Launch, FlashError> {
        let Some(calibrated) = self.shape.calibrated else {
            return Err(FlashError::refused(LAYER, "this layer has no calibrated expert route"));
        };
        let geometry = self.shape.geometry;
        let layout = self.shape.layout;
        if rows > layout.max_rows() {
            return Err(FlashError::refused(
                LAYER,
                format!("packing {rows} rows exceeds capacity {}", layout.max_rows()),
            ));
        }
        let capacity = u64::from(layout.max_pairs()) * u64::from(geometry.hidden()) * BF16;
        ops::pack_mixed(
            self.regions.mixed,
            self.scratch.gathered,
            capacity,
            rows,
            geometry,
            f32::from_bits(calibrated.scale_bits[0]),
        )
    }

    /// Plans a contiguous expert span using only its own rows in shared device scratch.
    pub fn calibrated_launches(
        &self,
        record: DevicePtr,
        first_pair: u32,
        rows: u32,
        pairs: u32,
        exact: bool,
    ) -> Result<[Launch; 6], FlashError> {
        let (pair_rows, span) = self.calibrated_span(record, first_pair, rows, pairs, exact)?;
        let geometry = span.geometry;
        let gathered = self
            .scratch
            .gathered
            .offset(u64::from(first_pair) * BF16 * u64::from(geometry.hidden()));
        let [pack_gate, gate_up, pack_down, down] = span.contiguous(gathered)?;
        Ok([
            ops::expert_gather(pair_rows, self.regions.mixed, gathered, rows, geometry)?,
            pack_gate,
            gate_up,
            pack_down,
            down,
            ops::expert_weight(pair_rows, span.output, rows, geometry)?,
        ])
    }

    pub(super) fn indexed_launches(
        &self,
        record: DevicePtr,
        first_pair: u32,
        rows: u32,
        pairs: u32,
        source_rows: u32,
        exact: bool,
    ) -> Result<[Launch; 3], FlashError> {
        let layout = self.shape.layout;
        if source_rows > layout.max_rows() || pairs > source_rows * layout.top_k() {
            return Err(FlashError::refused(
                LAYER,
                format!(
                    "{pairs} pairs for {source_rows} rows exceed {} rows with {} picks each",
                    layout.max_rows(),
                    layout.top_k()
                ),
            ));
        }
        let (pair_rows, span) = self.calibrated_span(record, first_pair, rows, pairs, exact)?;
        span.indexed(self.scratch.gathered, pair_rows, source_rows)
    }

    fn calibrated_span(
        &self,
        record: DevicePtr,
        first_pair: u32,
        rows: u32,
        pairs: u32,
        exact: bool,
    ) -> Result<(DevicePtr, ops::CalibratedExpert), FlashError> {
        let Some(calibrated) = self.shape.calibrated else {
            return Err(FlashError::refused(LAYER, "this layer has no calibrated expert route"));
        };
        let geometry = self.shape.geometry;
        if rows == 0
            || pairs > self.shape.layout.max_pairs()
            || first_pair.checked_add(rows).is_none_or(|end| end > pairs)
        {
            return Err(FlashError::refused(
                LAYER,
                format!(
                    "span of {rows} rows at pair {first_pair} exceeds the block's {pairs} pairs (capacity {})",
                    self.shape.layout.max_pairs()
                ),
            ));
        }
        if record.is_null()
            || record
                .get()
                .checked_add(geometry.gate_up_offset().max(geometry.down_offset()))
                .is_none()
        {
            return Err(FlashError::refused(
                LAYER,
                format!("invalid expert record address {:#x}", record.get()),
            ));
        }
        let first = u64::from(first_pair);
        let pair_rows = self
            .scratch
            .descriptor
            .offset(self.shape.layout.pairs_offset() as u64 + 8 * first);
        let row_bytes = BF16 * u64::from(geometry.hidden());
        Ok((
            pair_rows,
            ops::CalibratedExpert {
                gate_up: record.offset(geometry.gate_up_offset()),
                down: record.offset(geometry.down_offset()),
                scratch: self.scratch.calibrated.offset(first * calibrated.scratch_per_pair),
                output: self.scratch.experts.offset(first * row_bytes),
                rows,
                geometry,
                scales: calibrated.scale_bits.map(f32::from_bits),
                allow_mma: self.device.supports_native() && !exact,
            },
        ))
    }

    pub(super) fn grouped_calibrated_launches(
        &self,
        records: &[DevicePtr],
        first_pair: u32,
        pairs: u32,
    ) -> Result<[Launch; 6], FlashError> {
        let Some(calibrated) = self.shape.calibrated else {
            return Err(FlashError::refused(LAYER, "this layer has no calibrated expert route"));
        };
        if pairs > self.shape.layout.max_pairs()
            || first_pair
                .checked_add(records.len() as u32)
                .is_none_or(|end| end > pairs)
        {
            return Err(FlashError::refused(LAYER, "group exceeds the block's pair span"));
        }
        let first = u64::from(first_pair);
        let geometry = self.shape.geometry;
        let row_bytes = BF16 * u64::from(geometry.hidden());
        ops::grouped_calibrated_experts(
            ops::GroupedExpertBuffers {
                pairs: self
                    .scratch
                    .descriptor
                    .offset(self.shape.layout.pairs_offset() as u64 + 8 * first),
                input: self.regions.mixed,
                gathered: self.scratch.gathered.offset(first * row_bytes),
                scratch: self.scratch.calibrated.offset(first * calibrated.scratch_per_pair),
                output: self.scratch.experts.offset(first * row_bytes),
            },
            records,
            geometry,
            calibrated.scale_bits.map(f32::from_bits),
        )
    }

    /// Applies the compact pair weights after the indexed experts have submitted their down projections.
    pub(super) fn indexed_finish_ops(&self, rows: u32, pairs: u32) -> Result<OpList<'static>, FlashError> {
        let (layout, scratch, geometry) = (&self.shape.layout, &self.scratch, self.shape.geometry);
        if !self.shape.has_calibrated_experts()
            || rows == 0
            || rows > layout.max_rows()
            || pairs > rows * layout.top_k()
        {
            return Err(FlashError::refused(LAYER, "invalid indexed weight extent"));
        }
        let mut list = self.finish_ops(rows, pairs)?;
        if pairs != 0 {
            let pair_rows = scratch.descriptor.offset(layout.pairs_offset() as u64);
            let weight = ops::expert_weight(pair_rows, scratch.experts, pairs, geometry)?;
            list.insert(0, Op::Launch(weight));
        }
        Ok(list)
    }

    /// The ordered sum of the block's experts' outputs, combined with the shared expert's gated output into the block's
    /// output. A block that kept no pair has no expert output: the sum is zero.
    pub fn finish_ops(&self, rows: u32, pairs: u32) -> Result<OpList<'static>, FlashError> {
        let (layout, scratch, geometry) = (&self.shape.layout, &self.scratch, &self.shape.geometry);
        let hidden = self.shape.hidden();
        let mut list: OpList<'static> = OpList::new();
        if pairs > 0 {
            let description = |offset: usize| scratch.descriptor.offset(offset as u64);
            list.push(Op::Launch(ops::expert_combine(
                geometry,
                if self.shape.has_calibrated_experts() {
                    scratch.experts
                } else {
                    scratch.experts.offset(geometry.weighted_offset(pairs))
                },
                description(layout.row_offsets_offset()),
                description(layout.row_pairs_offset()),
                scratch.routed,
                rows,
            )?));
        } else {
            list.push(Op::Zero {
                address: scratch.routed,
                bytes: u64::from(rows) * u64::from(hidden) * BF16,
            });
        }
        list.push(Op::Launch(ops::moe_finish(
            scratch.routed,
            scratch.shared,
            scratch.gate_raw,
            self.regions.block_output,
            rows,
            hidden,
        )?));
        Ok(list)
    }

    /// The rows a layer of this shape routes at most.
    pub fn max_rows(&self) -> u32 {
        self.shape.layout.max_rows()
    }
}

#[cfg(test)]
mod tests;

impl MoeLayer {
    pub(super) fn static_ops(&self, route: BankView) -> Result<OpList<'static>, FlashError> {
        use crate::flash::static_bank::{ADDRESS_BYTES, EXPERTS, LAYERS, RECORD_BYTES, RECORDS, UPLOAD_BYTES};
        use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel as K;
        use euhedral_inference_cuda::shapes::KernelArguments as Args;
        let Some(c) = self.shape.calibrated else {
            return Err(FlashError::refused(LAYER, "static calibration unavailable"));
        };
        let g = self.shape.geometry;
        let l = self.shape.layout;
        if g.hidden() != 2048
            || g.inter() != 512
            || g.gate_up_offset() != 0
            || g.down_offset() != 1179904
            || l.bytes() != 304
            || l.max_pairs() != 8
            || l.top_k() != 8
            || l.experts() != 256
            || c.scratch_per_pair != 2176
            || self.index() as usize >= LAYERS
        {
            return Err(FlashError::refused(LAYER, "unsupported static geometry"));
        }
        let s = &self.scratch;
        let (ids, weights) = self.router_outputs();
        let slot = s.descriptor;
        let pairs = slot.offset(l.pairs_offset() as u64);
        let status = route.table.offset(UPLOAD_BYTES as u64 + 4 * u64::from(self.index()));
        let [gate, down] = c.scale_bits.map(f32::from_bits);
        let build = K::CheckedRoute.launch(
            [1, 1, 1],
            [32, 1, 1],
            Args::new()
                .pointer(ids)
                .pointer(weights)
                .pointer(route.table.offset(u64::from(self.index()) * EXPERTS as u64 * 8))
                .pointer(route.table.offset(ADDRESS_BYTES as u64))
                .int64(route.arena)
                .int64(RECORDS as u64 * RECORD_BYTES)
                .int32(self.index())
                .int32(u32::from(self.index() == 0))
                .pointer(slot)
                .pointer(status),
        );
        let scratch = s.calibrated;
        let act = scratch.offset(1152);
        let pack = |src, stride, k, scale| {
            K::GroupedCalibratedQuantize.launch(
                [8, 1, 1],
                [128, 1, 1],
                Args::new()
                    .pointer(src)
                    .pointer(scratch)
                    .int32(stride)
                    .int32(2176)
                    .int32(k)
                    .float32(scale),
            )
        };
        let project = |op: K, dest, columns, scale| {
            op.launch(
                [columns, 8, 1],
                [128, 1, 1],
                Args::new()
                    .pointer(scratch)
                    .pointer(dest)
                    .float32(scale)
                    .pointer(slot)
                    .pointer(status),
            )
        };
        Ok(smallvec![
            Op::Launch(build),
            Op::Launch(ops::expert_gather(pairs, self.regions.mixed, s.gathered, 8, g)?),
            Op::Launch(pack(s.gathered, 2048, 2048, gate)),
            Op::Launch(project(K::IndirectGateUp, act, 128, gate)),
            Op::Launch(pack(act, 1088, 512, down)),
            Op::Launch(project(K::IndirectDown, s.experts, 512, down)),
            Op::Launch(ops::expert_weight(pairs, s.experts, 8, g)?),
        ])
    }
}

impl MoeLayer {
    /// Validates resident addresses before either projection, then weights and combines the compact pairs once.
    pub(super) fn bank_ops(
        &self,
        bank: BankView,
        plan: &super::block::BlockPlan,
        rows: u32,
        fused_weight_combine: bool,
    ) -> Result<OpList<'static>, FlashError> {
        use crate::flash::static_bank::{
            ADDRESS_BYTES, EXPERTS, LAYERS, RECORD_BYTES, RECORDS, STATUS_BYTES, UPLOAD_BYTES,
        };
        use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel as K;
        use euhedral_inference_cuda::shapes::KernelArguments as Args;

        let Some(calibrated) = self.shape.calibrated else {
            return Err(FlashError::refused(LAYER, "no calibrated layout"));
        };
        let geometry = self.shape.geometry;
        let layout = self.shape.layout;
        let scratch = &self.scratch;
        let pairs = plan.pairs();
        let (mma, short) = super::bank::split(plan);
        let total = mma + short;
        if !self.device.supports_native()
            || geometry.hidden() != 2048
            || geometry.inter() != 512
            || geometry.gate_up_offset() != 0
            || geometry.down_offset() != 1179904
            || self.index() as usize >= LAYERS
            || layout.experts() != 256
            || layout.top_k() != 8
            || layout.items_offset() < STATUS_BYTES
            || rows <= MIDDLE_BUCKET
            || rows != plan.rows()
            || rows > layout.max_rows()
            || u64::from(layout.max_rows()) > MAX_INDEXED_PREFILL_CHUNK_TOKENS
            || pairs > rows * 8
            || total as usize > (layout.pairs_offset() - layout.items_offset()) / 16
            || (pairs == 0) != (total == 0)
            || calibrated.scratch_per_pair != 2176
            || bank.arena == 0
            || !bank.arena.is_multiple_of(256)
            || bank.arena.checked_add(RECORD_BYTES * RECORDS as u64).is_none()
            || bank
                .table
                .get()
                .checked_add((UPLOAD_BYTES + STATUS_BYTES) as u64)
                .is_none()
            || [
                scratch.calibrated,
                scratch.gathered,
                scratch.experts,
                scratch.descriptor,
                bank.table,
            ]
            .iter()
            .any(|p| p.is_null() || !p.get().is_multiple_of(16))
        {
            return Err(FlashError::refused(
                LAYER,
                format!(
                    "incompatible resident expert bank at layer {} with {rows} rows, {} planned, {} maximum, {pairs} pairs and {total} tiles",
                    self.index(),
                    plan.rows(),
                    layout.max_rows()
                ),
            ));
        }
        let addresses = bank.table.offset(u64::from(self.index()) * EXPERTS as u64 * 8);
        let status = bank.table.offset(UPLOAD_BYTES as u64 + 4 * u64::from(self.index()));
        let tiles = scratch.descriptor.offset(layout.items_offset() as u64);
        let pair_rows = scratch.descriptor.offset(layout.pairs_offset() as u64);
        let [gate, down] = calibrated.scale_bits.map(f32::from_bits);
        let mut list = OpList::new();
        list.push(Op::Launch(
            K::BankCheck.launch(
                [1, 1, 1],
                [256, 1, 1],
                Args::new()
                    .pointer(addresses)
                    .pointer(bank.table.offset(ADDRESS_BYTES as u64))
                    .int64(bank.arena)
                    .int32(self.index())
                    .pointer(tiles)
                    .int32(mma)
                    .int32(total)
                    .int32(pairs)
                    .pointer(status),
            ),
        ));
        let finish = if fused_weight_combine && rows == FUSED_WEIGHT_COMBINE_ROWS && pairs == 8 * rows && mma != 0 {
            let mut finish = self.finish_ops(rows, pairs)?;
            // The down stages still target the untouched raw pair rows. Replace only
            // the original ordered combine; the shared-gated MoeFinish stays last.
            finish[0] = Op::Launch(ops::fused_weight_combine(
                &geometry,
                scratch.experts,
                pair_rows,
                scratch.descriptor.offset(layout.row_offsets_offset() as u64),
                scratch.descriptor.offset(layout.row_pairs_offset() as u64),
                scratch.routed,
                rows,
            )?);
            finish
        } else {
            self.indexed_finish_ops(rows, pairs)?
        };
        if pairs == 0 {
            list.extend(finish);
            return Ok(list);
        }
        let project = |kernel: K, scale: f32, n: u32, tensor: bool| {
            let (width, count, depth, start) = if tensor { (32, mma, 1, 0) } else { (4, short, 8, mma) };
            Op::Launch(
                kernel.launch(
                    [n / width, count, depth],
                    [128, 1, 1],
                    Args::new()
                        .pointer(scratch.gathered)
                        .pointer(scratch.calibrated)
                        .pointer(addresses)
                        .pointer(tiles.offset(16 * u64::from(start)))
                        .pointer(scratch.experts)
                        .pointer(pair_rows)
                        .int32(rows)
                        .float32(scale)
                        .pointer(status),
                ),
            )
        };
        if mma != 0 {
            list.push(project(K::BankGateMma, gate, 512, true));
        }
        if short != 0 {
            list.push(project(K::BankGateScalar, gate, 512, false));
        }
        list.push(Op::Launch(
            K::BankPackDown.launch(
                [16, total, 1],
                [128, 1, 1],
                Args::new()
                    .pointer(scratch.calibrated)
                    .pointer(tiles)
                    .float32(down)
                    .pointer(status),
            ),
        ));
        if mma != 0 {
            list.push(project(K::BankDownMma, down, 2048, true));
        }
        if short != 0 {
            list.push(project(K::BankDownScalar, down, 2048, false));
        }
        list.extend(finish);
        Ok(list)
    }
}

impl MoeLayer {
    pub(super) fn compact_prefill_ops(
        &self,
        native: BankView,
        compact: &crate::flash::compact_route::Bank,
        plan: &super::block::BlockPlan,
        rows: u32,
        kernels: &mut dyn euhedral_inference_cuda::KernelOps,
    ) -> Result<(), FlashError> {
        if rows == 0
            || rows > crate::flash::compact_route::MAX_PREFILL_ROWS
            || rows != plan.rows()
            || rows > self.shape.layout.max_rows()
            || !self.device.supports_native()
        {
            return Err(FlashError::refused(LAYER, "compact prefill scope changed"));
        }
        let waves = super::compact_waves::plan(rows, plan.active(), plan.pairs(), |i| {
            let key = plan.expert(i)?;
            let (first, rows) = plan.expert_pairs(i)?;
            Some((key, first, rows))
        })
        .map_err(|error| FlashError::refused(LAYER, error))?;
        let Some(calibrated) = self.shape.calibrated else {
            return Err(FlashError::refused(LAYER, "missing compact prefill calibration"));
        };
        let scratch = &self.scratch;
        let layout = self.shape.layout;
        let [gate, down] = calibrated.scale_bits;
        let route = crate::flash::compact_route::PrefillRoute {
            tiles: scratch.descriptor.offset(layout.items_offset() as u64),
            pairs: scratch.descriptor.offset(layout.pairs_offset() as u64),
            packed: scratch.gathered,
            scratch: scratch.calibrated,
            output: scratch.experts,
            terminal: native
                .table
                .offset(crate::flash::static_bank::UPLOAD_BYTES as u64 + 4 * u64::from(self.index())),
            layer: self.index(),
            rows,
            pair_count: plan.pairs(),
            gate,
            down,
        };
        let finish = self.indexed_finish_ops(rows, plan.pairs())?;
        let refuse = |error: euhedral_inference_cuda::CudaError| FlashError::refused(LAYER, error.to_string());
        for (index, wave) in waves.as_slice().iter().copied().enumerate() {
            compact.wave(kernels, route, wave, index == 0).map_err(refuse)?;
        }
        compact.guard_output(kernels, route).map_err(refuse)?;
        euhedral_inference_model::flash::sequence::queue_all(&finish, kernels).map_err(refuse)?;
        Ok(())
    }
    pub(super) fn compact_static_ops(
        &self,
        route: BankView,
        compact: &crate::flash::compact_route::Bank,
        kernels: &mut dyn euhedral_inference_cuda::KernelOps,
    ) -> Result<(), FlashError> {
        let ordinary = self.static_ops(route)?;
        let [_, gather, pack_gate, _, pack_down, _, weight] = ordinary.as_slice() else {
            return Err(FlashError::refused(LAYER, "stock singleton stage shape changed"));
        };
        let Some(calibrated) = self.shape.calibrated else {
            return Err(FlashError::refused(LAYER, "missing compact calibration"));
        };
        let (ids, weights) = self.router_outputs();
        let scratch = &self.scratch;
        let terminal = route
            .table
            .offset(crate::flash::static_bank::UPLOAD_BYTES as u64 + 4 * u64::from(self.index()));
        let [gate, down] = calibrated.scale_bits;
        let refused = |error: euhedral_inference_cuda::CudaError| FlashError::refused(LAYER, error.to_string());
        compact
            .prepare(
                kernels,
                crate::flash::compact_route::DecodeRoute {
                    layer: self.index(),
                    ids,
                    weights,
                    desc: scratch.descriptor,
                    terminal,
                },
            )
            .map_err(refused)?;
        gather.queue(kernels).map_err(refused)?;
        pack_gate.queue(kernels).map_err(refused)?;
        compact
            .project(kernels, true, scratch.calibrated, scratch.calibrated.offset(1152), gate)
            .map_err(refused)?;
        pack_down.queue(kernels).map_err(refused)?;
        compact
            .project(kernels, false, scratch.calibrated, scratch.experts, down)
            .map_err(refused)?;
        weight.queue(kernels).map_err(refused)?;
        Ok(())
    }
}
