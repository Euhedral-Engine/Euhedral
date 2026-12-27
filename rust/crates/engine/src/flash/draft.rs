//! Admission of a single Qwen4 BF16 draft sequence and its typed weight bindings.

use std::collections::HashMap;
use std::mem::size_of;

use euhedral_inference_cuda::{DeviceBuffer, DevicePtr};
use euhedral_inference_edrl::{
    ComponentGroup, ExpectedInventory, ExpertBank, FlashConfig, FlashTensor, TensorDataType, WeightFormat, WeightLayout,
};
use euhedral_inference_model::flash::buffers::{ALIGNMENT, Carver, Weight};
use euhedral_inference_model::flash::qsa_state::QsaState;
use euhedral_inference_model::flash_config::FlashModelConfig;
use euhedral_inference_model::residency::consumers::{Consumer, ConsumerBytes};
use euhedral_inference_model::residency::flash::{FlashMode, FlashPlan, FlashPlanInputs, StorageClass, plan_flash};
use euhedral_inference_model::residency::layout::{pages_for, plane_page_bytes};
use euhedral_inference_model::residency::placement::{ARENA_ALIGNMENT, Placement, PlacementSource, Tier};
use euhedral_inference_settings::{KvFormat, MemorySettings};

use super::FlashError;
use super::assembly::sequence_spec;
use super::hyper::{HyperShape, HyperWeights};
use super::load::{FixedLinear, FixedWeights};
use super::prefix::Checkpoint;
use super::qsa::{DEFAULT_SCORE_BYTES, QsaShape, QsaWeights};
use super::startup::FlashModel;
use crate::stages::sampling::KEY_BYTES;

const OP: &str = "Qwen4 draft admission";
pub const MAX_DRAFT_KEYS: u32 = 2048;
pub const DRAFT_PREFILL_ROWS: u32 = 512;
const VERIFIER_ROWS: usize = 2;

fn reject(message: impl Into<String>) -> FlashError {
    FlashError::refused(OP, message.into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftDeviceBytes {
    pub weights: u64,
    /// Separate BF16 K/V planes and their page tables.
    pub causal_kv: u64,
    pub indexer: u64,
    pub retained_prefix: u64,
    /// An additional two-row verifier key buffer and one draft key.
    pub selection_keys: u64,
    pub score_rows: u64,
    pub launch_scratch: u64,
}

impl DraftDeviceBytes {
    pub fn total(self) -> u64 {
        self.weights
            + self.causal_kv
            + self.indexer
            + self.retained_prefix
            + self.selection_keys
            + self.score_rows
            + self.launch_scratch
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftRequirements {
    horizon: u32,
    prefill_rows: u32,
    device: DraftDeviceBytes,
    /// Readback keys only. The target plan already owns its ordinary selection.
    host_readback: u64,
    weights: Vec<Placement>,
    target_shape: FlashModelConfig,
    experts: u32,
    intermediate: u32,
    hidden: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftAdmission {
    target: FlashPlan,
    draft: DraftRequirements,
}

impl DraftAdmission {
    pub fn target(&self) -> &FlashPlan {
        &self.target
    }

    pub fn draft(&self) -> &DraftRequirements {
        &self.draft
    }

    pub fn device_bytes(&self) -> u64 {
        self.target.device.planned() + self.draft.device.total()
    }

    /// Binds the installed target and the separately uploaded draft arena for a future device step.
    pub fn bind<'a>(
        &self,
        arena: &'a DeviceBuffer,
        target: &'a FlashModel,
    ) -> Result<BoundDraftWeights<'a>, FlashError> {
        if target.plan != self.target
            || target.dimensions != self.draft.target_shape
            || self.draft.weights.iter().any(|weight| {
                target
                    .artifact
                    .tables()
                    .tensor(&weight.name)
                    .is_none_or(|tensor| tensor.offset != weight.file_offset || tensor.bytes != weight.bytes)
            })
        {
            return Err(reject(
                "draft binding needs the artifact and target placement admitted by this plan",
            ));
        }
        let weights = self
            .draft
            .bind_addresses(arena.ptr(), arena.bytes() as u64, &target.weights)?;
        Ok(BoundDraftWeights {
            weights,
            _arena: arena,
            _target: target,
        })
    }

    /// Includes the draft's independent arena and state charges with the target's existing consumers.
    pub fn consumers(&self) -> Vec<ConsumerBytes> {
        let draft = self.draft.device;
        let mut consumers = self.target.consumers();
        for item in &mut consumers {
            item.bytes += match (item.consumer, item.host) {
                (Consumer::Weights, false) => draft.weights,
                (Consumer::Cache, false) => draft.causal_kv + draft.indexer + draft.retained_prefix,
                (Consumer::Scratch, false) => draft.selection_keys + draft.score_rows + draft.launch_scratch,
                (Consumer::HostWeights, true) => self.draft.host_readback,
                _ => 0,
            };
        }
        consumers
    }
}

impl DraftRequirements {
    pub fn horizon(&self) -> u32 {
        self.horizon
    }

    pub fn prefill_rows(&self) -> u32 {
        self.prefill_rows
    }

    pub fn device(&self) -> DraftDeviceBytes {
        self.device
    }

    pub fn host_readback(&self) -> u64 {
        self.host_readback
    }

    pub fn placements(&self) -> &[Placement] {
        &self.weights
    }

    /// Dimensions and file ranges of an explicit draft request. This does not place or upload any weights.
    pub fn new(config: &FlashConfig, tensors: &[FlashTensor], horizon: u32) -> Result<Self, FlashError> {
        if !config.qwen4_moe.as_ref().is_some_and(|storage| storage.draft_bf16) {
            return Err(reject("the artifact has no imported Qwen4 BF16 draft"));
        }
        if !(2..=MAX_DRAFT_KEYS.min(config.qsa.indexer_budget)).contains(&horizon) {
            return Err(reject(format!(
                "draft horizon {horizon} lies outside the supported causal range of 2 to {} keys",
                MAX_DRAFT_KEYS.min(config.qsa.indexer_budget)
            )));
        }

        let inventory = ExpectedInventory::from_config(config).map_err(|error| reject(error.to_string()))?;
        let target_shape = FlashModelConfig::from_flash(config).map_err(|error| reject(error.to_string()))?;
        let mut expected = inventory
            .tensors()
            .iter()
            .filter(|(_, object)| object.group == ComponentGroup::Mtp)
            .collect::<HashMap<_, _>>();
        let mut placements = Vec::with_capacity(expected.len());
        let mut weight_bytes = 0u64;
        for tensor in tensors
            .iter()
            .filter(|tensor| tensor.group == ComponentGroup::Mtp || tensor.name.starts_with("mtp/"))
        {
            let Some(want) = expected.remove(&tensor.name) else {
                return Err(reject(format!("unexpected or duplicate draft weight {}", tensor.name)));
            };
            let bytes = want
                .shape
                .iter()
                .try_fold(2u64, |bytes, dimension| bytes.checked_mul(*dimension));
            if (tensor.group, tensor.dtype, tensor.format, tensor.layout)
                != (
                    ComponentGroup::Mtp,
                    TensorDataType::Bf16,
                    WeightFormat::Bf16,
                    WeightLayout::ContiguousLeV1,
                )
                || tensor.shape != want.shape
                || Some(tensor.bytes) != bytes
                || tensor.offset.checked_add(tensor.bytes).is_none()
            {
                return Err(reject(format!("invalid fixed BF16 draft weight {}", tensor.name)));
            }
            placements.push(Placement {
                name: tensor.name.clone(),
                source: PlacementSource::Object,
                shape: tensor.shape.clone(),
                dtype: tensor.dtype,
                format: tensor.format,
                layout: tensor.layout,
                file_offset: tensor.offset,
                bytes: tensor.bytes,
                offset: weight_bytes,
                tier: Tier::Device,
            });
            weight_bytes = weight_bytes
                .checked_add(tensor.bytes)
                .and_then(|bytes| bytes.checked_next_multiple_of(ARENA_ALIGNMENT))
                .ok_or_else(|| reject("draft weight arena size overflows"))?;
        }
        if let Some(name) = expected.keys().min() {
            return Err(reject(format!("missing draft weight {name}")));
        }

        let rows = horizon.min(DRAFT_PREFILL_ROWS);
        let mut draft_attention = config.attention.clone();
        draft_attention.rope_theta = config.mtp.rope_theta;
        let qsa = QsaShape::new(
            config.text.hidden_size,
            &draft_attention,
            &config.qsa,
            config.text.rms_norm_epsilon,
            horizon,
            DEFAULT_SCORE_BYTES,
        )?;
        let hyper = HyperShape::new(
            config.hyper_connection.count,
            config.text.hidden_size,
            config.hyper_connection.lowrank,
            config.text.rms_norm_epsilon as f32,
        )?;
        let pages = pages_for(u64::from(horizon));
        let kv_width = u64::from(config.attention.num_kv_heads) * u64::from(config.attention.head_dim);
        let mut kv = Carver::new(DevicePtr::NULL);
        kv.take(2 * pages * plane_page_bytes(kv_width, KvFormat::Bf16));
        kv.take(pages * size_of::<u64>() as u64);
        kv.take(pages * size_of::<u64>() as u64);

        let r = u64::from(rows);
        let hidden = u64::from(config.text.hidden_size);
        let width = hidden * u64::from(config.hyper_connection.count);
        let intermediate = u64::from(
            config
                .moe
                .intermediate_size
                .max(config.moe.shared_expert_intermediate_size),
        );
        let pairs = r * u64::from(config.moe.experts_per_token);
        if pairs > u64::from(u32::MAX) {
            return Err(reject("draft expert row count exceeds the launch range"));
        }
        let routed = pairs
            .checked_mul((2 * hidden + 3 * intermediate) * 2)
            .ok_or_else(|| reject("draft expert launch scratch overflows"))?;
        let scratch = [
            r * 2 * size_of::<u32>() as u64, // shifted IDs and positions
            3 * r * width * 2,               // captured HC, normalized HC, and live streams
            5 * r * hidden * 2,              // shared embedding, fusion, mixed and residual rows
            hyper.scratch_bytes(rows),
            qsa.scratch_bytes(rows),
            r * u64::from(config.attention.num_heads) * u64::from(horizon) * 4, // causal FP32 scores
            r * u64::from(config.moe.num_experts) * 4,                          // router logits
            pairs * 2 * size_of::<u32>() as u64,                                // routed IDs and routing weights
            routed,                              // routed input, gate/up, activation and output
            r * (hidden + 3 * intermediate) * 2, // shared expert intermediates and output
        ]
        .into_iter()
        .try_fold(0u64, |used, bytes| {
            used.checked_add(bytes)?.checked_next_multiple_of(ALIGNMENT)
        })
        .ok_or_else(|| reject("draft launch scratch overflows"))?;

        let keys = (VERIFIER_ROWS + 1) * KEY_BYTES;
        let device = DraftDeviceBytes {
            weights: weight_bytes,
            causal_kv: kv.bytes(),
            indexer: QsaState::bytes(horizon),
            retained_prefix: Checkpoint::bytes(
                &sequence_spec(config, config.text.max_position_embeddings)?,
                config.gdn.num_value_heads,
            ),
            selection_keys: keys as u64,
            score_rows: VERIFIER_ROWS as u64 * u64::from(config.text.vocab_size) * 2,
            launch_scratch: scratch,
        };
        [
            device.weights,
            device.causal_kv,
            device.indexer,
            device.retained_prefix,
            device.selection_keys,
            device.score_rows,
            device.launch_scratch,
        ]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or_else(|| reject("draft device reservation overflows"))?;
        Ok(Self {
            horizon,
            prefill_rows: rows,
            device,
            host_readback: keys as u64,
            weights: placements,
            target_shape,
            experts: config.moe.num_experts,
            intermediate: config.moe.intermediate_size,
            hidden: config.text.hidden_size,
        })
    }

    /// The combined device cap preserving the given target cache slots, arenas, and reserve.
    pub fn required_device_capacity(&self, target: &FlashPlan) -> Result<u64, FlashError> {
        if target.mode != FlashMode::TEXT || target.kv_format != KvFormat::Fp8 {
            return Err(reject("Qwen4 draft requires a TEXT target with FP8 KV"));
        }
        if self.horizon as usize > target.max_context_tokens || target.prefill_chunk_tokens < 2 {
            return Err(reject(
                "the draft horizon or the verifier's two rows do not fit the TEXT target",
            ));
        }
        for weight in &self.weights {
            if !target.objects.iter().any(|object| {
                object.name == weight.name && object.bytes == weight.bytes && object.storage == StorageClass::Deferred
            }) {
                return Err(reject(format!(
                    "target must leave {} deferred for the separate draft arena",
                    weight.name
                )));
            }
        }
        for name in ["text/token_embedding", "text/output_head"] {
            if !target.objects.iter().any(|object| {
                object.name == name && matches!(object.storage, StorageClass::DeviceResident | StorageClass::HostMapped)
            }) {
                return Err(reject(format!("draft needs a directly bound target weight {name}")));
            }
        }
        target
            .device
            .planned()
            .checked_add(self.device.total())
            .ok_or_else(|| reject("combined device capacity overflows"))
    }

    /// Admits a draft beside a preplanned target without changing its slot count or width.
    pub fn admit(self, target: FlashPlan, device_cap: u64, pinned_headroom: u64) -> Result<DraftAdmission, FlashError> {
        let required = self.required_device_capacity(&target)?;
        if required > device_cap || self.host_readback > pinned_headroom {
            return Err(reject(format!(
                "draft and target require {required} device bytes and {} extra pinned bytes; budgets are {device_cap} and {pinned_headroom}",
                self.host_readback
            )));
        }
        Ok(DraftAdmission { target, draft: self })
    }

    /// Plans the ordinary target with the cap that remains after reserving the draft.
    pub fn plan_with_target(
        self,
        tensors: &[FlashTensor],
        banks: &[ExpertBank],
        memory: &MemorySettings,
        mut inputs: FlashPlanInputs,
    ) -> Result<DraftAdmission, FlashError> {
        if inputs.mode != FlashMode::TEXT || inputs.kv_format != KvFormat::Fp8 {
            return Err(reject("Qwen4 draft requires a TEXT target with FP8 KV"));
        }
        let provided = inputs
            .device_free
            .min(memory.gpu_limit.value().map_or(u64::MAX, |size| size.bytes()));
        inputs.device_free = provided
            .checked_sub(self.device.total())
            .ok_or_else(|| reject("the draft reservation exceeds the device cap"))?;
        let pinned = inputs.host.pinnable_bytes;
        inputs.host.pinnable_bytes = pinned
            .checked_sub(self.host_readback)
            .ok_or_else(|| reject("the draft readback exceeds the pinned host budget"))?;
        inputs.host.resident_bytes = inputs
            .host
            .resident_bytes
            .checked_sub(self.host_readback)
            .ok_or_else(|| reject("the draft readback exceeds the resident host budget"))?;
        let target = plan_flash(&self.target_shape, tensors, banks, memory, inputs)
            .map_err(|error| reject(error.to_string()))?;
        self.admit(target, provided, pinned)
    }
}

/// Both BF16 routed banks share the same row strides and remain in the draft arena.
#[derive(Clone, Copy, Debug)]
pub struct DraftExperts {
    pub gate_up: Weight,
    pub down: Weight,
    pub count: u32,
    pub intermediate: u32,
    pub hidden: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DraftMoeWeights {
    pub router: Weight,
    pub shared_gate: Weight,
    pub shared_up: Weight,
    pub shared_down: Weight,
    pub shared_scale: Weight,
    pub experts: DraftExperts,
}

/// The device step's complete typed binding. The scheduler must keep the target weight owner and
/// draft arena owner alive while any step refers to their device addresses.
#[derive(Clone, Copy, Debug)]
pub struct DraftWeights {
    pub target_embedding: Weight,
    pub target_head: Weight,
    pub embedding_norm: Weight,
    pub hidden_norm: Weight,
    pub embedding_projection: Weight,
    pub hidden_projection: Weight,
    pub attention_mix: HyperWeights,
    pub attention: QsaWeights,
    pub moe_mix: HyperWeights,
    pub moe: DraftMoeWeights,
    pub output_mix: HyperWeights,
}

/// The binding borrows both owners of the underlying device addresses.
#[derive(Debug)]
pub struct BoundDraftWeights<'a> {
    weights: DraftWeights,
    _arena: &'a DeviceBuffer,
    _target: &'a FlashModel,
}

impl BoundDraftWeights<'_> {
    pub fn weights(&self) -> &DraftWeights {
        &self.weights
    }
}

impl DraftRequirements {
    /// Binds the validated placements after a future loader uploads them into its separate arena.
    fn bind_addresses(
        &self,
        arena: DevicePtr,
        arena_bytes: u64,
        target: &FixedWeights,
    ) -> Result<DraftWeights, FlashError> {
        if arena.is_null()
            || !arena.get().is_multiple_of(ARENA_ALIGNMENT)
            || arena_bytes < self.device.weights
            || arena.get().checked_add(self.device.weights).is_none()
        {
            return Err(reject(
                "the draft weight arena is null, unaligned, too short or wraps its address",
            ));
        }

        for placement in self.placements() {
            if placement.bytes == 0
                || !placement.offset.is_multiple_of(ARENA_ALIGNMENT)
                || placement
                    .offset
                    .checked_add(placement.bytes)
                    .is_none_or(|end| end > self.device.weights)
            {
                return Err(reject(format!(
                    "draft weight {} does not fit its reserved arena",
                    placement.name
                )));
            }
        }

        let tensor = |name: &str| -> Result<Weight, FlashError> {
            let placement = self
                .weights
                .iter()
                .find(|placement| placement.name == name)
                .ok_or_else(|| reject(format!("missing draft weight binding {name}")))?;
            Ok(Weight {
                address: arena.offset(placement.offset),
                bytes: placement.bytes,
            })
        };
        let shared_bytes = self
            .target_shape
            .vocab_size
            .checked_mul(self.target_shape.hidden_size)
            .and_then(|elements| elements.checked_mul(2))
            .ok_or_else(|| reject("shared BF16 tensor size overflows"))?;
        let target_weight = |name: &str| -> Result<Weight, FlashError> {
            match target.linear(name)? {
                FixedLinear::Bf16(weight)
                    if !weight.address.is_null()
                        && weight.address.get().is_multiple_of(ALIGNMENT)
                        && weight.bytes == shared_bytes =>
                {
                    Ok(weight)
                }
                _ => Err(reject(format!("draft needs a bound BF16 target weight {name}"))),
            }
        };
        let layer = |name: &str| tensor(&format!("mtp/layers/0/{name}"));
        let mix = |prefix: &str, inject: bool| -> Result<HyperWeights, FlashError> {
            let weight = |name| tensor(&format!("{prefix}/{name}"));
            Ok(HyperWeights {
                norm: weight("hc_norm")?,
                down: weight("input_mix_down")?,
                up: weight("input_mix_up")?,
                inject: inject.then(|| weight("block_inject")).transpose()?,
            })
        };

        Ok(DraftWeights {
            target_embedding: target_weight("text/token_embedding")?,
            target_head: target_weight("text/output_head")?,
            embedding_norm: tensor("mtp/pre_fc_norm_embedding")?,
            hidden_norm: tensor("mtp/pre_fc_norm_hidden")?,
            embedding_projection: tensor("mtp/fc_embedding")?,
            hidden_projection: tensor("mtp/fc_hidden")?,
            attention_mix: mix("mtp/layers/0/attn_hc", true)?,
            attention: QsaWeights {
                query: FixedLinear::Bf16(layer("attention/q_proj")?),
                key: FixedLinear::Bf16(layer("attention/k_proj")?),
                value: FixedLinear::Bf16(layer("attention/v_proj")?),
                output: FixedLinear::Bf16(layer("attention/o_proj")?),
                query_norm: layer("attention/q_norm")?,
                key_norm: layer("attention/k_norm")?,
                index: layer("attention/indexer/index_qk_proj")?,
                index_query_norm: layer("attention/indexer/q_layernorm")?,
                index_key_norm: layer("attention/indexer/k_layernorm")?,
            },
            moe_mix: mix("mtp/layers/0/mlp_hc", true)?,
            moe: DraftMoeWeights {
                router: layer("moe/router")?,
                shared_gate: layer("moe/shared_expert/gate_proj")?,
                shared_up: layer("moe/shared_expert/up_proj")?,
                shared_down: layer("moe/shared_expert/down_proj")?,
                shared_scale: layer("moe/shared_expert_gate")?,
                experts: DraftExperts {
                    gate_up: layer("moe/experts/gate_up")?,
                    down: layer("moe/experts/down")?,
                    count: self.experts,
                    intermediate: self.intermediate,
                    hidden: self.hidden,
                },
            },
            output_mix: mix("mtp/hyper_connection_mixer", false)?,
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/flash/draft.rs"]
mod tests;
