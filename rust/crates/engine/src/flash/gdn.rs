//! The Gated DeltaNet block with the Flash-Next convolution (`GdnLayer.run`): the projections, the causal convolution
//! over the qkv channels with its carried history, the gate controls, the delta-rule recurrence, the gated norm and the
//! output projection.
//!
//! The per-sequence state (the convolution history and the recurrent state) is supplied by the caller as device
//! addresses.

use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_cuda::launch::gdn::RecurrenceShape;
use euhedral_inference_cuda::types::RecurrenceRecord;
use euhedral_inference_edrl::GdnConfig;
use euhedral_inference_model::flash::gdn_state::FlashGdnState;

use super::FlashError;
use super::block::{BlockBody, BlockCall};
use super::load::FixedLinear;
use super::ops;
use super::prefix::{GdnPrefix, retain_history};
use super::quantum::PromptArithmetic;
use euhedral_inference_model::flash::buffers::Weight;
use euhedral_inference_model::flash::buffers::{Carver, bf16_bytes, f32_bytes};
use euhedral_inference_model::flash::sequence::{Op, OpList};
use euhedral_inference_model::formats::flash_nvfp4::Nvfp4Device;

/// The kernel's key and value head width.
const HEAD_DIM: u32 = 128;
/// The most history rows the convolution keeps.
const MAX_TAPS: u32 = 32;

/// The sizes of one GDN layer, checked against what the kernels serve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GdnShape {
    hidden: u32,
    key_heads: u32,
    value_heads: u32,
    taps: u32,
    epsilon: f32,
    /// 0 for silu, 1 for sigmoid.
    activation: u32,
}

impl GdnShape {
    /// The layer of `config` over `hidden` values, with the attention's `output_gate` activation and the norm's
    /// `epsilon`.
    pub fn new(hidden: u32, config: &GdnConfig, output_gate: &str, epsilon: f32) -> Result<Self, FlashError> {
        const OP: &str = "gdn layer";
        if config.key_head_dim != HEAD_DIM || config.value_head_dim != HEAD_DIM {
            return Err(FlashError::refused(
                OP,
                format!(
                    "the recurrence serves heads of {HEAD_DIM}, got key {} and value {}",
                    config.key_head_dim, config.value_head_dim
                ),
            ));
        }
        if config.num_key_heads == 0 || !config.num_value_heads.is_multiple_of(config.num_key_heads) {
            return Err(FlashError::refused(
                OP,
                format!(
                    "{} value heads are not a multiple of {} key heads",
                    config.num_value_heads, config.num_key_heads
                ),
            ));
        }
        if !(2..=MAX_TAPS).contains(&config.conv_kernel_dim) {
            return Err(FlashError::refused(
                OP,
                format!(
                    "the convolution has 2 to {MAX_TAPS} taps, got {}",
                    config.conv_kernel_dim
                ),
            ));
        }
        let activation = match output_gate {
            "silu" => 0,
            "sigmoid" => 1,
            other => {
                return Err(FlashError::refused(
                    OP,
                    format!("output gate '{other}' is not silu or sigmoid"),
                ));
            }
        };
        let channels = 2 * u64::from(config.num_key_heads) * u64::from(HEAD_DIM)
            + u64::from(config.num_value_heads) * u64::from(HEAD_DIM);
        if hidden == 0 || !hidden.is_multiple_of(8) || channels > u64::from(u32::MAX) / 2 || !epsilon.is_finite() {
            return Err(FlashError::refused(
                OP,
                format!("hidden {hidden} (a positive multiple of 8), {channels} channels, epsilon {epsilon}"),
            ));
        }
        Ok(Self {
            hidden,
            key_heads: config.num_key_heads,
            value_heads: config.num_value_heads,
            taps: config.conv_kernel_dim,
            epsilon,
            activation,
        })
    }

    /// The channels of the convolution: query, key and value.
    pub fn channels(&self) -> u32 {
        (2 * self.key_heads + self.value_heads) * HEAD_DIM
    }

    /// The width of the values the recurrence writes.
    pub fn value_width(&self) -> u32 {
        self.value_heads * HEAD_DIM
    }

    /// The rows of convolution history a sequence keeps.
    pub fn history_rows(&self) -> u32 {
        self.taps - 1
    }

    /// The bytes of a sequence's state in this layer: the convolution history (BF16 rows of the channels) and the
    /// recurrent matrices (FP32, one for each value head).
    pub fn state_bytes(&self) -> (u64, u64) {
        let history = u64::from(self.history_rows()) * u64::from(self.channels()) * 2;
        let recurrent = u64::from(self.value_heads) * u64::from(HEAD_DIM) * u64::from(HEAD_DIM) * 4;
        (history, recurrent)
    }

    fn carve(&self, carver: &mut Carver, rows: u32) -> GdnScratch {
        GdnScratch {
            qkv: carver.take(bf16_bytes(rows, self.channels())),
            convolved: carver.take(bf16_bytes(rows, self.channels())),
            z: carver.take(bf16_bytes(rows, self.value_width())),
            core: carver.take(bf16_bytes(rows, self.value_width())),
            normed: carver.take(bf16_bytes(rows, self.value_width())),
            a: carver.take(bf16_bytes(rows, self.value_heads)),
            b: carver.take(bf16_bytes(rows, self.value_heads)),
            alpha: carver.take(f32_bytes(rows, self.value_heads)),
            beta: carver.take(f32_bytes(rows, self.value_heads)),
        }
    }

    /// The linears of the layer as `(in_features, out_features)`.
    fn linear_shapes(&self) -> [(u32, u32); 3] {
        [
            (self.hidden, self.channels()),
            (self.hidden, self.value_width()),
            (self.value_width(), self.hidden),
        ]
    }

    pub(super) fn expansion_bytes(&self, weights: &GdnWeights, device: &Nvfp4Device, rows: u32) -> u64 {
        self.linear_shapes()
            .into_iter()
            .zip([weights.qkv, weights.z, weights.out])
            .map(|((k, n), weight)| weight.expansion_bytes(device, rows, k, n))
            .max()
            .unwrap_or(0)
    }

    /// The bytes of the scratch of `rows` rows.
    pub fn scratch_bytes(&self, rows: u32) -> u64 {
        let mut carver = Carver::new(DevicePtr::NULL);
        self.carve(&mut carver, rows);
        carver.bytes()
    }
}

#[derive(Clone, Copy, Debug)]
struct GdnScratch {
    qkv: DevicePtr,
    convolved: DevicePtr,
    z: DevicePtr,
    core: DevicePtr,
    normed: DevicePtr,
    a: DevicePtr,
    b: DevicePtr,
    alpha: DevicePtr,
    beta: DevicePtr,
}

/// The weights of one GDN layer: the NVFP4 projections and the BF16 gate projections, convolution and norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnWeights {
    pub qkv: FixedLinear,
    pub z: FixedLinear,
    pub a: Weight,
    pub b: Weight,
    pub conv: Weight,
    pub a_log: Weight,
    pub dt_bias: Weight,
    pub norm: Weight,
    pub out: FixedLinear,
}

/// The GDN block as the body of a layer.
#[derive(Clone, Debug)]
pub struct GdnBody {
    shape: GdnShape,
    weights: GdnWeights,
    state: FlashGdnState,
    device: Nvfp4Device,
}

impl GdnBody {
    pub fn new(shape: GdnShape, weights: GdnWeights, state: FlashGdnState, device: Nvfp4Device) -> Self {
        Self {
            shape,
            weights,
            state,
            device,
        }
    }
}

impl BlockBody for GdnBody {
    fn scratch_bytes(&self, rows: u32) -> u64 {
        self.shape.scratch_bytes(rows)
    }

    fn expansion_bytes(&self, rows: u32) -> u64 {
        self.shape.expansion_bytes(&self.weights, &self.device, rows)
    }

    fn ops(&self, call: &BlockCall) -> Result<OpList<'static>, FlashError> {
        self.ops_with_prefix(call, None, PromptArithmetic::Ordinary)
    }

    fn singleton_prompt_ops(&self, call: &BlockCall) -> Result<OpList<'static>, FlashError> {
        self.ops_with_prefix(call, None, PromptArithmetic::Singleton)
    }

    fn verify_ops(&self, call: &BlockCall, prefix: Option<GdnPrefix>) -> Result<OpList<'static>, FlashError> {
        let prefix = prefix.ok_or_else(|| FlashError::refused("GDN verification", "missing prefix checkpoint"))?;
        self.ops_with_prefix(call, Some(prefix), PromptArithmetic::Ordinary)
    }
}

impl GdnBody {
    fn ops_with_prefix(
        &self,
        call: &BlockCall,
        prefix: Option<GdnPrefix>,
        arithmetic: PromptArithmetic,
    ) -> Result<OpList<'static>, FlashError> {
        let shape = &self.shape;
        let weights = &self.weights;
        let (rows, exact) = (call.rows, call.exact);
        let scratch = shape.carve(&mut Carver::new(call.scratch), rows);
        let (channels, value_width, heads) = (shape.channels(), shape.value_width(), shape.value_heads);
        let linear = |input, weight: FixedLinear, output, k, n| {
            weight.project_for_rows(
                &self.device,
                input,
                output,
                rows,
                k,
                n,
                call.expansion,
                exact,
                arithmetic.projection(),
            )
        };
        let mut list = OpList::new();
        list.push(linear(call.input, weights.qkv, scratch.qkv, shape.hidden, channels)?);
        list.push(linear(call.input, weights.z, scratch.z, shape.hidden, value_width)?);
        list.push(Op::Launch(ops::linear_bf16_for_rows(
            call.input,
            weights.a.address,
            scratch.a,
            rows,
            shape.hidden,
            heads,
            exact,
            arithmetic.projection(),
        )?));
        list.push(Op::Launch(ops::linear_bf16_for_rows(
            call.input,
            weights.b.address,
            scratch.b,
            rows,
            shape.hidden,
            heads,
            exact,
            arithmetic.projection(),
        )?));
        list.push(Op::Launch(ops::gdn_conv(
            scratch.qkv,
            self.state.conv_history,
            weights.conv.address,
            scratch.convolved,
            rows,
            channels,
            shape.taps,
        )?));
        if let Some(prefix) = prefix {
            retain_history(
                &mut list,
                self.state.conv_history,
                scratch.qkv,
                prefix.history,
                channels,
                shape.history_rows(),
            );
        }
        list.push(Op::Launch(ops::conv_history(
            scratch.qkv,
            self.state.conv_history,
            rows,
            channels,
            shape.history_rows(),
        )?));
        list.push(Op::Launch(ops::gdn_control(
            scratch.a,
            scratch.b,
            weights.a_log.address,
            weights.dt_bias.address,
            scratch.alpha,
            scratch.beta,
            rows,
            heads,
        )?));
        let output_scale = (1.0 / f64::from(HEAD_DIM).sqrt()) as f32;
        let recurrence = |row: u32, rows, record| Op::GdnRecurrence {
            convolved: scratch.convolved.offset(bf16_bytes(row, channels)),
            alpha: scratch.alpha.offset(f32_bytes(row, heads)),
            beta: scratch.beta.offset(f32_bytes(row, heads)),
            recurrent_state: self.state.recurrent,
            output: scratch.core.offset(bf16_bytes(row, value_width)),
            rows,
            key_heads: shape.key_heads,
            value_heads: heads,
            key_head_dim: HEAD_DIM,
            value_head_dim: HEAD_DIM,
            output_scale,
            record,
        };
        if let Some(prefix) = prefix {
            list.push(recurrence(0, 1, RecurrenceRecord::NONE));
            list.push(recurrence(1, 1, prefix.recurrent));
        } else if arithmetic == PromptArithmetic::Singleton {
            list.push(Op::GdnPromptSingleton(RecurrenceShape {
                convolved: scratch.convolved,
                alpha: scratch.alpha,
                beta: scratch.beta,
                recurrent_state: self.state.recurrent,
                output: scratch.core,
                rows,
                key_heads: shape.key_heads,
                value_heads: heads,
                key_head_dim: HEAD_DIM,
                value_head_dim: HEAD_DIM,
                output_scale,
                record: RecurrenceRecord::NONE,
                control: DevicePtr::NULL,
                control_bytes: 0,
                start_row: 0,
            }));
        } else {
            list.push(recurrence(0, rows, RecurrenceRecord::NONE));
        }
        list.push(Op::Launch(ops::gdn_gated_norm(
            scratch.core,
            scratch.z,
            weights.norm.address,
            scratch.normed,
            rows,
            heads,
            HEAD_DIM,
            shape.epsilon,
            shape.activation,
        )?));
        list.push(linear(
            scratch.normed,
            weights.out,
            call.output,
            value_width,
            shape.hidden,
        )?);
        Ok(list)
    }
}

#[cfg(test)]
mod tests;
