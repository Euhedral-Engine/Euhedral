//! The dimensions of a Flash-Next (`qwen4_exp`) model, from the version-3 artifact's metadata (`Qwen4Config`).
//!
//! The artifact reader owns the file's configuration and refuses what is malformed in it. This type holds the numbers
//! the engine sizes memory from and refuses the geometries the engine's sizing cannot honour ([`check_supported`]).
//!
//! [`check_supported`]: FlashModelConfig::check_supported

use euhedral_inference_edrl::{FlashConfig, FlashLayerType, FlashMetadata};
use euhedral_inference_settings::KvFormat;

use crate::error::PlanError;
use crate::flash::qsa_sizing::indexer_layer_bytes;
use crate::residency::layout::{PAGE_TOKENS, head_row_bytes};

/// The width of the values one cache row of the sequence's KV pages holds: a token stores one key row and one value row
/// per this many values of each KV head.
pub const KV_ROW_VALUES: u64 = 256;

/// The dimensions the engine reads from a Flash-Next artifact. Every count is widened to `u64` so the sizing's
/// products are checked, not wrapped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlashModelConfig {
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub num_layers: u64,
    pub max_position_embeddings: u64,
    /// Text layers that keep a KV cache and an indexer.
    pub sparse_attention_layers: u64,
    pub attention_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Tokens an indexer key stands for.
    pub qsa_compress_ratio: u64,
    pub qsa_kv_heads: u64,
    pub qsa_head_dim: u64,
    pub gdn_key_heads: u64,
    pub gdn_value_heads: u64,
    pub gdn_key_head_dim: u64,
    pub gdn_value_head_dim: u64,
    pub gdn_conv_kernel_dim: u64,
    /// Routed experts of one layer.
    pub num_experts: u64,
    pub experts_per_token: u64,
    pub expert_intermediate_size: u64,
    pub calibrated_experts: bool,
    pub shared_expert_intermediate_size: u64,
    /// Parallel residual streams.
    pub hyper_connections: u64,
}

impl FlashModelConfig {
    /// Reads the configuration from the version-3 metadata and refuses what the reader or [`check_supported`] refuses,
    /// naming it.
    ///
    /// [`check_supported`]: FlashModelConfig::check_supported
    pub fn from_metadata(metadata: &FlashMetadata) -> Result<Self, PlanError> {
        let flash = FlashConfig::from_metadata(metadata).map_err(|error| PlanError::Config(error.to_string()))?;
        Self::from_flash(&flash)
    }

    /// The dimensions of an artifact's configuration, refused when [`check_supported`] refuses them.
    ///
    /// [`check_supported`]: FlashModelConfig::check_supported
    pub fn from_flash(flash: &FlashConfig) -> Result<Self, PlanError> {
        let sparse = flash
            .text
            .layer_types
            .iter()
            .filter(|kind| **kind == FlashLayerType::SparseAttention)
            .count();
        let wide = |value: u32| u64::from(value);
        let config = Self {
            vocab_size: wide(flash.text.vocab_size),
            hidden_size: wide(flash.text.hidden_size),
            num_layers: wide(flash.text.num_layers),
            max_position_embeddings: wide(flash.text.max_position_embeddings),
            sparse_attention_layers: sparse as u64,
            attention_heads: wide(flash.attention.num_heads),
            kv_heads: wide(flash.attention.num_kv_heads),
            head_dim: wide(flash.attention.head_dim),
            qsa_compress_ratio: wide(flash.qsa.compress_ratio),
            qsa_kv_heads: wide(flash.qsa.kv_heads),
            qsa_head_dim: wide(flash.qsa.head_dim),
            gdn_key_heads: wide(flash.gdn.num_key_heads),
            gdn_value_heads: wide(flash.gdn.num_value_heads),
            gdn_key_head_dim: wide(flash.gdn.key_head_dim),
            gdn_value_head_dim: wide(flash.gdn.value_head_dim),
            gdn_conv_kernel_dim: wide(flash.gdn.conv_kernel_dim),
            num_experts: wide(flash.moe.num_experts),
            experts_per_token: wide(flash.moe.experts_per_token),
            expert_intermediate_size: wide(flash.moe.intermediate_size),
            calibrated_experts: flash.qwen4_moe.is_some(),
            shared_expert_intermediate_size: wide(flash.moe.shared_expert_intermediate_size),
            hyper_connections: wide(flash.hyper_connection.count),
        };
        config.check_supported()?;
        Ok(config)
    }

    /// Text layers that run Gated DeltaNet.
    pub fn gdn_layers(&self) -> u64 {
        self.num_layers - self.sparse_attention_layers
    }

    /// Channels the GDN convolution runs over: query, key and value.
    pub fn gdn_convolution_channels(&self) -> Option<u64> {
        let keys = 2u64
            .checked_mul(self.gdn_key_heads)?
            .checked_mul(self.gdn_key_head_dim)?;
        keys.checked_add(self.gdn_value_heads.checked_mul(self.gdn_value_head_dim)?)
    }

    /// Refuses a geometry the engine's sizing and kernels do not run: the artifact reader has proved the relations of
    /// the file's own configuration; this proves the divisions and products the plan makes. The sequence state's bytes
    /// of a context as long as the model's positions, and the workspace of the longest prefill chunk, must be
    /// computable without overflow, so the planner's sums never wrap.
    pub fn check_supported(&self) -> Result<(), PlanError> {
        let unsupported = |why: String| Err(PlanError::Unsupported(why));
        let row_values = self.kv_heads.saturating_mul(self.head_dim);
        if row_values == 0 || !row_values.is_multiple_of(KV_ROW_VALUES) {
            return unsupported(format!(
                "attention KV heads {} times head dimension {} is {row_values} values, not a positive multiple of \
                 the {KV_ROW_VALUES} values of one NVFP4 KV row",
                self.kv_heads, self.head_dim
            ));
        }
        if self.qsa_compress_ratio == 0 || self.qsa_kv_heads == 0 || self.qsa_head_dim == 0 {
            return unsupported(format!(
                "the indexer needs a compress ratio, KV heads and a head dimension above 0, not {}, {} and {}",
                self.qsa_compress_ratio, self.qsa_kv_heads, self.qsa_head_dim
            ));
        }
        if self.gdn_conv_kernel_dim < 2 {
            return unsupported(format!(
                "the GDN convolution kernel of {} taps keeps no history to size",
                self.gdn_conv_kernel_dim
            ));
        }
        if self.shared_expert_intermediate_size == 0 || self.expert_intermediate_size == 0 {
            return unsupported(format!(
                "expert intermediate sizes must be above 0, not {} routed and {} shared",
                self.expert_intermediate_size, self.shared_expert_intermediate_size
            ));
        }
        let overflow = |what: &str| PlanError::Unsupported(format!("the {what} of this geometry overflows 64 bits"));
        let longest = usize::try_from(self.max_position_embeddings).unwrap_or(usize::MAX);
        SequenceState::new(self)
            .context_bytes(longest, KvFormat::Fp8)
            .ok_or_else(|| overflow("sequence state"))?;
        SequenceState::new(self)
            .workspace_bytes(LARGEST_PREFILL_CHUNK_TOKENS)
            .ok_or_else(|| overflow("workspace"))?;
        SequenceState::new(self)
            .shared_down_padding_bytes(LARGEST_PREFILL_CHUNK_TOKENS)
            .ok_or_else(|| overflow("shared expert padding"))?;
        Ok(())
    }
}

/// Prefill tokens an execution step holds at once unless the plan finds room for more.
pub const PREFILL_CHUNK_TOKENS: u64 = 512;

/// Rows of the workspaces that serve a decode token and a short chunk, beside the full chunk's.
const SMALL_WORKSPACE_ROWS: u64 = 1 + 16;

/// Rows of one decode or verification step's logits.
const LOGIT_ROWS: u64 = 8;

/// The largest prefill chunk the base residency plan considers before execution capabilities are known.
pub const LARGEST_PREFILL_CHUNK_TOKENS: u64 = 4096;

/// The device bytes a running sequence and the execution workspaces need, from the configuration alone: what the
/// residency plan sets aside beside the weights.
///
/// - Attention keys and values live in pages of [`PAGE_TOKENS`] tokens, and
///   a token stores one key row and one value row per 256 values of each KV head, in every sparse-attention layer.
/// - The indexer keeps one BF16 key of `qsa.head_dim` per `qsa.kv_heads` for every complete block of
///   `qsa.compress_ratio` tokens of each sparse-attention layer, and two raw tails of the incomplete block's keys.
/// - Gated DeltaNet keeps an FP32 `key_head_dim x value_head_dim` state per value head and the last
///   `conv_kernel_dim - 1` inputs of its convolution in BF16, for each GDN layer, whatever the length.
///
/// Every size is `None` when it overflows 64 bits; [`FlashModelConfig::check_supported`] proves the sizes a plan asks
/// for do not.
#[derive(Clone, Copy, Debug)]
pub struct SequenceState<'a> {
    config: &'a FlashModelConfig,
}

impl<'a> SequenceState<'a> {
    pub fn new(config: &'a FlashModelConfig) -> Self {
        Self { config }
    }

    /// Key and value bytes of one sequence of `tokens` positions, in whole pages.
    pub fn kv_bytes(&self, tokens: usize, format: KvFormat) -> Option<u64> {
        let config = self.config;
        let pages = (tokens as u64).div_ceil(PAGE_TOKENS);
        let rows_per_token = config.kv_heads.checked_mul(config.head_dim)? / KV_ROW_VALUES;
        config
            .sparse_attention_layers
            .checked_mul(pages)?
            .checked_mul(PAGE_TOKENS * 2 * head_row_bytes(format))?
            .checked_mul(rows_per_token)
    }

    /// Indexer bytes of one sequence: per sparse-attention layer, one key per complete block and the two raw tails of
    /// the incomplete block (`QsaState.indexerBytes`).
    pub fn indexer_bytes(&self, tokens: usize) -> Option<u64> {
        let config = self.config;
        let key_bytes = config.qsa_kv_heads.checked_mul(config.qsa_head_dim)?.checked_mul(2)?;
        let layer = indexer_layer_bytes(tokens as u64, config.qsa_compress_ratio, key_bytes)?;
        config.sparse_attention_layers.checked_mul(layer)
    }

    /// Recurrent state and convolution history of one sequence.
    pub fn gdn_state_bytes(&self) -> Option<u64> {
        let config = self.config;
        let state = config
            .gdn_value_heads
            .checked_mul(config.gdn_key_head_dim)?
            .checked_mul(config.gdn_value_head_dim)?
            .checked_mul(4)?;
        let convolution = config
            .gdn_convolution_channels()?
            .checked_mul(config.gdn_conv_kernel_dim - 1)?
            .checked_mul(2)?;
        config.gdn_layers().checked_mul(state.checked_add(convolution)?)
    }

    /// Everything that grows with, or is held for, one sequence of `tokens` positions.
    pub fn context_bytes(&self, tokens: usize, format: KvFormat) -> Option<u64> {
        self.kv_bytes(tokens, format)?
            .checked_add(self.indexer_bytes(tokens)?)?
            .checked_add(self.gdn_state_bytes()?)
    }

    /// Activation storage of one execution step for chunks of `chunk_tokens` tokens: for each token of a prefill chunk
    /// the hyper-connection streams (the layer's input, its mixed input and its output), the widest token mixer's
    /// intermediates (double buffered, BF16), the router logits and the selected experts' gate/up and down activations;
    /// plus the logits of a decode step. It counts every workspace the execution plan allocates: the smaller ones that
    /// serve a decode token and a short chunk beside the full chunk's. A bound sized from the topology, not a
    /// measurement.
    pub fn workspace_bytes(&self, chunk_tokens: u64) -> Option<u64> {
        let config = self.config;
        let hidden = config.hidden_size;
        let stream = config.hyper_connections.checked_mul(hidden)?.checked_mul(2)?;
        let gdn_width = config.gdn_convolution_channels()?.checked_add(
            2u64.checked_mul(config.gdn_value_heads)?
                .checked_mul(config.gdn_value_head_dim)?,
        )?;
        let attention_width = 2u64
            .checked_mul(config.attention_heads)?
            .checked_mul(config.head_dim)?
            .checked_add(2u64.checked_mul(config.kv_heads)?.checked_mul(config.head_dim)?)?;
        let mixer = 2u64.checked_mul(gdn_width.max(attention_width))?.checked_mul(2)?;
        let selected = config
            .experts_per_token
            .checked_mul(config.expert_intermediate_size.checked_mul(2)?.checked_add(hidden)?)?
            .checked_mul(2)?;
        let calibrated = if config.calibrated_experts {
            let k = hidden.max(config.expert_intermediate_size);
            config
                .experts_per_token
                .checked_mul(hidden.checked_mul(2)?.checked_add(k / 2)?.checked_add(k / 16)?)?
        } else {
            0
        };
        let experts = selected
            .checked_add(calibrated)?
            .checked_add(config.num_experts.checked_mul(4)?)?
            .checked_add(config.experts_per_token.checked_mul(8)?)?;
        let per_token = stream
            .checked_mul(3)?
            .checked_add(mixer)?
            .checked_add(experts)?
            .checked_add(hidden.checked_mul(8)?)?;
        let logits = LOGIT_ROWS.checked_mul(config.vocab_size)?.checked_mul(4)?;
        chunk_tokens
            .checked_add(SMALL_WORKSPACE_ROWS)?
            .checked_mul(per_token)?
            .checked_add(logits)
    }

    /// The shared expert's width as a prefill's down projection reads it: a multiple of 256, as the native NVFP4 kernels
    /// need for more than 64 rows (they fetch the weight scales 256 values at a time).
    pub fn padded_shared_width(&self) -> u64 {
        self.config.shared_expert_intermediate_size.next_multiple_of(256)
    }

    /// Device bytes of the shared expert's down projections padded to [`padded_shared_width`] (one per layer, plain
    /// NVFP4: codes, 256-aligned scales, the 256-aligned global) and of the padding in the activation of
    /// `chunk_tokens` rows; 0 when the width needs none.
    ///
    /// [`padded_shared_width`]: SequenceState::padded_shared_width
    pub fn shared_down_padding_bytes(&self, chunk_tokens: u64) -> Option<u64> {
        let config = self.config;
        let width = config.shared_expert_intermediate_size;
        let padded = self.padded_shared_width();
        if padded == width {
            return Some(0);
        }
        let hidden = config.hidden_size;
        let scales = (hidden.checked_mul(padded)? / 2).next_multiple_of(256);
        let tensor = scales
            .checked_add(hidden.checked_mul(padded)? / 16)?
            .next_multiple_of(256)
            .checked_add(4)?;
        let activation = chunk_tokens.checked_mul(padded - width)?.checked_mul(2)?;
        config
            .num_layers
            .checked_mul(tensor.next_multiple_of(256))?
            .checked_add(activation)
    }
}

#[cfg(any(test, feature = "test-oracles"))]
#[path = "flash_config/fixtures.rs"]
pub mod fixtures;

#[cfg(test)]
#[path = "../tests/unit/flash_config.rs"]
mod tests;
