//! The model's dimensions, from the artifact's metadata, and the profile its tensors give it.

use std::path::Path;

use euhedral_inference_edrl::{LayerType, ModelMetadata, TensorTable, WeightFormat, WeightLayout};
use euhedral_inference_settings::{KvFormat, SpeculationMode};

use crate::dflash2::{Dflash2Config, HEAD_DIM, MAX_ATTENTION_TILE_ROWS, MAX_SELECTOR_RANK, MAX_WINDOW, SELECTOR_TOP_K};
use crate::error::PlanError;
use crate::residency::layout::PAGE_TOKENS;

/// Most drafts one verification checks.
pub const MAX_VERIFIED: usize = 7;

/// Every node position of the prefix cache is a multiple of this: the number of tokens in a KV page.
pub const POSITION_GRANULE: u32 = PAGE_TOKENS as u32;

/// What a decoder layer mixes tokens with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    FullAttention,
    GatedDeltaNet,
}

/// The dimensions the engine reads from the artifact (`Qwen38Config`).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub attention_head_dim: usize,
    pub intermediate_size: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub rms_norm_epsilon: f64,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub max_position_embeddings: usize,
    /// One entry per decoder layer.
    pub layer_kinds: Vec<LayerKind>,
    pub num_experts: usize,
    pub tie_word_embeddings: bool,
    pub attention_output_gate: bool,
    pub mtp_layer_count: usize,
    /// The MTP draft depth the artifact stores.
    pub draft_depth: Option<u8>,
    /// The DFlash2 drafter's configuration, read from the artifact's `dflash2/config` object once the file is open;
    /// `None` for an artifact without the drafter, and until the object is read.
    pub dflash2: Option<Dflash2Config>,
}

impl From<&ModelMetadata> for ModelConfig {
    fn from(metadata: &ModelMetadata) -> Self {
        let size = |value: u32| value as usize;
        Self {
            vocab_size: size(metadata.vocab_size),
            hidden_size: size(metadata.hidden_size),
            num_hidden_layers: size(metadata.num_hidden_layers),
            num_attention_heads: size(metadata.num_attention_heads),
            num_key_value_heads: size(metadata.num_key_value_heads),
            attention_head_dim: size(metadata.attention_head_dim),
            intermediate_size: size(metadata.intermediate_size),
            linear_num_key_heads: size(metadata.linear_num_key_heads),
            linear_num_value_heads: size(metadata.linear_num_value_heads),
            linear_key_head_dim: size(metadata.linear_key_head_dim),
            linear_value_head_dim: size(metadata.linear_value_head_dim),
            linear_conv_kernel_dim: size(metadata.linear_conv_kernel_dim),
            rms_norm_epsilon: metadata.rms_norm_epsilon,
            rope_theta: metadata.rope_theta,
            partial_rotary_factor: metadata.partial_rotary_factor,
            max_position_embeddings: size(metadata.max_position_embeddings),
            layer_kinds: metadata
                .layer_types
                .iter()
                .map(|kind| match kind {
                    LayerType::FullAttention => LayerKind::FullAttention,
                    LayerType::GatedDeltaNet => LayerKind::GatedDeltaNet,
                })
                .collect(),
            num_experts: size(metadata.num_experts),
            tie_word_embeddings: metadata.tie_word_embeddings,
            attention_output_gate: metadata.attention_output_gate,
            mtp_layer_count: size(metadata.mtp_layer_count),
            draft_depth: metadata.draft_depth,
            dflash2: None,
        }
    }
}

impl ModelConfig {
    /// Refuses a drafter the model or the kernels cannot run: the taps must be increasing layers of the target, the
    /// hidden and vocabulary widths the target's, the mask token inside the vocabulary, the epsilon and the rotary base
    /// finite and positive, and the sizes within what the kernels hold.
    pub fn check_drafter(&self, drafter: &Dflash2Config) -> Result<(), PlanError> {
        let unsupported = |why: String| Err(PlanError::Unsupported(why));
        if let Some(tap) = drafter.taps.iter().find(|tap| **tap >= self.num_hidden_layers) {
            return unsupported(format!(
                "a drafter tap reads layer {tap}, the target has {} layers",
                self.num_hidden_layers
            ));
        }
        if drafter.taps.windows(2).any(|pair| pair[0] >= pair[1]) {
            return unsupported(format!(
                "the drafter's taps {:?} are not strictly increasing",
                drafter.taps
            ));
        }
        if drafter.hidden != self.hidden_size || drafter.vocab != self.vocab_size {
            return unsupported(format!(
                "the drafter's hidden {} and vocabulary {} must be the target's ({} and {})",
                drafter.hidden, drafter.vocab, self.hidden_size, self.vocab_size
            ));
        }
        if drafter.mask_token as usize >= self.vocab_size {
            return unsupported(format!(
                "the drafter's mask token {} is outside the target's vocabulary of {}",
                drafter.mask_token, self.vocab_size
            ));
        }
        if !drafter.eps.is_finite() || drafter.eps <= 0.0 {
            return unsupported(format!(
                "the drafter's norm epsilon is {}, it must be finite and above 0",
                drafter.eps
            ));
        }
        if !drafter.theta.is_finite() || drafter.theta <= 0.0 {
            return unsupported(format!(
                "the drafter's rotary base is {}, it must be finite and above 0",
                drafter.theta
            ));
        }
        if drafter.head_dim != HEAD_DIM {
            return unsupported(format!(
                "the drafter's head dimension is {}, the kernels run {HEAD_DIM}",
                drafter.head_dim
            ));
        }
        if drafter.sliding_window == 0 || drafter.sliding_window > MAX_WINDOW {
            return unsupported(format!(
                "the drafter's window is {}, the ring holds 1 to {MAX_WINDOW}",
                drafter.sliding_window
            ));
        }
        let group = drafter.heads / drafter.kv_heads;
        if group > 4 || drafter.block_size * group > MAX_ATTENTION_TILE_ROWS {
            return unsupported(format!(
                "the drafter's {} heads over {} KV heads with {} rows exceed the attention tile of {MAX_ATTENTION_TILE_ROWS} \
                 rows at 4 heads per KV head",
                drafter.heads, drafter.kv_heads, drafter.block_size
            ));
        }
        if drafter.selector_top_k != SELECTOR_TOP_K
            || drafter.selector_rank == 0
            || drafter.selector_rank > MAX_SELECTOR_RANK
        {
            return unsupported(format!(
                "the drafter's selector takes the top {} at rank {}, the kernels run the top {SELECTOR_TOP_K} at rank \
                 1 to {MAX_SELECTOR_RANK}",
                drafter.selector_top_k, drafter.selector_rank
            ));
        }
        if drafter.vocab < 1024 {
            return unsupported(format!(
                "the drafter's top-k needs a vocabulary of 1024 or more, got {}",
                drafter.vocab
            ));
        }
        Ok(())
    }

    /// The decoder layers of the one model the engine runs (`check_supported`).
    pub const SUPPORTED_LAYERS: usize = 64;

    /// Refuses a geometry the engine does not run: the dense Qwen text model with 64 layers and at most one MTP
    /// layer, and the attention and GDN geometry the plan checks.
    pub fn check_supported(&self) -> Result<(), PlanError> {
        let unsupported = |why: String| Err(PlanError::Unsupported(why));
        if self.layer_kinds.len() != Self::SUPPORTED_LAYERS
            || self.num_hidden_layers != Self::SUPPORTED_LAYERS
            || self.mtp_layer_count > 1
        {
            return unsupported("the engine runs a 64-layer model with at most one MTP layer".to_string());
        }
        if self.num_experts != 0 {
            return unsupported("the engine runs the dense Qwen topology, not a mixture of experts".to_string());
        }
        let rotary = (self.attention_head_dim as f64 * self.partial_rotary_factor).round();
        let bad = self.hidden_size == 0
            || !self.hidden_size.is_multiple_of(128)
            || self.intermediate_size == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
            || self.attention_head_dim != 256
            || !self.attention_output_gate
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.0
            || !self.partial_rotary_factor.is_finite()
            || self.partial_rotary_factor <= 0.0
            || self.partial_rotary_factor > 1.0
            || rotary <= 0.0
            || rotary % 2.0 != 0.0
            || self.linear_num_key_heads == 0
            || self.linear_num_value_heads == 0
            || !self.linear_num_value_heads.is_multiple_of(self.linear_num_key_heads)
            || self.linear_key_head_dim != 128
            || self.linear_value_head_dim != 128
            || self.linear_conv_kernel_dim < 2
            || self.linear_conv_kernel_dim > 32
            || !self.rms_norm_epsilon.is_finite()
            || !(self.rms_norm_epsilon as f32).is_finite()
            || (self.rms_norm_epsilon as f32) <= 0.0;
        if bad {
            return unsupported("unsupported Qwen text model geometry".to_string());
        }
        Ok(())
    }

    /// Full-attention layers of the base model: the layers that keep a KV cache.
    pub fn attention_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::FullAttention)
            .count()
    }

    /// Gated DeltaNet layers.
    pub fn gdn_layers(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|kind| **kind == LayerKind::GatedDeltaNet)
            .count()
    }

    /// Width of one token's key (or value) rows in the cache: KV heads times the head dimension.
    pub fn kv_width(&self) -> usize {
        self.num_key_value_heads * self.attention_head_dim
    }

    /// Width of the attention queries: query heads times the head dimension.
    pub fn attention_query_width(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }

    /// Width of the GDN query and key rows together: two per key head.
    pub fn gdn_query_key_width(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Width of the GDN value rows.
    pub fn gdn_value_width(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Channels the GDN convolution runs over: query, key and value.
    pub fn gdn_convolution_channels(&self) -> usize {
        self.gdn_query_key_width() + self.gdn_value_width()
    }
}

/// The projections' quantization family (`ArtifactProfile.Quantization`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Quantization {
    Q3,
    Nvfp4,
    Bf16,
    Trellis,
    /// Projections of more than one quantization, each object routed by its own format.
    Mixed,
}

/// The speculative decoding the artifact's drafter selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speculation {
    None,
    Mtp,
    Dflash2,
}

/// What the artifact's projections and drafter make of it (`ArtifactProfile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArtifactProfile {
    pub quantization: Quantization,
    pub compressed: bool,
    pub speculation: Speculation,
    pub draft_depth: Option<u8>,
    /// Whether the artifact holds the MTP layer and the draft head.
    pub has_mtp: bool,
    /// Whether the artifact holds the DFlash2 drafter's objects.
    pub has_dflash2: bool,
}

impl Speculation {
    /// The drafter's name as the settings and the reports spell it: `none`, `mtp` or `dflash2`.
    pub fn name(self) -> &'static str {
        match self {
            Speculation::None => "none",
            Speculation::Mtp => "mtp",
            Speculation::Dflash2 => "dflash2",
        }
    }
}

impl ArtifactProfile {
    /// Reads the profile from the text layers' projections and from the presence of the MTP layer and draft head
    /// (`ArtifactProfile.of`). The BF16 projections are ignored when any other quantization is present, since the
    /// small GDN projections stay BF16 in every quantized artifact.
    pub fn of(table: &TensorTable, config: &ModelConfig) -> Result<Self, PlanError> {
        let mut families: Vec<Quantization> = Vec::new();
        let mut probe: Option<(WeightFormat, WeightLayout)> = None;
        let (mut mtp, mut draft_head, mut dflash2) = (false, false, false);
        for entry in table.entries() {
            let name = entry.name();
            if probe.is_none() && name.starts_with("text/layers/") && name.ends_with("/mlp/gate_up") {
                probe = Some((entry.format(), entry.layout()));
            }
            mtp |= name.starts_with("mtp/");
            draft_head |= name.starts_with("text/draft_head");
            dflash2 |= name.starts_with("dflash2/");
            if !name.starts_with("text/layers/") || is_companion(name) {
                continue;
            }
            if let Some((family, _)) = registered(entry.format(), entry.layout())
                && !families.contains(&family)
            {
                families.push(family);
            }
        }
        if families.len() > 1 {
            families.retain(|family| *family != Quantization::Bf16);
        }
        let (format, layout) =
            probe.ok_or_else(|| PlanError::Inventory("the artifact has no text layer FFN projection".to_string()))?;
        let has_mtp = mtp && draft_head;
        let speculation = if dflash2 {
            Speculation::Dflash2
        } else if has_mtp {
            Speculation::Mtp
        } else {
            Speculation::None
        };
        if families.len() > 1 {
            return Ok(Self {
                quantization: Quantization::Mixed,
                compressed: false,
                speculation,
                draft_depth: config.draft_depth,
                has_mtp,
                has_dflash2: dflash2,
            });
        }
        let (quantization, compressed) = registered(format, layout).ok_or_else(|| {
            PlanError::Unsupported(format!(
                "unsupported projection format {format:?}/{layout:?}; expected Q3, NVFP4, BF16 or trellis"
            ))
        })?;
        Ok(Self {
            quantization,
            compressed,
            speculation,
            draft_depth: config.draft_depth,
            has_mtp,
            has_dflash2: dflash2,
        })
    }

    /// The profile as the settings' speculation mode leaves it: `artifact` leaves the profile as read; `none` drops
    /// the drafter, so the depth is 0 and no draft tensor is uploaded, whatever the artifact stores; `mtp` and
    /// `dflash2` select that drafter, and the other one's objects are not uploaded. Refuses `mtp` or `dflash2` when
    /// the artifact at `artifact` lacks that drafter.
    pub fn under(self, mode: SpeculationMode, artifact: &Path) -> Result<Self, PlanError> {
        let missing = |value: &'static str, drafter: &'static str| PlanError::Drafter {
            value,
            drafter,
            artifact: artifact.to_path_buf(),
        };
        match mode {
            SpeculationMode::Artifact => Ok(self),
            SpeculationMode::None => Ok(Self {
                speculation: Speculation::None,
                draft_depth: None,
                ..self
            }),
            SpeculationMode::Mtp if self.has_mtp => Ok(Self {
                speculation: Speculation::Mtp,
                ..self
            }),
            SpeculationMode::Mtp => Err(missing("mtp", "MTP layer and draft head")),
            SpeculationMode::Dflash2 if self.has_dflash2 => Ok(Self {
                speculation: Speculation::Dflash2,
                ..self
            }),
            SpeculationMode::Dflash2 => Err(missing("dflash2", "DFlash2 drafter")),
        }
    }

    /// The stored MTP depth and the depth the plan uses, when the stored one is above [`MAX_VERIFIED`] and so is
    /// capped; `None` otherwise.
    pub fn capped_depth(&self) -> Option<(u8, usize)> {
        let stored = self.draft_depth.filter(|_| self.speculation == Speculation::Mtp)?;
        (usize::from(stored) > MAX_VERIFIED).then_some((stored, MAX_VERIFIED))
    }

    /// The attention cache format a sequence takes unless the settings select one: BF16 for the unquantized model,
    /// NVFP4 for every quantized one (`ArtifactProfile.kvFormat`).
    pub fn kv_format(&self) -> KvFormat {
        if self.quantization == Quantization::Bf16 {
            KvFormat::Bf16
        } else {
            KvFormat::Nvfp4
        }
    }

    /// Drafts per verification: the stored MTP depth, else 2 for Q3 and 4 for every other pure artifact; a mixed
    /// artifact must store its depth (`ArtifactProfile.draftLength`). DFlash2 verifies the first 6 of a block's 7
    /// drafts. At most [`MAX_VERIFIED`], the most drafts one verification checks: a stored depth above it is valid
    /// metadata, and the plan sizes everything for the depth drafting can use. Zero without a drafter.
    pub fn speculative_depth(&self) -> Result<usize, PlanError> {
        match self.speculation {
            Speculation::None => Ok(0),
            Speculation::Dflash2 => Ok(6),
            Speculation::Mtp => match (self.draft_depth, self.quantization) {
                (Some(depth), _) => Ok(usize::from(depth).min(MAX_VERIFIED)),
                (None, Quantization::Mixed) => Err(PlanError::Inventory(
                    "a mixed artifact stores no MTP draft depth (a composite can supply one)".to_string(),
                )),
                (None, Quantization::Q3) => Ok(2),
                (None, _) => Ok(4),
            },
        }
    }

    /// Whether the load places the named object on the device (`CompactWeightLoader.uploads`): the MTP layer and
    /// the draft head only for MTP, the DFlash2 drafter's weights only for DFlash2.
    pub fn uploads(&self, name: &str) -> bool {
        if name.starts_with("mtp/") || name.starts_with("text/draft_head") {
            return self.speculation == Speculation::Mtp;
        }
        if name.starts_with("dflash2/") {
            return self.speculation == Speculation::Dflash2 && name != "dflash2/config";
        }
        true
    }
}

fn is_companion(name: &str) -> bool {
    name.ends_with(".suh") || name.ends_with(".svh") || name.ends_with(".segments")
}

/// The family and compression of a registered linear format, if `(format, layout)` is one.
fn registered(format: WeightFormat, layout: WeightLayout) -> Option<(Quantization, bool)> {
    match (format, layout) {
        (WeightFormat::Q3G64Fp16 | WeightFormat::Q4G64Fp16 | WeightFormat::Q5G64Fp16, WeightLayout::RowSplitK128V1) => {
            Some((Quantization::Q3, false))
        }
        (WeightFormat::Q3G64Fp16, WeightLayout::RowSplitP2e2V1) => Some((Quantization::Q3, true)),
        (WeightFormat::Nvfp4, WeightLayout::RowSplitK128V1) => Some((Quantization::Nvfp4, false)),
        (WeightFormat::Nvfp4, WeightLayout::RowSplitK128Sd4V1) => Some((Quantization::Nvfp4, true)),
        (WeightFormat::Bf16, WeightLayout::ContiguousLeV1) => Some((Quantization::Bf16, false)),
        (WeightFormat::Trellis, WeightLayout::TrellisTile16V1) => Some((Quantization::Trellis, false)),
        _ => None,
    }
}
