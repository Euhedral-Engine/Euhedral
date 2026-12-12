//! The model's device tensors, found by layer and role, and the names the artifact stores them under.

use std::sync::Arc;

use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_edrl::{TensorDataType, WeightFormat, WeightLayout};

/// A layer of the model. The decoder layers count from 0; the MTP layer follows them (index 64 in the 64-layer
/// model, as its KV cache does); the tensors that belong to no layer (embedding, heads, final norm, the MTP stem)
/// take [`LayerIndex::GLOBAL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LayerIndex(pub u16);

impl LayerIndex {
    /// The tensors that belong to no layer.
    pub const GLOBAL: LayerIndex = LayerIndex(u16::MAX);
}

/// The vector a norm layer scales by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum NormKind {
    Input,
    PostAttention,
    /// The attention queries' norm.
    Query,
    /// The attention keys' norm.
    Key,
    /// The GDN output norm.
    Gdn,
    Final,
}

/// The tensors of the MTP stem, which belong to no decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum MtpRole {
    InputProjection,
    EmbeddingNorm,
    HiddenNorm,
    FinalNorm,
}

/// The tensors of the DFlash2 drafter. The ones of its layers take the drafter's layer index as their
/// [`LayerIndex`]; the others belong to no layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DrafterRole {
    /// The projection of the concatenated taps to the hidden width.
    Fc,
    HiddenNorm,
    FinalNorm,
    SelectorHidden,
    SelectorPredecessor,
    SelectorSuccessor,
    InputNorm,
    PostAttentionNorm,
    Query,
    KeyValue,
    Output,
    QueryNorm,
    KeyNorm,
    GateUp,
    Down,
    AttentionConvBase,
    AttentionConvProjection,
    MlpConvBase,
    MlpConvProjection,
}

/// What a tensor is for within its layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// The attention query and key rows.
    QueryKey,
    /// The attention gate and value rows.
    GateValue,
    /// The GDN query and key rows.
    Qk,
    /// The GDN value and z rows.
    ValueZ,
    GdnA,
    GdnB,
    /// The output projection of the attention or GDN mixer.
    Out,
    GateUp,
    Down,
    Norm(NormKind),
    /// The GDN decay base.
    ALog,
    /// The GDN time-step bias.
    DtBias,
    /// The GDN convolution kernel.
    Convolution,
    LmHead,
    DraftHead,
    DraftTokenIds,
    Embedding,
    Mtp(MtpRole),
    Dflash2(DrafterRole),
}

/// The three companions of a trellis object, which stay on the device with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrellisParts {
    /// The input scale vectors, one row per segment.
    pub suh: DevicePtr,
    /// The output scale vector.
    pub svh: DevicePtr,
    /// The segment ends as the device reads them.
    pub segments: DevicePtr,
    /// The segment ends, known on the host from the artifact: strictly increasing multiples of 128, the last `n`.
    pub segment_ends: Arc<[u32]>,
    /// Rows of `suh`: the segment count.
    pub suh_rows: u64,
}

/// Where a tensor's bytes are held, and so what its pointer addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residence {
    /// In the device arena: the pointer is a device address.
    Device,
    /// In pinned host memory, read in place over the bus: the pointer is the device address of the host bytes.
    Mapped,
    /// In pinned host memory, at `offset` of the host arena, copied to the device before use.
    Host { offset: u64 },
    /// In the artifact file, at `file_offset`, read through the disk window.
    Disk { file_offset: u64 },
}

/// One tensor: where it is, how it is stored, and what goes with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightRef {
    /// The artifact's name for the tensor (the name of the half for a split MTP projection).
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: TensorDataType,
    pub format: WeightFormat,
    pub layout: WeightLayout,
    /// The address a kernel reads the tensor at; for a tensor that is not [`Residence::Device`] or
    /// [`Residence::Mapped`], the address of nothing a kernel may read yet.
    pub ptr: DevicePtr,
    pub bytes: u64,
    /// Where the bytes are held. The stages read `ptr` as it is until staged weights are routed.
    pub residence: Residence,
    /// The companions of a trellis object.
    pub trellis: Option<TrellisParts>,
}

/// The key of the object an artifact tensor name stands for, for a model of `layers` decoder layers; `None` for a
/// name that is not an object (a companion, or a name the engine does not know).
///
/// The MTP layer's tensors take [`LayerIndex`]`(layers)` and the roles of a base layer. Its attention projection
/// is stored packed (`query_key_gate_value`); [`split_mtp_pack`] names its two halves.
pub fn object_key(name: &str, layers: usize) -> Option<(LayerIndex, Role)> {
    let global = LayerIndex::GLOBAL;
    match name {
        "text/token_embedding" => return Some((global, Role::Embedding)),
        "text/output_head" => return Some((global, Role::LmHead)),
        "text/draft_head" => return Some((global, Role::DraftHead)),
        "text/draft_head_token_ids" => return Some((global, Role::DraftTokenIds)),
        "text/final_norm" => return Some((global, Role::Norm(NormKind::Final))),
        "mtp/input_projection" => return Some((global, Role::Mtp(MtpRole::InputProjection))),
        "mtp/embedding_norm" => return Some((global, Role::Mtp(MtpRole::EmbeddingNorm))),
        "mtp/hidden_norm" => return Some((global, Role::Mtp(MtpRole::HiddenNorm))),
        "mtp/final_norm" => return Some((global, Role::Mtp(MtpRole::FinalNorm))),
        _ => {}
    }
    if let Some(rest) = name.strip_prefix("dflash2/") {
        return drafter_key(rest);
    }
    let (layer, rest) = if let Some(rest) = name.strip_prefix("mtp/layer/") {
        (LayerIndex(u16::try_from(layers).ok()?), rest)
    } else {
        let rest = name.strip_prefix("text/layers/")?;
        let (index, rest) = rest.split_once('/')?;
        (LayerIndex(index.parse().ok()?), rest)
    };
    let role = match rest {
        "input_norm" => Role::Norm(NormKind::Input),
        "post_attention_norm" => Role::Norm(NormKind::PostAttention),
        "mlp/gate_up" => Role::GateUp,
        "mlp/down" => Role::Down,
        "attention/query_key" => Role::QueryKey,
        "attention/gate_value" => Role::GateValue,
        "attention/query_norm" => Role::Norm(NormKind::Query),
        "attention/key_norm" => Role::Norm(NormKind::Key),
        "attention/output" | "gdn/output" => Role::Out,
        "gdn/a_log" => Role::ALog,
        "gdn/dt_bias" => Role::DtBias,
        "gdn/convolution" => Role::Convolution,
        "gdn/a_projection" => Role::GdnA,
        "gdn/b_projection" => Role::GdnB,
        "gdn/query_key" => Role::Qk,
        "gdn/value_z" => Role::ValueZ,
        "gdn/norm" => Role::Norm(NormKind::Gdn),
        _ => return None,
    };
    Some((layer, role))
}

/// The key of the drafter object `rest` (its name after `dflash2/`) stands for.
fn drafter_key(rest: &str) -> Option<(LayerIndex, Role)> {
    let global = |role| Some((LayerIndex::GLOBAL, Role::Dflash2(role)));
    match rest {
        "fc" => return global(DrafterRole::Fc),
        "hidden_norm" => return global(DrafterRole::HiddenNorm),
        "final_norm" => return global(DrafterRole::FinalNorm),
        "selector/hidden_projection" => return global(DrafterRole::SelectorHidden),
        "selector/predecessor" => return global(DrafterRole::SelectorPredecessor),
        "selector/successor" => return global(DrafterRole::SelectorSuccessor),
        _ => {}
    }
    let (index, tail) = rest.strip_prefix("layers/")?.split_once('/')?;
    let role = match tail {
        "input_norm" => DrafterRole::InputNorm,
        "post_attention_norm" => DrafterRole::PostAttentionNorm,
        "attention/query" => DrafterRole::Query,
        "attention/key_value" => DrafterRole::KeyValue,
        "attention/output" => DrafterRole::Output,
        "attention/query_norm" => DrafterRole::QueryNorm,
        "attention/key_norm" => DrafterRole::KeyNorm,
        "mlp/gate_up" => DrafterRole::GateUp,
        "mlp/down" => DrafterRole::Down,
        "attention_conv/base" => DrafterRole::AttentionConvBase,
        "attention_conv/projection" => DrafterRole::AttentionConvProjection,
        "mlp_conv/base" => DrafterRole::MlpConvBase,
        "mlp_conv/projection" => DrafterRole::MlpConvProjection,
        _ => return None,
    };
    Some((LayerIndex(index.parse().ok()?), Role::Dflash2(role)))
}

/// The MTP layer's packed attention projection (`query_key_gate_value`): the base layers' query and key rows followed
/// by their gate and value rows. The loader cuts it into two halves of equal rows.
pub const MTP_ATTENTION_PACK: &str = "mtp/layer/attention/query_key_gate_value";

/// The roles of the two halves of [`MTP_ATTENTION_PACK`], in row order.
pub const MTP_PACK_HALVES: [Role; 2] = [Role::QueryKey, Role::GateValue];

pub use euhedral_inference_edrl::{companion_name, trellis_logical};

/// Whether `name` is a trellis companion by its suffix.
pub fn is_companion(name: &str) -> bool {
    [".suh", ".svh", ".segments"]
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

#[cfg(test)]
#[path = "../tests/unit/weights.rs"]
mod tests;
