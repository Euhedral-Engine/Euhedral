//! The DFlash2 drafter's configuration: the words of the artifact's `dflash2/config` object, read on the host, and the
//! limits the drafter's kernels put on them (`DFlash2Config`).

use crate::config::ModelConfig;
use crate::error::PlanError;

/// The artifact's name for the drafter's configuration object.
pub const CONFIG_OBJECT: &str = "dflash2/config";

/// The version of the configuration words the engine reads.
const VERSION: i32 = 1;

/// Words before the tap layers: the version, 16 dimensions and the tap count.
const FIXED_WORDS: usize = 18;

/// The head dimension the drafter's attention kernels run.
pub const HEAD_DIM: usize = 128;

/// The sliding window the drafter's ring holds at most.
pub const MAX_WINDOW: usize = 2048;

/// The selector's candidate count per row (the top-k kernel's width).
pub const SELECTOR_TOP_K: usize = 16;

/// The selector's rank, at most (the select kernel's block width).
pub const MAX_SELECTOR_RANK: usize = 1024;

/// Query rows times query heads per KV head the attention kernel holds in one tile.
pub const MAX_ATTENTION_TILE_ROWS: usize = 32;

/// The drafter's dimensions and taps.
#[derive(Clone, Debug, PartialEq)]
pub struct Dflash2Config {
    pub layers: usize,
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rows of a block: the anchor and the mask rows that draft after it.
    pub block_size: usize,
    pub mask_token: u32,
    pub conv_kernel: usize,
    pub conv_group: usize,
    pub selector_top_k: usize,
    pub selector_rank: usize,
    pub sliding_window: usize,
    pub vocab: usize,
    pub eps: f32,
    pub theta: f32,
    /// The target layers whose output rows the drafter reads, increasing.
    pub taps: Vec<usize>,
}

impl Dflash2Config {
    /// The configuration of the `bytes` of the `dflash2/config` object: little-endian 32-bit words.
    pub fn parse(bytes: &[u8]) -> Result<Self, PlanError> {
        let invalid = |why: String| Err(PlanError::Inventory(why));
        if !bytes.len().is_multiple_of(4) {
            return invalid(format!(
                "'{CONFIG_OBJECT}' holds {} bytes, which is not a whole number of 32-bit words",
                bytes.len()
            ));
        }
        let words: Vec<i32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| i32::from_le_bytes(*word))
            .collect();
        if words.len() < FIXED_WORDS {
            return invalid(format!(
                "'{CONFIG_OBJECT}' holds {} words, at least {FIXED_WORDS} are needed",
                words.len()
            ));
        }
        if words[0] != VERSION {
            return invalid(format!(
                "'{CONFIG_OBJECT}' is version {}, the engine reads {VERSION}",
                words[0]
            ));
        }
        let tap_count = usize::try_from(words[17]).unwrap_or(usize::MAX);
        if words.len() != FIXED_WORDS.saturating_add(tap_count) {
            return invalid(format!(
                "'{CONFIG_OBJECT}' holds {} words for {} taps, expected {}",
                words.len(),
                words[17],
                FIXED_WORDS.saturating_add(tap_count)
            ));
        }
        let size = |index: usize| usize::try_from(words[index]).map_err(|_| negative(index, words[index]));
        let mask_token = u32::try_from(words[8]).map_err(|_| negative(8, words[8]))?;
        let taps = words[FIXED_WORDS..]
            .iter()
            .map(|tap| usize::try_from(*tap).map_err(|_| negative(FIXED_WORDS, *tap)))
            .collect::<Result<Vec<_>, _>>()?;
        let config = Self {
            layers: size(1)?,
            hidden: size(2)?,
            intermediate: size(3)?,
            heads: size(4)?,
            kv_heads: size(5)?,
            head_dim: size(6)?,
            block_size: size(7)?,
            mask_token,
            conv_kernel: size(9)?,
            conv_group: size(10)?,
            selector_top_k: size(11)?,
            selector_rank: size(12)?,
            sliding_window: size(13)?,
            vocab: size(14)?,
            eps: f32::from_bits(words[15] as u32),
            theta: f32::from_bits(words[16] as u32),
            taps,
        };
        config.check_shape()?;
        Ok(config)
    }

    /// Refuses a configuration the drafter's layers cannot be built from.
    fn check_shape(&self) -> Result<(), PlanError> {
        let bad = self.layers == 0
            || self.hidden == 0
            || self.intermediate == 0
            || self.block_size < 2
            || self.taps.is_empty()
            || self.heads == 0
            || self.kv_heads == 0
            || !self.head_dim.is_multiple_of(2)
            || self.head_dim == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || self.conv_kernel == 0
            || self.conv_group == 0
            || !self.hidden.is_multiple_of(self.conv_group);
        if bad {
            return Err(PlanError::Inventory(format!(
                "'{CONFIG_OBJECT}' is not a drafter: {} layers, hidden {}, intermediate {}, {} heads over {} KV heads \
                 of {}, block size {} (at least 2), {} taps, convolution kernel {} in groups of {}",
                self.layers,
                self.hidden,
                self.intermediate,
                self.heads,
                self.kv_heads,
                self.head_dim,
                self.block_size,
                self.taps.len(),
                self.conv_kernel,
                self.conv_group,
            )));
        }
        Ok(())
    }

    /// Refuses a drafter the target or the kernels cannot run: the taps must be increasing layers of the target, the
    /// hidden and vocabulary widths the target's, the mask token inside the vocabulary, the epsilon and the rotary base
    /// finite and positive, and the sizes within what the kernels hold.
    pub fn check_against(&self, target: &ModelConfig) -> Result<(), PlanError> {
        let unsupported = |why: String| Err(PlanError::Unsupported(why));
        if let Some(tap) = self.taps.iter().find(|tap| **tap >= target.num_hidden_layers) {
            return unsupported(format!(
                "a drafter tap reads layer {tap}, the target has {} layers",
                target.num_hidden_layers
            ));
        }
        if self.taps.windows(2).any(|pair| pair[0] >= pair[1]) {
            return unsupported(format!(
                "the drafter's taps {:?} are not strictly increasing",
                self.taps
            ));
        }
        if self.hidden != target.hidden_size || self.vocab != target.vocab_size {
            return unsupported(format!(
                "the drafter's hidden {} and vocabulary {} must be the target's ({} and {})",
                self.hidden, self.vocab, target.hidden_size, target.vocab_size
            ));
        }
        if self.mask_token as usize >= target.vocab_size {
            return unsupported(format!(
                "the drafter's mask token {} is outside the target's vocabulary of {}",
                self.mask_token, target.vocab_size
            ));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return unsupported(format!(
                "the drafter's norm epsilon is {}, it must be finite and above 0",
                self.eps
            ));
        }
        if !self.theta.is_finite() || self.theta <= 0.0 {
            return unsupported(format!(
                "the drafter's rotary base is {}, it must be finite and above 0",
                self.theta
            ));
        }
        if self.head_dim != HEAD_DIM {
            return unsupported(format!(
                "the drafter's head dimension is {}, the kernels run {HEAD_DIM}",
                self.head_dim
            ));
        }
        if self.sliding_window == 0 || self.sliding_window > MAX_WINDOW {
            return unsupported(format!(
                "the drafter's window is {}, the ring holds 1 to {MAX_WINDOW}",
                self.sliding_window
            ));
        }
        let group = self.heads / self.kv_heads;
        if group > 4 || self.block_size * group > MAX_ATTENTION_TILE_ROWS {
            return unsupported(format!(
                "the drafter's {} heads over {} KV heads with {} rows exceed the attention tile of {MAX_ATTENTION_TILE_ROWS} \
                 rows at 4 heads per KV head",
                self.heads, self.kv_heads, self.block_size
            ));
        }
        if self.selector_top_k != SELECTOR_TOP_K || self.selector_rank == 0 || self.selector_rank > MAX_SELECTOR_RANK {
            return unsupported(format!(
                "the drafter's selector takes the top {} at rank {}, the kernels run the top {SELECTOR_TOP_K} at rank \
                 1 to {MAX_SELECTOR_RANK}",
                self.selector_top_k, self.selector_rank
            ));
        }
        if self.vocab < 1024 {
            return unsupported(format!(
                "the drafter's top-k needs a vocabulary of 1024 or more, got {}",
                self.vocab
            ));
        }
        Ok(())
    }

    /// Width of the concatenated tap rows the drafter's input projection reads.
    pub fn tap_width(&self) -> usize {
        self.taps.len() * self.hidden
    }

    /// Width of the attention queries.
    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Width of one of the keys or values.
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Output width of a convolution's projection: a dynamic filter per group, per tap, per half.
    pub fn conv_projection_width(&self) -> usize {
        2 * self.conv_kernel * (self.hidden / self.conv_group)
    }

    /// Rows a block drafts after its anchor.
    pub fn drafts_per_block(&self) -> usize {
        self.block_size - 1
    }
}

fn negative(index: usize, value: i32) -> PlanError {
    PlanError::Inventory(format!(
        "'{CONFIG_OBJECT}' word {index} is {value}, which cannot be negative"
    ))
}

#[cfg(test)]
#[path = "../tests/unit/dflash2.rs"]
mod tests;
