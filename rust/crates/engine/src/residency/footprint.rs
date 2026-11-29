//! What the sequence state costs on the device: the KV pages, the GDN state and the rest of a sequence's buffers.

use euhedral_inference_cuda::launch::attention::prefill_partials_bytes as kernel_partials_bytes;
use euhedral_inference_settings::KvFormat;

use crate::model::{ModelConfig, Speculation};
use crate::residency::planner::ResidencyPlan;
use crate::state::attention::{DRAFT_TOKEN_SLOTS, DrafterBuffers};

/// Tokens in one KV page.
pub const PAGE_TOKENS: u64 = 256;

/// Rows `GdnState.speculative` allocates at least, however few are verified.
pub const MINIMUM_VERIFY_ROWS: u64 = 8;

/// The device bytes of one selected row: its 8-byte key.
const SELECTION_KEY_BYTES: u64 = 8;

/// Most rows of a draft quantum (MTP catch-up) that run on the decode row twins.
pub const DRAFT_TWIN_ROWS: u64 = 8;

/// Split areas of one decode row's attention scratch, and the floats of each (`AttentionStates`).
const DECODE_SPLITS: u64 = 64;
const DECODE_SPLIT_FLOATS: u64 = 258;

/// Bytes of one 256-value head row: NVFP4 packs 128 code bytes and 16 scale bytes, FP8 holds 256 code bytes and 16
/// scale bytes (one per 16 values), BF16 the 256 values as computed.
pub fn head_row_bytes(format: KvFormat) -> u64 {
    match format {
        KvFormat::Nvfp4 => 144,
        KvFormat::Fp8 => 272,
        KvFormat::Bf16 => 512,
    }
}

/// Bytes of one plane (K or V) of one page of `kv_width`-wide rows.
pub fn plane_page_bytes(kv_width: u64, format: KvFormat) -> u64 {
    PAGE_TOKENS * head_row_bytes(format) * (kv_width / 256)
}

/// Bytes of one cache page of a full-attention layer: its K plane then its V plane.
pub fn page_bytes(config: &ModelConfig, format: KvFormat) -> u64 {
    2 * plane_page_bytes(config.kv_width() as u64, format)
}

/// Pages that hold `tokens` positions.
pub fn pages_for(tokens: u64) -> u64 {
    tokens.div_ceil(PAGE_TOKENS)
}

/// KV bytes of one sequence of `tokens` positions in `format`, in whole pages.
pub fn kv_bytes(config: &ModelConfig, tokens: u64, format: KvFormat) -> u64 {
    config.attention_layers() as u64 * pages_for(tokens) * page_bytes(config, format)
}

/// GDN state of every GDN layer (recurrent and convolution), its verification checkpoint and its row buffers at
/// `verified_rows` rows, at least [`MINIMUM_VERIFY_ROWS`]. With 0 rows there is
/// no verification: only the state itself, no checkpoint and no row buffers.
pub fn gdn_bytes(config: &ModelConfig, verified_rows: u64) -> u64 {
    let layers = config.gdn_layers() as u64;
    let query_key = config.gdn_query_key_width() as u64;
    let value = config.gdn_value_width() as u64;
    let convolved = query_key + value;
    let convolution = convolved * (config.linear_conv_kernel_dim as u64 - 1) * 2;
    let recurrent = config.linear_num_value_heads as u64
        * config.linear_key_head_dim as u64
        * config.linear_value_head_dim as u64
        * 4;
    if verified_rows == 0 {
        // No verification: the state allocates no checkpoint and no row buffers.
        return layers * (recurrent + convolution);
    }
    let rows = verified_rows.max(MINIMUM_VERIFY_ROWS);
    let heads = config.linear_num_value_heads as u64;
    let verification = recurrent
        + convolution
        + rows * query_key * 2
        + rows * 2 * value * 2
        + 2 * rows * heads * 4
        + rows * convolved * 2
        + rows * value * 2;
    layers * (recurrent + convolution + verification)
}

/// Bytes of the split-KV decode scratch for `rows` rows of `query_heads` heads.
pub fn decode_scratch_bytes(query_heads: u64, rows: u64) -> u64 {
    query_heads * rows * DECODE_SPLITS * DECODE_SPLIT_FLOATS * 4
}

/// Bytes of the folded prefill attention's state of a sequence whose prompt quanta have up to `rows` rows, with
/// relaxed or `exact_numerics`: the same on every device. 0 where the fold can never run.
pub fn prefill_partials_bytes(config: &ModelConfig, rows: u64, exact_numerics: bool) -> u64 {
    kernel_partials_bytes(
        rows.min(u64::from(u32::MAX)) as u32,
        config.num_attention_heads as u32,
        config.num_key_value_heads as u32,
        exact_numerics,
    )
}

/// Bytes of the draft token buffer of a drafting sequence (`AttentionScratch`): one int32 per slot.
const DRAFT_TOKENS_BYTES: u64 = 4 * DRAFT_TOKEN_SLOTS;

/// What one more sequence needs on the device beyond its attention KV, as `SequenceState::allocate` allocates it for a
/// sequence that verifies `verified_rows` rows (0 when it does not draft):
/// - the GDN state ([`gdn_bytes`]);
/// - the decode scratch for the most rows it runs, more when it drafts (the catch-up on the decode row twins);
/// - its selection pool: one key word per verified row (at least one), in as many selections as a step has quanta
///   that select (the drafts and two more, at least two);
/// - when it drafts: `seed_rows` draft seed rows (a prefill chunk's, at least [`MINIMUM_VERIFY_ROWS`]), the recursion
///   hidden, the draft token buffer and the MTP layer's cache for `context_tokens`.
pub fn extra_sequence_bytes(
    config: &ModelConfig,
    format: KvFormat,
    context_tokens: u64,
    verified_rows: u64,
    drafts: bool,
    seed_rows: u64,
) -> u64 {
    let scratch_rows = if drafts {
        verified_rows.max(DRAFT_TWIN_ROWS)
    } else {
        verified_rows.max(1)
    };
    let selections = if drafts { (verified_rows + 1).max(2) } else { 2 };
    let mut total = gdn_bytes(config, verified_rows)
        + decode_scratch_bytes(config.num_attention_heads as u64, scratch_rows)
        + selections * verified_rows.max(1) * SELECTION_KEY_BYTES;
    if !drafts {
        return total;
    }
    let seed_rows = seed_rows.max(MINIMUM_VERIFY_ROWS);
    let hidden = config.hidden_size as u64;
    total += seed_rows * hidden * 2 + hidden * 2 + DRAFT_TOKENS_BYTES;
    // The MTP layer is one full-attention layer's cache.
    total += mtp_cache_bytes(config, format, context_tokens);
    total
}

/// The device bytes of the MTP layer's cache for `context_tokens`: one full-attention layer's pages. The drafting
/// sequence allocates them as its context grows, up to this.
pub fn mtp_cache_bytes(config: &ModelConfig, format: KvFormat, context_tokens: u64) -> u64 {
    pages_for(context_tokens) * page_bytes(config, format)
}

/// What the first sequence needs beyond its attention KV when it is allocated: [`extra_sequence_bytes`] without the
/// MTP layer's cache ([`mtp_cache_bytes`]). The runtime reserve pays for it.
pub fn first_state_bytes(
    config: &ModelConfig,
    format: KvFormat,
    verified_rows: u64,
    drafts: bool,
    seed_rows: u64,
) -> u64 {
    // The cache is the one term that depends on the context: with none, extra_sequence_bytes has none of it.
    extra_sequence_bytes(config, format, 0, verified_rows, drafts, seed_rows)
}

/// The device bytes the first sequence's state takes beyond its cache when it is allocated: what
/// `ResidencyPlan::extra_sequence_bytes` is for each one beyond it, without the MTP layer's cache
/// ([`mtp_cache_bytes_of`]). The runtime reserve pays for it.
pub fn first_sequence_bytes(plan: &ResidencyPlan, config: &ModelConfig) -> u64 {
    first_state_bytes(
        config,
        plan.kv_format,
        plan.verified_rows(),
        plan.drafts_with() == Speculation::Mtp,
        plan.rows.rows,
    ) + drafter_bytes(config, plan.profile.speculation, plan.draft_depth, plan.rows.rows)
        + plan.prefill_partials_bytes
}

/// What a sequence that drafts with the DFlash2 drafter holds beyond what a plain sequence does (0 for any other
/// drafter): the tap rows of the most rows of a base quantum (`tap_rows`, a prefill chunk's at least a verification's),
/// the key/value rings, the draft token buffer, one seed row and the recursion hidden, and the selection keys of the
/// drafts and the step's quanta that select ([`extra_sequence_bytes`] counts two).
pub fn drafter_bytes(config: &ModelConfig, speculation: Speculation, draft_depth: usize, tap_rows: u64) -> u64 {
    let (Speculation::Dflash2, Some(drafter), true) = (speculation, &config.dflash2, draft_depth > 0) else {
        return 0;
    };
    let verified_rows = 1 + draft_depth as u64;
    let hidden = config.hidden_size as u64;
    DrafterBuffers::bytes(drafter, tap_rows.max(verified_rows).max(MINIMUM_VERIFY_ROWS))
        + DRAFT_TOKENS_BYTES
        + 2 * hidden * 2
        + (verified_rows + 1) * verified_rows * SELECTION_KEY_BYTES
}

/// The MTP layer's cache of the plan's first sequence at `max_context_tokens`: 0 without a drafter. The runtime
/// reserve pays for it.
pub fn mtp_cache_bytes_of(plan: &ResidencyPlan, config: &ModelConfig) -> u64 {
    if plan.drafts_with() == Speculation::Mtp {
        mtp_cache_bytes(config, plan.kv_format, plan.max_context_tokens as u64)
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_head_row_costs_its_codes_and_scales() {
        // 256 E4M3 codes and 16 scale bytes.
        assert_eq!(head_row_bytes(KvFormat::Fp8), 256 + 16);
        // 128 packed code bytes and 16 scale bytes.
        assert_eq!(head_row_bytes(KvFormat::Nvfp4), 128 + 16);
        assert_eq!(head_row_bytes(KvFormat::Bf16), 512);
    }

    #[test]
    fn a_plane_page_is_its_tokens_times_the_rows_of_every_kv_head() {
        // Four KV heads of 256 values.
        assert_eq!(plane_page_bytes(1024, KvFormat::Fp8), PAGE_TOKENS * 272 * 4);
        assert!(plane_page_bytes(1024, KvFormat::Nvfp4) < plane_page_bytes(1024, KvFormat::Fp8));
        assert!(plane_page_bytes(1024, KvFormat::Fp8) < plane_page_bytes(1024, KvFormat::Bf16));
    }
}
