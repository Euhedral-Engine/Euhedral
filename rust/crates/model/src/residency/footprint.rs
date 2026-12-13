//! What the sequence state costs on the device for a model: the KV pages, the GDN state and the rest of a sequence's
//! buffers.

use euhedral_inference_cuda::launch::attention::prefill_partials_bytes as kernel_partials_bytes;
use euhedral_inference_settings::KvFormat;

use super::layout::{
    DRAFT_TOKENS_BYTES, DRAFT_TWIN_ROWS, MINIMUM_VERIFY_ROWS, decode_scratch_bytes, pages_for, plane_page_bytes,
};
use crate::config::{ModelConfig, Speculation};
use crate::dflash2::Dflash2Config;

/// The device bytes of one selected row: its 8-byte key.
const SELECTION_KEY_BYTES: u64 = 8;

/// Bytes of one cache page of a full-attention layer: its K plane then its V plane.
pub fn page_bytes(config: &ModelConfig, format: KvFormat) -> u64 {
    2 * plane_page_bytes(config.kv_width() as u64, format)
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

/// Bytes of one layer's ring of keys (or of values) of the DFlash2 drafter: the window's rows of the key/value width,
/// BF16.
pub fn drafter_ring_bytes(config: &Dflash2Config) -> u64 {
    (config.sliding_window * config.kv_width() * 2) as u64
}

/// Bytes the DFlash2 drafter's buffers hold for `tap_rows` tap rows: the tap rows and the key and value rings of every
/// layer.
pub fn drafter_buffer_bytes(config: &Dflash2Config, tap_rows: u64) -> u64 {
    tap_rows * config.tap_width() as u64 * 2 + 2 * config.layers as u64 * drafter_ring_bytes(config)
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
    drafter_buffer_bytes(drafter, tap_rows.max(verified_rows).max(MINIMUM_VERIFY_ROWS))
        + DRAFT_TOKENS_BYTES
        + 2 * hidden * 2
        + (verified_rows + 1) * verified_rows * SELECTION_KEY_BYTES
}
