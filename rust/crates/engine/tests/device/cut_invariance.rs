//! Device invariance tests of prefill cuts: on one engine, a prompt prefilled under any plan of chunks that start on
//! the cache's 256-token grid leaves the same state, bit for bit, as under the stated chunk alone. Each prompt ends in
//! a tail of 1, 8, 9, 64, 65, 127 or 128 rows past its last grid mark; each plan cuts it there or not, with the drafter
//! on, and the test compares the generated tokens, every attention layer's cache rows, every GDN state and the
//! drafter's state (the DFlash2 rings, or the MTP layer's cache rows) after 16 tokens. The trellis artifact runs at a
//! chunk above and at one below its tensor-core row limit, which select different prompt routes.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(clippy::print_stdout, reason = "a test says why it skipped")]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O and waiting calls: a test waits on hand-offs and the device"
)]

use crate::typed;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::common;
use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, QuantumEvent, Speculation,
};
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_model::state::kv::KvCache;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{
    Auto, ByteSize, GdnPromptRecurrence, KvFormat, ModelSettings, Settings, SingleTermMask,
};
use typed::Typed;

/// The longest a device test waits for one hand-off; past it the test fails.
const WAIT: Duration = Duration::from_secs(20 * 60);
/// Rows of a page of the caches.
const PAGE: usize = 256;
/// Tokens each request generates.
const GENERATED: u32 = 16;
/// The rows of each prompt before its tail: nine whole pages, past DFlash2's 2048-row window and off the 512-row grid.
/// At 2560 (a multiple of 512) the reference cuts the tail on its own, so it no longer meets the plans' separate tail.
const BODY: usize = 2304;
/// The rows each prompt has past its last grid mark.
const TAILS: [usize; 7] = [1, 8, 9, 64, 65, 127, 128];

/// The plans compared with the stated chunk's own cuts, for a stated `chunk` (a multiple of 512): the sizes of the
/// first chunks, each starting on the grid, the stated chunk after them. Each cuts the tail off alone: in chunks of
/// `chunk`, of half of it, and in chunks of `chunk` after one of 256 rows.
fn plans(chunk: usize) -> [Vec<usize>; 3] {
    [
        up_to_body(&[], chunk),
        up_to_body(&[], chunk / 2),
        up_to_body(&[256], chunk),
    ]
}

/// `first` and then chunks of `size` up to the body's end.
fn up_to_body(first: &[usize], size: usize) -> Vec<usize> {
    let mut plan = first.to_vec();
    while plan.iter().sum::<usize>() < BODY {
        let left = BODY - plan.iter().sum::<usize>();
        plan.push(size.min(left));
    }
    plan
}

/// The plans of the chunked recurrence, whose chunks are 16 rows: every cut after the first on the 16-row grid and
/// off the 256-row one, in chunks of `chunk` after a first cut of 16, of 1,008, and of 112 and 528 rows.
fn chunked_plans(chunk: usize) -> [Vec<usize>; 3] {
    [
        up_to_body(&[16], chunk),
        up_to_body(&[1008], chunk),
        up_to_body(&[112, 528], chunk / 2),
    ]
}

struct Listener {
    tokens: Arc<Mutex<Vec<u32>>>,
    done: Option<Arc<Handoff<GenerationOutcome>>>,
}

impl GenerationListener for Listener {
    fn prefill_done(&mut self, _at: Instant) {}
    fn token(&mut self, id: u32, _at: Instant) {
        self.tokens.lock().unwrap().push(id);
    }
    fn quantum(&mut self, _event: QuantumEvent) {}
    fn finished(&mut self, outcome: GenerationOutcome) {
        self.done.take().unwrap().send(outcome);
    }
}

/// What a request left: its tokens, the committed rows of each attention layer's cache, each GDN state, and the
/// drafter's state (the DFlash2 rings, or the committed rows of the MTP layer's cache).
#[derive(PartialEq, Eq)]
struct Left {
    tokens: Vec<u32>,
    kv: Vec<Vec<Vec<u8>>>,
    gdn: Vec<Vec<u8>>,
    drafter: Vec<Vec<u8>>,
}

/// The committed rows of each layer of `cache`, keys then values, one vector per layer.
fn rows_of(cache: &KvCache, lane: &Typed) -> Vec<Vec<Vec<u8>>> {
    let committed = cache.committed() as usize;
    let plane = cache.plane_page_bytes() as usize;
    let row = plane / PAGE;
    (0..cache.layers())
        .map(|layer| {
            cache
                .pages(layer)
                .take(committed.div_ceil(PAGE))
                .enumerate()
                .flat_map(|(page, ptr)| {
                    let bytes = lane.download(ptr, 2 * plane);
                    let rows = (committed - page * PAGE).min(PAGE);
                    (0..rows)
                        .map(|at| {
                            let mut both = bytes[at * row..(at + 1) * row].to_vec();
                            both.extend_from_slice(&bytes[plane + at * row..plane + (at + 1) * row]);
                            both
                        })
                        .collect::<Vec<_>>()
                })
                .collect()
        })
        .collect()
}

fn run(runtime: &EngineRuntime, lane: &Arc<Typed>, prompt: &[u32], plan: &[usize]) -> Left {
    runtime.cut_plan_for_tests(plan);
    let done = Handoff::new();
    let tokens = Arc::new(Mutex::new(Vec::new()));
    runtime
        .generate(GenerationRequest {
            prompt: prompt.to_vec(),
            max_tokens: GENERATED,
            stop_tokens: Vec::new(),
            speculation: Speculation::Artifact,
            sampling: SamplingConfig::greedy(0),
            constraint: None,
            listener: Box::new(Listener {
                tokens: Arc::clone(&tokens),
                done: Some(Arc::clone(&done)),
            }),
        })
        .expect("the request is admitted");
    let outcome = done.wait(WAIT).expect("the generation reports");
    assert_eq!(outcome.reason, FinishReason::Length);
    let layers = runtime.config().layer_kinds.len();
    let lane = Arc::clone(lane);
    let (kv, gdn, drafter) = runtime
        .inspect_sequence(move |sequence| {
            let kv = rows_of(&sequence.kv, &lane);
            let gdn = (0..layers)
                .filter_map(|layer| sequence.device.gdn.layer(layer))
                .flat_map(|state| [state.convolution(), state.recurrent()])
                .map(|buffer| lane.download(buffer.ptr(), buffer.bytes()))
                .collect();
            let drafter = match (&sequence.mtp_kv, sequence.device.scratch.drafter()) {
                (Some(mtp), _) => rows_of(mtp, &lane).concat(),
                (None, Some(drafter)) => (0..drafter.layers())
                    .flat_map(|layer| [drafter.ring_keys(layer), drafter.ring_values(layer)])
                    .map(|ring| lane.download(ring, drafter.ring_bytes() as usize))
                    .collect(),
                (None, None) => panic!("the engine drafts"),
            };
            (kv, gdn, drafter)
        })
        .expect("the generation gave the sequence back");
    let tokens = tokens.lock().unwrap().clone();
    Left {
        tokens,
        kv,
        gdn,
        drafter,
    }
}

/// The first part of `a` and `b` that differs, by name, or `None` when they are bit-equal.
fn first_difference(a: &Left, b: &Left) -> Option<String> {
    if a.tokens != b.tokens {
        return Some(format!("tokens {:?} and {:?}", a.tokens, b.tokens));
    }
    for (layer, (x, y)) in a.kv.iter().zip(&b.kv).enumerate() {
        if let Some(row) = x.iter().zip(y).position(|(p, q)| p != q) {
            return Some(format!("attention cache {layer}, row {row}"));
        }
    }
    if let Some(state) = a.gdn.iter().zip(&b.gdn).position(|(x, y)| x != y) {
        return Some(format!("GDN state {state} (convolution and recurrent alternate)"));
    }
    if let Some(part) = a.drafter.iter().zip(&b.drafter).position(|(x, y)| x != y) {
        return Some(format!("drafter state {part}"));
    }
    (a != b).then(|| "the shapes of the state".to_string())
}

/// A prompt of `length` tokens, the same first tokens at every length.
fn prompt_of(length: usize) -> Vec<u32> {
    (0..length)
        .map(|index| {
            let mixed = ((index % 37) as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (index as u64 / 37);
            1000 + (mixed >> 33) as u32 % 50_000
        })
        .collect()
}

/// Runs the prompts of `tails` under every plan of `chunk` on an engine of `artifact_key` with the single-term mask
/// `single_term`, asserts each plan leaves the state of the stated chunk's own cuts, and returns what the first tail's
/// prompt left under them (`None` when the test skips).
fn assert_cut_invariant(artifact_key: &str, chunk: usize, single_term: &str, tails: &[usize]) -> Option<Left> {
    assert_cut_invariant_in(
        artifact_key,
        chunk,
        single_term,
        tails,
        Auto::Auto,
        GdnPromptRecurrence::Rows,
    )
}

/// [`assert_cut_invariant`] over an attention cache of `format`.
fn assert_cut_invariant_in(
    artifact_key: &str,
    chunk: usize,
    single_term: &str,
    tails: &[usize],
    format: Auto<KvFormat>,
    route: GdnPromptRecurrence,
) -> Option<Left> {
    let library = test_support::require_property("euhedral.cuda.library")?;
    let artifact = test_support::require_property(artifact_key)?;
    let artifact = PathBuf::from(artifact);
    if !artifact.is_file() {
        println!("skipped: {artifact_key} names no file");
        return None;
    }
    let mut settings = Settings::with_model(ModelSettings {
        artifact,
        name: "test".to_string(),
    });
    settings.context.max_tokens = 8192;
    settings.context.kv_cache_format = format;
    settings.batching.prefill_chunk_tokens = Auto::Value(chunk as u32);
    settings.batching.max_sequences = 1;
    settings.prefix_cache.size = ByteSize(0);
    settings.kernels.graphs.captures_per_view = 8;
    settings.kernels.nvfp4_single_term = SingleTermMask::parse(single_term).unwrap();
    settings.kernels.gdn_prompt_recurrence = Auto::Value(route);
    let (_card, runtime) = common::engine(&settings, &PathBuf::from(library));
    let lane = Arc::new(Typed::plain(runtime.library(), 1, 4));
    let mut failures = Vec::new();
    let mut first = None;
    for &tail in tails {
        let prompt = prompt_of(BODY + tail);
        let reference = run(&runtime, &lane, &prompt, &[]);
        assert_eq!(reference.tokens.len(), GENERATED as usize);
        let compared = match route {
            GdnPromptRecurrence::Rows => plans(chunk),
            GdnPromptRecurrence::Chunked => chunked_plans(chunk),
        };
        for plan in compared {
            if let Some(difference) = first_difference(&reference, &run(&runtime, &lane, &prompt, &plan)) {
                failures.push(format!("chunk {chunk}, tail {tail}, plan {plan:?}: {difference}"));
            }
        }
        first.get_or_insert(reference);
    }
    // The engine serves other tests after this one.
    runtime.cut_plan_for_tests(&[]);
    assert!(
        failures.is_empty(),
        "cuts on the grid changed the state:\n{}",
        failures.join("\n")
    );
    first
}

#[test]
#[ignore = "needs a GPU, the native library and the DFlash2 artifact"]
fn a_dflash2_prompts_state_and_tokens_are_the_same_under_every_cut_on_the_grid() {
    assert_cut_invariant("euhedral.qwen.dflash2-artifact", 2048, "none", &TAILS);
}

/// An FP8 cache stores each token's codes and scales from that token's values alone, and a chunk's keys are read from
/// the cache: the rows and tokens stay bit-equal under every cut.
#[test]
#[ignore = "needs a GPU, the native library and the DFlash2 artifact"]
fn a_dflash2_prompts_state_and_tokens_are_the_same_under_every_cut_on_the_grid_of_an_fp8_cache() {
    assert_cut_invariant_in(
        "euhedral.qwen.dflash2-artifact",
        2048,
        "none",
        &TAILS,
        Auto::Value(KvFormat::Fp8),
        GdnPromptRecurrence::Rows,
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn an_mtp_prompts_state_and_tokens_are_the_same_under_every_cut_on_the_grid_of_an_fp8_cache() {
    assert_cut_invariant_in(
        "euhedral.qwen.rco-artifact",
        2048,
        "none",
        &TAILS,
        Auto::Value(KvFormat::Fp8),
        GdnPromptRecurrence::Rows,
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn an_mtp_prompts_state_and_tokens_are_the_same_under_every_cut_on_the_grid() {
    assert_cut_invariant("euhedral.qwen.rco-artifact", 2048, "none", &TAILS);
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn an_mtp_prompts_state_and_tokens_are_the_same_under_every_cut_on_the_grid_of_a_short_chunk() {
    assert_cut_invariant("euhedral.qwen.rco-artifact", 512, "none", &TAILS);
}

/// The NVFP4 linears of the DFlash2 artifact's decoder layers run single-term under the mask: the prompt leaves a
/// different state than under the default, and under every cut of the grid each stays bit-equal to its own reference.
#[test]
#[ignore = "needs a GPU, the native library and the DFlash2 artifact"]
fn a_dflash2_prompts_state_is_the_same_under_every_cut_with_single_term_mlp_linears_and_differs_from_two_terms() {
    let Some(two_terms) = assert_cut_invariant("euhedral.qwen.dflash2-artifact", 2048, "none", &TAILS[..1]) else {
        return;
    };
    let one_term = assert_cut_invariant("euhedral.qwen.dflash2-artifact", 2048, "mlp@22-63", &TAILS)
        .expect("the artifact was there a moment ago");
    assert!(
        first_difference(&two_terms, &one_term).is_some(),
        "the mask left the prompt's state bit-equal to two terms: no linear ran single-term"
    );
}

/// The chunked recurrence's chunks are 16 rows from the prompt's first row: a cut on that grid, off the cache's 256-row
/// one, and a prompt ending mid-chunk leave the state, the rows and the tokens bit-equal to the stated chunk's own cuts.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn an_mtp_prompts_state_and_tokens_are_the_same_under_every_cut_on_the_16_row_grid_with_the_chunked_recurrence() {
    assert_cut_invariant_in(
        "euhedral.qwen.rco-artifact",
        2048,
        "none",
        &TAILS,
        Auto::Auto,
        GdnPromptRecurrence::Chunked,
    );
}
