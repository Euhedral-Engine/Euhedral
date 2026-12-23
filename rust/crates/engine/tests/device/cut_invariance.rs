//! Invariance tests of prefill cuts: a prompt prefilled under any plan of chunks that start on the cache's 256-token grid
//! leaves the same state, bit for bit, as under the stated chunk alone. Each prompt ends in a tail of 1, 8, 9, 64, 65,
//! 127 or 128 rows past its last grid mark; each plan cuts it there or not.
//!
//! The rig tests run the plans on the reduced model (layers 0 to 3 of the RCO artifact, see `rig`) under each chunk,
//! cache format and recurrence: after the prompt, two decodes and one draft, they compare the selected tokens, the
//! logits, every attention layer's cache rows, every GDN state and the MTP layer's cache rows. The full-model checks
//! (`on_engine`) run the plans on an engine another module starts, with the drafter on, and compare the generated
//! tokens, the same rows and states, and the drafter's state after 16 tokens.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O and waiting calls: a test waits on hand-offs and the device"
)]

use crate::capture::{Run, Step};
use crate::common;
use crate::rig::{Options, World};
use crate::typed::Typed;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, QuantumEvent, Speculation,
};
use euhedral_inference_engine::stages::QuantumKind;
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_model::state::kv::KvCache;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, GdnPromptRecurrence, KvFormat};

/// The longest a device test waits for one hand-off; past it the test fails.
const WAIT: Duration = Duration::from_secs(20 * 60);
/// Rows of a page of the caches.
const PAGE: usize = 256;
/// Tokens each full-model request generates.
const GENERATED: u32 = 16;
/// The rows of each prompt before its tail: nine whole pages, past DFlash2's 2048-row window and off the 512-row grid.
/// At 2560 (a multiple of 512) the reference cuts the tail on its own, so it no longer meets the plans' separate tail.
const BODY: usize = 2304;
/// The rows each prompt has past its last grid mark.
pub const TAILS: [usize; 7] = [1, 8, 9, 64, 65, 127, 128];

/// The plans of the row-by-row recurrence compared with the stated chunk's own cuts, for a stated `chunk` (a multiple
/// of 512): the sizes of the first chunks, each starting on the grid, the stated chunk after them. Each cuts the tail
/// off alone: in chunks of `chunk`, of half of it, and in chunks of `chunk` after one of 256 rows.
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
/// off the 256-row one, in chunks of `chunk` after a first cut of 16, of `chunk` less 16, and of 112 and half of
/// `chunk` plus 16 rows, then half of `chunk`.
fn chunked_plans(chunk: usize) -> [Vec<usize>; 3] {
    [
        up_to_body(&[16], chunk),
        up_to_body(&[chunk - 16], chunk),
        up_to_body(&[112, chunk / 2 + 16], chunk / 2),
    ]
}

/// The plans of `route` for a `chunk`. A cut above the chunk would be clamped by the engine, which then runs its own
/// cuts instead of the plan's and compares the reference with itself, so such a plan is refused.
fn plans_of(route: GdnPromptRecurrence, chunk: usize) -> [Vec<usize>; 3] {
    let plans = match route {
        GdnPromptRecurrence::Rows => plans(chunk),
        GdnPromptRecurrence::Chunked => chunked_plans(chunk),
    };
    for plan in &plans {
        refuse_cuts_above(plan, chunk);
    }
    plans
}

/// Refuses a plan that has a cut above the engine's `chunk`.
fn refuse_cuts_above(plan: &[usize], chunk: usize) {
    assert!(
        plan.iter().all(|size| *size <= chunk),
        "the plan {plan:?} has a cut above the chunk of {chunk} rows, which the engine clamps"
    );
}

/// What a prompt left: the tokens it selected, the logits it read, the committed rows of each attention layer's cache,
/// each GDN state, and the drafter's state (the DFlash2 rings, or the committed rows of the MTP layer's cache).
#[derive(PartialEq, Eq)]
pub struct Left {
    tokens: Vec<u64>,
    logits: Vec<u8>,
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

/// The first part of `a` and `b` that differs, by name, or `None` when they are bit-equal.
fn first_difference(a: &Left, b: &Left) -> Option<String> {
    if a.tokens != b.tokens {
        return Some(format!("tokens {:?} and {:?}", a.tokens, b.tokens));
    }
    if a.logits != b.logits {
        return Some("logits".to_string());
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

/// The cuts of a prompt of `BODY + tail` rows: the stated `chunk`'s own when `plan` is empty, else the plan over the
/// body and the tail alone.
fn cuts(plan: &[usize], chunk: usize, tail: usize) -> Vec<usize> {
    if plan.is_empty() {
        let mut sizes = Vec::new();
        let mut done = 0;
        while done < BODY + tail {
            sizes.push(chunk.min(BODY + tail - done));
            done += sizes[sizes.len() - 1];
        }
        return sizes;
    }
    plan.iter().copied().chain([tail]).collect()
}

/// What the prompt of `BODY + tail` rows left on the rig when prefilled in `sizes`, then decoded twice and drafted once.
fn left_on_rig(world: &World, sizes: &[usize]) -> Left {
    let mut run = Run::new(world, 0);
    for rows in sizes {
        run.step(world, Step::Prefill(*rows));
    }
    let mut tokens = Vec::new();
    let mut logits = Vec::new();
    for step in [Step::Decode, Step::Decode, Step::Draft] {
        let outcome = run.step(world, step);
        tokens.extend(outcome.keys);
        logits.extend(outcome.logits);
    }
    let left = Left {
        tokens,
        logits,
        kv: rows_of(&run.sequence.kv, &world.typed),
        gdn: run.gdn_state(world),
        drafter: rows_of(run.sequence.mtp_kv.as_ref().expect("the rig drafts"), &world.typed).concat(),
    };
    run.close(world);
    left
}

/// Asserts that every plan of `route` leaves, for each prompt tail of `tails`, the state of the stated chunk's own
/// cuts, on a reduced model under `options`.
fn assert_cut_invariant_on_rig(options: Options, route: GdnPromptRecurrence, tails: &[usize]) {
    let _light = common::light();
    let Some(world) = World::open_with(&Options {
        recurrence: Auto::Value(route),
        ..options
    }) else {
        return;
    };
    let chunk = options.chunk as usize;
    let mut failures = Vec::new();
    for &tail in tails {
        let reference = left_on_rig(&world, &cuts(&[], chunk, tail));
        for plan in plans_of(route, chunk) {
            if let Some(difference) = first_difference(&reference, &left_on_rig(&world, &cuts(&plan, chunk, tail))) {
                failures.push(format!("chunk {chunk}, tail {tail}, plan {plan:?}: {difference}"));
            }
        }
    }
    world.close();
    assert!(
        failures.is_empty(),
        "cuts on the grid changed the state:\n{}",
        failures.join("\n")
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_prompts_state_is_the_same_under_every_cut_on_the_grid_at_a_chunk_of_2048() {
    assert_cut_invariant_on_rig(
        Options {
            chunk: 2048,
            ..Options::default()
        },
        GdnPromptRecurrence::Rows,
        &TAILS,
    );
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_prompts_state_is_the_same_under_every_cut_on_the_grid_at_a_chunk_of_512() {
    assert_cut_invariant_on_rig(Options::default(), GdnPromptRecurrence::Rows, &TAILS);
}

/// An FP8 cache stores each token's codes and scales from that token's values alone, and a chunk's keys are read from
/// the cache: the rows and tokens stay bit-equal under every cut.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_prompts_state_is_the_same_under_every_cut_on_the_grid_of_an_fp8_cache() {
    assert_cut_invariant_on_rig(
        Options {
            chunk: 2048,
            format: KvFormat::Fp8,
            ..Options::default()
        },
        GdnPromptRecurrence::Rows,
        &TAILS,
    );
}

/// The chunked recurrence's chunks are 16 rows from the prompt's first row: a cut on that grid, off the cache's 256-row
/// one, and a prompt ending mid-chunk leave the state, the rows and the tokens bit-equal to the stated chunk's own cuts.
#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn a_prompts_state_is_the_same_under_every_cut_on_the_16_row_grid_with_the_chunked_recurrence() {
    assert_cut_invariant_on_rig(
        Options {
            chunk: 2048,
            ..Options::default()
        },
        GdnPromptRecurrence::Chunked,
        &TAILS,
    );
}

struct Listener {
    tokens: Arc<Mutex<Vec<u32>>>,
    /// The rows of each prefill quantum, in order.
    prefill: Arc<Mutex<Vec<usize>>>,
    done: Option<Arc<Handoff<GenerationOutcome>>>,
}

impl GenerationListener for Listener {
    fn prefill_done(&mut self, _at: Instant) {}
    fn token(&mut self, id: u32, _at: Instant) {
        self.tokens.lock().unwrap().push(id);
    }
    fn quantum(&mut self, event: QuantumEvent) {
        if event.kind == QuantumKind::Prefill {
            self.prefill.lock().unwrap().push(event.rows);
        }
    }
    fn finished(&mut self, outcome: GenerationOutcome) {
        self.done.take().unwrap().send(outcome);
    }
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

/// What a request on the full model left, under the cuts of `plan` (empty: the engine's own), and the rows of the
/// prefill quanta that ran. A prompt the prefix cache restored in part ran only the rest, so the request is refused.
fn left_on_engine(runtime: &EngineRuntime, lane: &Arc<Typed>, prompt: &[u32], plan: &[usize]) -> (Left, Vec<usize>) {
    runtime.cut_plan_for_tests(plan);
    let done = Handoff::new();
    let tokens = Arc::new(Mutex::new(Vec::new()));
    let prefill = Arc::new(Mutex::new(Vec::new()));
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
                prefill: Arc::clone(&prefill),
                done: Some(Arc::clone(&done)),
            }),
        })
        .expect("the request is admitted");
    let outcome = done.wait(WAIT).expect("the generation reports");
    assert_eq!(outcome.reason, FinishReason::Length);
    assert_eq!(
        outcome.cached_prompt_tokens, 0,
        "the prefix cache restored part of the prompt, which then ran fewer cuts than the plan"
    );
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
    let tokens = tokens.lock().unwrap().iter().map(|id| u64::from(*id)).collect();
    let ran = prefill.lock().unwrap().clone();
    (
        Left {
            tokens,
            logits: Vec::new(),
            kv,
            gdn,
            drafter,
        },
        ran,
    )
}

/// Asserts, on the full model `runtime` runs and for each prompt tail of `tails`, that every plan of `route` (the
/// engine's prompt recurrence) leaves the state of the engine's own cuts, and returns what the first tail's prompt left
/// under them. The engine's chunk is read from its own first prefill quantum (and must be `stated` when the caller
/// states it); every plan's cuts are at most that chunk, and the prefill quanta that ran are the cuts of the plan, so a
/// plan the engine clamped or a prompt it restored fails. Leaves the engine as a request does.
pub fn assert_cut_invariant_on_engine(
    runtime: &EngineRuntime,
    route: GdnPromptRecurrence,
    stated: Option<usize>,
    tails: &[usize],
) -> Left {
    let lane = Arc::new(Typed::plain(runtime.library(), 1, 4));
    let mut failures = Vec::new();
    let mut first = None;
    let mut chunk = None;
    for &tail in tails {
        let prompt = prompt_of(BODY + tail);
        let (reference, own) = left_on_engine(runtime, &lane, &prompt, &[]);
        assert_eq!(reference.tokens.len(), GENERATED as usize);
        let chunk = *chunk.get_or_insert(own[0]);
        assert!(
            stated.is_none_or(|stated| stated == chunk),
            "the engine's chunk is {chunk} rows, not the {stated:?} the test states"
        );
        assert_eq!(own, cuts(&[], chunk, tail), "tail {tail}: the engine's own cuts");
        for plan in plans_of(route, chunk) {
            let (left, ran) = left_on_engine(runtime, &lane, &prompt, &plan);
            assert_eq!(
                ran,
                cuts(&plan, chunk, tail),
                "tail {tail}: the cuts that ran are the plan's"
            );
            if let Some(difference) = first_difference(&reference, &left) {
                failures.push(format!("tail {tail}, plan {plan:?}: {difference}"));
            }
        }
        first.get_or_insert(reference);
    }
    runtime.cut_plan_for_tests(&[]);
    assert!(
        failures.is_empty(),
        "cuts on the grid changed the state:\n{}",
        failures.join("\n")
    );
    first.expect("a tail was given")
}

/// Whether `a` and `b` differ anywhere.
pub fn differ(a: &Left, b: &Left) -> bool {
    first_difference(a, b).is_some()
}
