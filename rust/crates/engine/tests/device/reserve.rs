//! What this process takes of the device after the engine starts, beyond its own buffers, against the reserve the
//! startup's claims leave. The process's memory is read from the driver per process (NVML), so another job on the card
//! does not move it. The tests are `#[ignore]`d and run locally in a memory-capped scope. The artifact comes from
//! `euhedral.qwen.rco-artifact` and the library from `euhedral.cuda.library`.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(clippy::print_stdout, reason = "a test reports what it measured")]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O and waiting calls: a test waits on hand-offs and the device"
)]

use crate::common;

use std::mem;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{Closer, limit_below_need, limit_gpu};
use euhedral_inference_cuda::{CudaLibrary, DeviceBuffer, ProcessMemory};
use euhedral_inference_engine::EngineRuntime;
use euhedral_inference_engine::generation::{
    FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, QuantumEvent, Speculation, Verification,
};
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, ByteSize, KvFormat, ModelSettings, Settings};

/// The bytes no device buffer of this process counts at the quanta of a generation, or `None` when it failed.
type Steps = Option<Vec<(String, u64)>>;

const WAIT: Duration = Duration::from_secs(20 * 60);

/// What the driver holds for this process beyond its device buffers: the context, loaded modules, the driver's local
/// memory for launches, memory pools and graph memory. Other processes on the card do not move it.
fn untracked_bytes(memory: &ProcessMemory) -> u64 {
    // The buffers first: an allocation between the two reads only raises the figure.
    let buffers = DeviceBuffer::live_bytes();
    memory
        .device_bytes()
        .expect("the driver lists this process")
        .saturating_sub(buffers)
}

/// The untracked bytes when the quanta of a generation retired: the first of each kind, and each one higher than all
/// before.
struct Highest {
    memory: Arc<ProcessMemory>,
    steps: Vec<(String, u64)>,
    highest: u64,
    done: Option<Arc<Handoff<Steps>>>,
}

impl GenerationListener for Highest {
    fn prefill_done(&mut self, _at: Instant) {}
    fn token(&mut self, _id: u32, _at: Instant) {}
    fn quantum(&mut self, event: QuantumEvent) {
        let untracked = untracked_bytes(&self.memory);
        // Every kind's first quantum, and every one that found the process holding more than any before.
        let kind = format!("{:?}", event.kind);
        if untracked > self.highest || !self.steps.iter().any(|(seen, _)| *seen == kind) {
            self.steps.push((kind, untracked));
        }
        self.highest = self.highest.max(untracked);
    }
    fn verification(&mut self, _event: Verification) {}
    fn finished(&mut self, outcome: GenerationOutcome) {
        let done = self.done.take().expect("a generation finishes once");
        let failed = matches!(outcome.reason, FinishReason::Failed(_));
        done.send((!failed).then(|| mem::take(&mut self.steps)));
    }
}

fn generate(
    runtime: &EngineRuntime,
    memory: &Arc<ProcessMemory>,
    prompt: Vec<u32>,
    max_tokens: u32,
) -> Vec<(String, u64)> {
    let done = Handoff::new();
    runtime
        .generate(GenerationRequest {
            prompt,
            max_tokens,
            stop_tokens: Vec::new(),
            speculation: Speculation::Artifact,
            sampling: SamplingConfig::greedy(0),
            constraint: None,
            listener: Box::new(Highest {
                memory: Arc::clone(memory),
                steps: Vec::new(),
                highest: 0,
                done: Some(Arc::clone(&done)),
            }),
        })
        .expect("the request is admitted");
    done.wait(WAIT)
        .expect("the generation reports")
        .expect("the generation did not fail")
}

#[test]
#[ignore = "needs a GPU, the native library and the RCO artifact"]
fn the_process_takes_no_more_of_the_device_after_start_than_the_reserve_the_claims_leave() {
    let Some(library) = test_support::require_property("euhedral.cuda.library").map(PathBuf::from) else {
        return;
    };
    let Some(artifact) = test_support::require_property("euhedral.qwen.rco-artifact").map(PathBuf::from) else {
        return;
    };
    let _card = common::card();
    let memory = Arc::new(ProcessMemory::open().expect("the driver's NVML opens"));
    let mut settings = Settings::with_model(ModelSettings {
        artifact,
        name: "test".to_string(),
    });
    settings.context.max_tokens = 8192;
    settings.batching.prefill_chunk_tokens = Auto::Value(common::PREFILL_CHUNK);
    settings.context.kv_cache_format = Auto::Value(KvFormat::Bf16);
    settings.prefix_cache.size = ByteSize(0);
    // The reserve is only what the settings need: the tightest the plan can be, drafting on.
    settings.memory.runtime_reserve = Auto::Value(ByteSize(0));
    let limit = limit_below_need(&library, &settings, 0);
    limit_gpu(&mut settings, limit);

    // The probe buffer makes this process's context before the engine starts, so the figure below holds the context
    // and not the engine's own start. The buffer is counted by the buffers, so it is not part of the figure. The
    // probe is the driver's allocation granularity.
    let before_start = {
        let loaded = CudaLibrary::load(&library).expect("the library loads");
        let _probe = DeviceBuffer::alloc(&loaded, 2 << 20).expect("the probe allocates and creates the context");
        untracked_bytes(&memory)
    };
    common::note_load();
    let (owner, ready) = EngineRuntime::start(&common::with_stated_host_limit(&settings), &library);
    let runtime = ready
        .wait(WAIT)
        .expect("the engine reports")
        .expect("the engine starts");
    let closer = Closer::new(owner, &runtime);
    let (plan, report) = (runtime.plan(), runtime.report());
    assert_eq!(plan.budget_bytes, limit);
    assert!(plan.draft_depth > 0, "the plan drafts");

    let at_ready = untracked_bytes(&memory);
    let left = runtime.reserve_left_bytes();
    println!(
        "reserve {} MiB, left after the claims {} MiB; untracked before the start {} MiB, at ready {} MiB; engine \
         allocations {} MiB",
        plan.runtime_reserve_bytes >> 20,
        left >> 20,
        before_start >> 20,
        at_ready >> 20,
        report.allocated_bytes >> 20,
    );

    // A prompt of several prefill chunks, then enough tokens for drafts and verifications.
    let prompt: Vec<u32> = (0..1300u32).map(|i| 1000 + (i * 7919) % 50_000).collect();
    let steps = generate(&runtime, &memory, prompt, 64);
    let mut highest = at_ready;
    for (index, (kind, untracked)) in steps.iter().enumerate() {
        println!(
            "quantum {index} ({kind}): untracked {untracked} bytes, {} above ready",
            *untracked as i64 - at_ready as i64
        );
        highest = highest.max(*untracked);
    }
    let by_ready = at_ready.saturating_sub(before_start);
    let lost = highest.saturating_sub(before_start);
    println!(
        "taken beyond the buffers: {by_ready} by ready, {} by the generation, {lost} in all; the reserve left {left}",
        highest - at_ready
    );
    assert!(
        steps.iter().any(|(kind, _)| kind == "Verify"),
        "the run verified drafts"
    );
    // The measurement sees what the driver took: a process that took nothing was not measured.
    assert!(lost > 0, "the process took nothing beyond its buffers after the start");
    assert!(
        lost <= left,
        "the process took {lost} bytes beyond its buffers after the start, the claims left {left} of the reserve"
    );
    closer.shutdown(runtime).unwrap();
}
