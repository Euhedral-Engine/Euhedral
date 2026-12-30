#![allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "the fake shares its record with the test through a mutex: the test reads it between calls"
)]

//! The engine's own contract over a fake stepper: every accepted request is answered, and a close never frees what a
//! running request holds.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use euhedral_data_structures::queues::MpscQueue;

use super::*;
use crate::flash::generate::Step;
use crate::generation::{CancelHandle, GenerationListener, GenerationOutcome, QuantumEvent, Speculation};
use euhedral_inference_model::sampling::SamplingConfig;

/// A stepper that refuses to start, or starts and never retires, and records that it was dropped.
struct Fake {
    refuse: bool,
    external_retired: bool,
    dropped: Arc<AtomicBool>,
    prefix_scopes: Option<Arc<Mutex<Vec<Arc<()>>>>>,
}

impl Stepper for Fake {
    fn begin(&mut self, _step: &Step, _cancel: &CancelHandle) -> Result<(), String> {
        if self.refuse { Err("no lane".to_owned()) } else { Ok(()) }
    }

    fn selected(&self) -> Option<u32> {
        None
    }

    fn row(&self) -> Option<&[u8]> {
        None
    }

    fn commit(&mut self, _next_context: &[i32]) -> Result<(), String> {
        Ok(())
    }

    fn discard(&mut self) {}

    fn checkpoint(&mut self, scope: &Arc<()>, _prompt: &[u32], restore: bool) -> Result<Option<u64>, String> {
        if restore && let Some(scopes) = &self.prefix_scopes {
            scopes.lock().unwrap().push(Arc::clone(scope));
        }
        Ok(None)
    }

    fn drain_external_at_shutdown(&mut self) -> bool {
        self.external_retired
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

struct Told(Arc<Mutex<Vec<String>>>);

impl GenerationListener for Told {
    fn prefill_done(&mut self, _at: Instant) {}
    fn token(&mut self, _id: u32, _at: Instant) {}
    fn quantum(&mut self, _event: QuantumEvent) {}
    fn finished(&mut self, outcome: GenerationOutcome) {
        self.0.lock().unwrap().push(format!("{:?}", outcome.reason));
    }
}

fn engine(refuse: bool, spawn: Spawn) -> (FlashEngine<Fake>, Arc<AtomicBool>, MpscQueue<Message>) {
    engine_with_external_retirement(refuse, true, spawn)
}

fn engine_with_external_retirement(
    refuse: bool,
    external_retired: bool,
    spawn: Spawn,
) -> (FlashEngine<Fake>, Arc<AtomicBool>, MpscQueue<Message>) {
    let queue = MpscQueue::<Message>::new(4);
    let dropped = Arc::new(AtomicBool::new(false));
    let limits = Limits {
        vocabulary: 8,
        capacity: 64,
        chunk: 8,
    };
    let stepper = Fake {
        refuse,
        external_retired,
        dropped: Arc::clone(&dropped),
        prefix_scopes: None,
    };
    (FlashEngine::over(stepper, limits, &queue, spawn), dropped, queue)
}

fn request(told: &Arc<Mutex<Vec<String>>>) -> GenerationRequest {
    GenerationRequest {
        prompt: vec![1, 2],
        max_tokens: 1,
        stop_tokens: Vec::new(),
        speculation: Speculation::Off,
        sampling: SamplingConfig::greedy(0),
        constraint: None,
        listener: Box::new(Told(Arc::clone(told))),
    }
}

#[test]
fn a_first_quantum_that_cannot_start_is_told_to_the_listener() {
    let (engine, _, _queue) = engine(true, Box::new(run_inline));
    let told = Arc::new(Mutex::new(Vec::new()));
    assert!(engine.generate(request(&told), CancelHandle::default()).is_ok());
    let told = told.lock().unwrap().clone();
    assert_eq!(told.len(), 1, "the listener was not told once: {told:?}");
    assert!(
        told[0].contains("no lane"),
        "the outcome does not name the refusal: {told:?}"
    );
}

#[test]
fn an_idle_engine_closes_and_frees_its_stepper() {
    let (engine, dropped, _queue) = engine(false, Box::new(run_inline));
    assert!(engine.close(Duration::from_secs(60)));
    assert!(dropped.load(Ordering::SeqCst), "the stepper was not freed");
}

#[test]
fn an_engine_with_a_request_in_flight_keeps_its_stepper_when_closed() {
    let (engine, dropped, _queue) = engine(false, Box::new(run_inline));
    let told = Arc::new(Mutex::new(Vec::new()));
    assert!(engine.generate(request(&told), CancelHandle::default()).is_ok());
    assert!(
        !engine.close(Duration::ZERO),
        "a close with a request in flight reported success"
    );
    assert!(
        !dropped.load(Ordering::SeqCst),
        "the stepper was freed under the running quantum"
    );
}

fn run_inline(work: Box<dyn FnOnce() + Send>) -> bool {
    work();
    true
}

#[path = "../../../tests/unit/flash/nudge.rs"]
mod nudge;

#[path = "../../../tests/unit/flash/close.rs"]
mod close;

#[test]
fn inline_and_deferred_admission_keep_their_own_server_authorities() {
    let queue = MpscQueue::<Message>::new(4);
    let prefix_scopes = Arc::new(Mutex::new(Vec::new()));
    let fake = Fake {
        refuse: true,
        external_retired: true,
        dropped: Arc::new(AtomicBool::new(false)),
        prefix_scopes: Some(Arc::clone(&prefix_scopes)),
    };
    let limits = Limits {
        vocabulary: 8,
        capacity: 64,
        chunk: 2,
    };
    let engine = FlashEngine::over(fake, limits, &queue, Box::new(run_inline));
    let told = Arc::new(Mutex::new(Vec::new()));
    let first = Arc::new(());
    let second = Arc::new(());
    let longer = || {
        let mut request = request(&told);
        request.prompt.push(3);
        request
    };
    assert!(
        engine
            .generate_scoped(longer(), CancelHandle::default(), Some(Arc::clone(&first)))
            .is_ok()
    );
    assert!(
        engine
            .mailbox
            .try_with(|_| {
                assert!(
                    engine
                        .generate_scoped(longer(), CancelHandle::default(), Some(Arc::clone(&second)))
                        .is_ok()
                );
                assert_eq!(prefix_scopes.lock().unwrap().len(), 1);
            })
            .is_ok()
    );
    engine.mailbox.drive();
    assert!(engine.generate(longer(), CancelHandle::default()).is_ok());
    let observed = prefix_scopes.lock().unwrap();
    let [inline, deferred] = observed.as_slice() else {
        panic!("expected inline and deferred authority")
    };
    assert!(Arc::ptr_eq(inline, &first));
    assert!(Arc::ptr_eq(deferred, &second));
    assert_eq!(told.lock().unwrap().len(), 3);
}
