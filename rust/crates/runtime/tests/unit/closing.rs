// The close's own steps over fake layers: the graceful order and what each report unlocks, the forced close taking
// over at each point of a graceful one, and each step run once. The layers' own report contracts are RustEE's
// (`euhedral-graph/tests/work_pool.rs`, `euhedral-io` stages tests, `euhedral-core` queue ingest tests,
// `CompletionHook`'s unit tests). That a graceful lattice close runs the frames queued in its caches before it closes,
// and that a close during its wait ends it, is RustEE's (`euhedral-core` lattice tests
// `close_gracefully_on_a_drained_lattice_finishes_without_waiting_out_its_bound`, `is_drained_waits_for_every_shard`
// and `close_during_a_graceful_wait_ends_it_and_shares_the_shutdown`).

#[allow(
    clippy::disallowed_types,
    reason = "the fake layers log their steps from any thread under a lock"
)]
use std::sync::Mutex;

use std::sync::atomic::AtomicU8;
use std::sync::{OnceLock, Weak};
use std::time::Duration;

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Graceful(Layer),
    Forced(Layer),
    LatticeGraceful,
    LatticeClose,
}

use Layer::{DeadLetters, Io, Pool};
use Step::{Forced, Graceful, LatticeClose, LatticeGraceful};

/// The steps of a forced close that comes alone: the lattice, then every layer top down.
const FORCED_STEPS: [Step; 4] = [LatticeClose, Forced(Pool), Forced(Io), Forced(DeadLetters)];

/// Layers that log each step and report only when the test fires their hook, or when they are forced. When `racer` is
/// set, the step it names forces the close from inside itself, as a forced close racing that step would.
#[derive(Default)]
#[allow(
    clippy::disallowed_types,
    reason = "the fake layers log their steps from any thread under a lock"
)]
struct Fake {
    log: Mutex<Vec<Step>>,
    hooks: [CompletionHook; 3],
    racer: Option<Step>,
    closing: OnceLock<Weak<Closing<Fake>>>,
    /// The deadline the lattice's graceful close was given.
    deadline: OnceLock<Instant>,
}

impl Fake {
    fn record(&self, step: Step) {
        self.log.lock().expect("the log's lock").push(step);
        if self.racer == Some(step)
            && let Some(closing) = self.closing.get().and_then(Weak::upgrade)
        {
            closing.force();
        }
    }

    fn steps(&self) -> Vec<Step> {
        self.log.lock().expect("the log's lock").clone()
    }

    /// The report of `layer` that it has ended.
    fn report(&self, layer: Layer) {
        self.hooks[layer as usize].fire();
    }
}

impl Layers for Fake {
    fn complete_gracefully(&self, layer: Layer) {
        self.record(Graceful(layer));
    }

    /// A forced layer drops what it holds and reports.
    fn complete(&self, layer: Layer) {
        self.record(Forced(layer));
        self.report(layer);
    }

    fn on_complete(&self, layer: Layer, callback: Callback) -> Result<(), Callback> {
        self.hooks[layer as usize].register(callback)
    }

    fn lattice_close_gracefully(&self, deadline: Instant) {
        self.deadline.set(deadline).ok();
        self.record(LatticeGraceful);
    }

    fn lattice_close(&self) {
        self.record(LatticeClose);
    }
}

/// A closing over fake layers forcing at `racer`, and a count of its completion's fires.
fn racing_at(racer: Option<Step>) -> (Arc<Closing<Fake>>, Arc<AtomicU8>) {
    let closing = Closing::attach(Fake {
        racer,
        ..Fake::default()
    });
    assert!(
        closing.layers().closing.set(Arc::downgrade(&closing)).is_ok(),
        "the fake is new"
    );
    let fires = Arc::new(AtomicU8::new(0));
    let counter = Arc::clone(&fires);
    assert!(
        closing
            .on_complete(Box::new(move || {
                counter.fetch_add(1, Ordering::Relaxed);
            }))
            .is_ok(),
        "the first registration is taken"
    );
    (closing, fires)
}

fn closing() -> (Arc<Closing<Fake>>, Arc<AtomicU8>) {
    racing_at(None)
}

fn fired(fires: &AtomicU8) -> u8 {
    fires.load(Ordering::Relaxed)
}

#[test]
fn a_graceful_close_ends_each_layer_top_down_on_the_report_above_then_closes_the_lattice_gracefully() {
    let (closing, fires) = closing();
    let layers = closing.layers();
    let deadline = Instant::now() + Duration::from_secs(5);

    closing.close_gracefully(deadline);
    assert_eq!(layers.steps(), [Graceful(Pool)], "the pool is asked first, alone");

    layers.report(Pool);
    assert_eq!(
        layers.steps(),
        [Graceful(Pool), Graceful(Io)],
        "the pool's report asks the I/O, and nothing below"
    );
    layers.report(Io);
    assert_eq!(
        layers.steps(),
        [Graceful(Pool), Graceful(Io), Graceful(DeadLetters)],
        "the I/O's report asks the dead letters, and the lattice stays open"
    );
    assert_eq!(fired(&fires), 0, "nothing completes before the lattice's close");

    layers.report(DeadLetters);
    assert_eq!(
        layers.steps(),
        [Graceful(Pool), Graceful(Io), Graceful(DeadLetters), LatticeGraceful],
        "the dead letters' report closes the lattice gracefully, never at once"
    );
    assert_eq!(
        fired(&fires),
        1,
        "the completion fired once the lattice's close started"
    );

    assert_eq!(
        layers.deadline.get(),
        Some(&deadline),
        "the lattice's graceful close got the owner's deadline"
    );
    closing.close_gracefully(Instant::now());
    assert_eq!(layers.steps().len(), 4, "a second graceful close takes no step");
}

#[test]
fn reports_before_their_step_wait_for_the_layer_above_then_the_chain_runs_through() {
    let (closing, fires) = closing();
    let layers = closing.layers();

    closing.close_gracefully(Instant::now());
    layers.report(DeadLetters);
    layers.report(Io);
    assert_eq!(
        layers.steps(),
        [Graceful(Pool)],
        "early reports below do not skip the pool"
    );

    layers.report(Pool);
    assert_eq!(
        layers.steps(),
        [Graceful(Pool), Graceful(Io), Graceful(DeadLetters), LatticeGraceful],
        "each step finds its layer ended and the lattice closes"
    );
    assert_eq!(fired(&fires), 1, "the completion fired once");
}

#[test]
fn a_forced_close_alone_closes_the_lattice_first_then_ends_each_layer() {
    let (closing, fires) = closing();
    closing.force();
    assert_eq!(
        closing.layers().steps(),
        FORCED_STEPS,
        "bottom up, with no graceful step from the reports the force caused"
    );
    assert_eq!(fired(&fires), 1, "the completion fired before the force returned");

    closing.force();
    closing.close_gracefully(Instant::now());
    assert_eq!(
        closing.layers().steps().len(),
        4,
        "a later close of either kind takes no step"
    );
}

#[test]
fn a_forced_close_after_some_graceful_reports_closes_the_lattice_at_once_and_takes_no_graceful_step() {
    for reported in 0..=LAYERS.len() {
        let (closing, fires) = closing();
        let layers = closing.layers();
        closing.close_gracefully(Instant::now());
        for &layer in &LAYERS[..reported] {
            layers.report(layer);
        }
        let graceful = layers.steps();
        closing.force();

        let mut expected = graceful.clone();
        expected.extend(FORCED_STEPS);
        assert_eq!(
            layers.steps(),
            expected,
            "after {reported} reports: the lattice closes at once, ending a graceful wait, and the forced reports ask \
             no layer gracefully"
        );
        assert_eq!(fired(&fires), 1, "after {reported} reports the completion fired once");
    }
}

#[test]
fn a_forced_close_inside_each_graceful_step_takes_every_step_once_and_fires_once() {
    for racer in [Graceful(Pool), Graceful(Io), Graceful(DeadLetters), LatticeGraceful] {
        let (closing, fires) = racing_at(Some(racer));
        let layers = closing.layers();
        closing.close_gracefully(Instant::now());
        for layer in LAYERS {
            layers.report(layer);
        }

        let steps = layers.steps();
        for step in [Forced(Pool), Forced(Io), Forced(DeadLetters), LatticeClose] {
            let count = steps.iter().filter(|taken| **taken == step).count();
            assert_eq!(
                count, 1,
                "forced inside {racer:?}: {step:?} ran {count} times in {steps:?}"
            );
        }
        for step in [Graceful(Pool), Graceful(Io), Graceful(DeadLetters), LatticeGraceful] {
            let count = steps.iter().filter(|taken| **taken == step).count();
            assert!(
                count <= 1,
                "forced inside {racer:?}: {step:?} ran {count} times in {steps:?}"
            );
        }
        assert_eq!(
            fired(&fires),
            1,
            "forced inside {racer:?}: the completion fired once in {steps:?}"
        );
    }
}
