//! The owner of a runtime closes it when it is dropped, whatever handles to the teardown are still alive.

use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

use std::sync::atomic::{AtomicBool, AtomicUsize};

use super::*;
use crate::frames::Kind;

const HANG: Duration = Duration::from_secs(60);

#[test]
fn dropping_the_owner_closes_the_task_pool_and_the_lattice_whatever_handles_are_alive() {
    let settings = Settings::with_model(ModelSettings::default());
    let host = Arc::new(
        HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _reason| drop(frame))
            .expect("the host starts"),
    );
    let tasks = Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false)
        .map(Arc::new)
        .expect("the pool attaches");
    let teardown = Teardown::new(Arc::clone(&host), Arc::clone(&tasks));
    let owner = RuntimeOwner::over(Arc::clone(&teardown));

    // The engine is working: a task has run on the pool.
    let ran = Handoff::<()>::new();
    let signal = Arc::clone(&ran);
    assert!(tasks.run(Kind::Startup, 0, move || signal.send(())));
    assert!(ran.wait(HANG).is_ok(), "the task never ran on the pool");

    // `teardown` stands for a handle a frame still holds: the drop closes anyway.
    drop(owner);
    assert!(!tasks.run(Kind::Startup, 0, || {}), "a closed task pool took a task");
    assert!(host.admit().is_none(), "a closed host runtime admitted work");
    teardown.close();
}

/// The teardown of a started host and its task pool.
fn teardown_over_host(bound: Duration) -> (Arc<Teardown>, Arc<HostRuntime>) {
    let settings = Settings::with_model(ModelSettings::default());
    let host = Arc::new(
        HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _reason| drop(frame))
            .expect("the host starts"),
    );
    let tasks = Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false)
        .map(Arc::new)
        .expect("the pool attaches");
    (Teardown::with_cancel_bound(Arc::clone(&host), tasks, bound), host)
}

/// A layer that ends when its drain is asked for, or never; it says when it was forced, whether the lattice was
/// already closed then, how many layers sharing its count were forced before it, and whether it was ever asked to end.
struct Layer {
    ends: bool,
    host: Arc<HostRuntime>,
    asked: AtomicBool,
    held: Arc<Handoff<Callback>>,
    forced: Arc<Handoff<bool>>,
    count: Arc<AtomicUsize>,
    rank: AtomicUsize,
}

impl Layer {
    fn new(ends: bool, host: &Arc<HostRuntime>) -> Arc<Layer> {
        Layer::counted(ends, host, &Arc::new(AtomicUsize::new(0)))
    }

    /// A layer whose force is ranked among the layers sharing `count`.
    fn counted(ends: bool, host: &Arc<HostRuntime>, count: &Arc<AtomicUsize>) -> Arc<Layer> {
        Arc::new(Layer {
            ends,
            host: Arc::clone(host),
            asked: AtomicBool::new(false),
            held: Handoff::new(),
            forced: Handoff::new(),
            count: Arc::clone(count),
            rank: AtomicUsize::new(usize::MAX),
        })
    }
}

impl Drains for Layer {
    fn drain(&self) {
        self.asked.store(true, Ordering::Release);
    }

    fn when_drained(&self, callback: Callback) -> Result<(), Callback> {
        self.asked.store(true, Ordering::Release);
        if self.ends {
            callback();
        } else {
            self.held.send(callback);
        }
        Ok(())
    }

    fn force(&self) {
        self.rank
            .store(self.count.fetch_add(1, Ordering::AcqRel), Ordering::Release);
        self.forced.send(self.host.admit().is_none());
    }
}

#[test]
fn a_graceful_close_whose_layers_all_end_is_graceful_and_forces_nothing() {
    let (teardown, host) = teardown_over_host(HANG);
    let layer = Layer::new(true, &host);
    teardown.hold_layers(vec![Arc::clone(&layer) as Arc<dyn Drains>]);
    assert_eq!(
        teardown.close_by(Closing::Within(Instant::now() + HANG)),
        Ended::Graceful
    );
    assert!(layer.forced.take().is_none(), "a layer that ended was forced");
    assert!(host.admit().is_none(), "the host runtime was left open");
}

#[test]
fn a_graceful_close_ends_at_the_deadline_it_was_given_and_not_at_the_teardowns_own_bound() {
    // The teardown's own bound is the hang guard: a close that waited on it would not return.
    let (teardown, host) = teardown_over_host(HANG);
    let stuck = Layer::new(false, &host);
    teardown.hold_layers(vec![Arc::clone(&stuck) as Arc<dyn Drains>]);
    assert_eq!(teardown.close_by(Closing::Within(Instant::now())), Ended::Forced);
    assert!(
        stuck.forced.take().is_some(),
        "the layer that had not ended at the deadline was not forced"
    );
    assert!(host.admit().is_none(), "the host runtime was left open");
}

#[test]
fn a_forced_close_closes_the_lattice_before_it_forces_each_layer_from_the_bottom_and_never_asks_one_to_end() {
    let (teardown, host) = teardown_over_host(HANG);
    let count = Arc::new(AtomicUsize::new(0));
    let first = Layer::counted(false, &host, &count);
    let second = Layer::counted(true, &host, &count);
    teardown.hold_layers(vec![
        Arc::clone(&first) as Arc<dyn Drains>,
        Arc::clone(&second) as Arc<dyn Drains>,
    ]);
    assert!(host.admit().is_some(), "the lattice was closed before the close");
    assert_eq!(teardown.close_by(Closing::Forced), Ended::Forced);
    for layer in [&first, &second] {
        assert_eq!(
            layer.forced.take(),
            Some(true),
            "the layer was not forced, or was forced while the lattice still ran"
        );
        assert!(
            !layer.asked.load(Ordering::Acquire),
            "a forced close asked a layer to end"
        );
    }
    assert_eq!(
        (second.rank.load(Ordering::Acquire), first.rank.load(Ordering::Acquire)),
        (0, 1),
        "the layers were not forced from the bottom up"
    );
    assert!(host.admit().is_none(), "the host runtime was left open");
    assert!(!teardown.disk_stuck(), "nothing was reading");
}

/// Requests that say whether the lattice still ran when they were told to cancel, and whether it was closed when they
/// were looked at.
struct RequestsProbe {
    host: Arc<HostRuntime>,
    idle: bool,
    cancelled: Arc<Handoff<bool>>,
    looked: Arc<Handoff<bool>>,
}

impl RequestsProbe {
    fn new(idle: bool, host: &Arc<HostRuntime>) -> RequestsProbe {
        RequestsProbe {
            host: Arc::clone(host),
            idle,
            cancelled: Handoff::new(),
            looked: Handoff::new(),
        }
    }
}

impl Requests for RequestsProbe {
    fn refuse_and_cancel(&self) {
        self.cancelled.send(self.host.admit().is_some());
    }

    fn idle_now(&self) -> bool {
        self.looked.send(self.host.admit().is_none());
        self.idle
    }
}

#[test]
fn an_owners_forced_close_cancels_the_requests_while_the_lattice_runs_and_looks_at_them_once_it_is_closed() {
    let (teardown, host) = teardown_over_host(HANG);
    let requests = RequestsProbe::new(true, &host);
    assert!(
        close_forced(&requests, Some(&teardown)),
        "idle requests kept the memory"
    );
    assert_eq!(
        requests.cancelled.take(),
        Some(true),
        "the requests were not told to cancel, or were told once the lattice was closed"
    );
    assert_eq!(
        requests.looked.take(),
        Some(true),
        "the requests were not looked at, or were looked at while the lattice still ran"
    );
}

#[test]
fn an_owners_forced_close_keeps_the_memory_of_requests_that_still_run() {
    let (teardown, host) = teardown_over_host(HANG);
    let requests = RequestsProbe::new(false, &host);
    assert!(!close_forced(&requests, Some(&teardown)));
    assert!(host.admit().is_none(), "the host runtime was left open");
}

#[test]
fn an_owner_whose_forced_close_found_nothing_stuck_frees() {
    let (teardown, _host) = teardown_over_host(HANG);
    teardown.device_bytes.store(5, Ordering::Release);
    let owner = RuntimeOwner::over(Arc::clone(&teardown));
    let freed = owner.shutdown_with(Closing::Forced, || !teardown.disk_stuck());
    assert!(freed, "a clean forced close left the memory to be kept");
    assert_eq!(teardown.device_bytes.load(Ordering::Acquire), 0);
}
