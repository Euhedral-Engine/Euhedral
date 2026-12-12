//! The owner of a runtime closes it when it is dropped, whatever handles to the teardown are still alive.

use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::{ModelSettings, Settings};
use euhedral_io::AsyncIoOptions;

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

/// A layer that ends when its drain is asked for, or never; it says when it was forced.
struct Layer {
    ends: bool,
    held: Arc<Handoff<Callback>>,
    forced: Arc<Handoff<()>>,
}

impl Layer {
    fn new(ends: bool) -> Arc<Layer> {
        Arc::new(Layer {
            ends,
            held: Handoff::new(),
            forced: Handoff::new(),
        })
    }
}

impl Drains for Layer {
    fn drain(&self) {}

    fn when_drained(&self, callback: Callback) -> Result<(), Callback> {
        if self.ends {
            callback();
        } else {
            self.held.send(callback);
        }
        Ok(())
    }

    fn force(&self) {
        self.forced.send(());
    }
}

#[test]
fn a_graceful_close_whose_layers_all_end_is_graceful_and_forces_nothing() {
    let (teardown, host) = teardown_over_host(HANG);
    let layer = Layer::new(true);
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
    let stuck = Layer::new(false);
    teardown.hold_layers(vec![Arc::clone(&stuck) as Arc<dyn Drains>]);
    assert_eq!(teardown.close_by(Closing::Within(Instant::now())), Ended::Forced);
    assert!(
        stuck.forced.take().is_some(),
        "the layer that had not ended at the deadline was not forced"
    );
    assert!(host.admit().is_none(), "the host runtime was left open");
}

#[test]
fn a_forced_close_forces_every_layer_without_asking_them_to_end_and_reports_nothing_stuck() {
    let (teardown, host) = teardown_over_host(HANG);
    let layer = Layer::new(false);
    teardown.hold_layers(vec![Arc::clone(&layer) as Arc<dyn Drains>]);
    assert_eq!(teardown.close_by(Closing::Forced), Ended::Forced);
    assert!(layer.forced.take().is_some(), "the layer was not forced");
    assert!(host.admit().is_none(), "the host runtime was left open");
    assert!(!teardown.disk_stuck(), "nothing was reading");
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
