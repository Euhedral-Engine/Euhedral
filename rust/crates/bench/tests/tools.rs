//! The host runtime of a tool run: what dropping it does to the work admitted on it.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "a test file: a failed unwrap is the failure, and the drop it waits for runs on a thread of its own"
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use euhedral_inference_bench::tools::Host;
use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{ModelSettings, Settings};

const HANG: Duration = Duration::from_secs(60);

fn settings(timeout: Duration) -> Settings {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.server.shutdown_timeout = timeout;
    settings
}

/// Dropping an idle host closes it gracefully: the runtime admits nothing afterwards.
#[test]
fn dropping_an_idle_host_closes_its_runtime() {
    let host = Host::start(&settings(Duration::from_secs(60))).unwrap();
    let runtime = Arc::clone(host.runtime());
    assert!(runtime.admit().is_some());
    drop(host);
    assert!(runtime.admit().is_none());
}

/// A graceful drop waits for the work already spawned on the host.
#[test]
fn dropping_a_host_waits_for_the_work_spawned_on_it() {
    let host = Host::start(&settings(Duration::from_secs(60))).unwrap();
    let ran = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&ran);
    assert!(
        host.runtime()
            .spawn_unordered(move |ran| flag.store(ran, Ordering::SeqCst))
            .is_ok()
    );
    drop(host);
    assert!(
        ran.load(Ordering::SeqCst),
        "the drop returned before the spawned work ran"
    );
}

/// A host whose graceful close cannot end, because a unit stays admitted, is closed by force at the timeout, so the
/// drop returns.
#[test]
fn a_host_that_cannot_close_gracefully_is_closed_by_force_at_the_timeout() {
    let host = Host::start(&settings(Duration::ZERO)).unwrap();
    let admission = host.runtime().admit().unwrap();
    let dropped = Handoff::new();
    let sender = Arc::clone(&dropped);
    thread::spawn(move || {
        drop(host);
        sender.send(());
    });
    dropped
        .wait(HANG)
        .expect("the drop waited for work the graceful close could not finish");
    drop(admission);
}
