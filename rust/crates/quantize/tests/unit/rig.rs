use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{ModelSettings, Settings};

use super::Rig;

const HANG: Duration = Duration::from_secs(60);

fn rig() -> Rig {
    Rig::start(&Settings::with_model(ModelSettings::default())).unwrap()
}

/// A graceful stop of a rig with no work ends the host: it admits nothing afterwards.
#[test]
fn stopping_an_idle_rig_closes_its_host_gracefully() {
    let rig = rig();
    let host = Arc::clone(rig.host());
    assert!(host.admit().is_some());
    rig.stop_within(HANG);
    assert!(host.admit().is_none());
}

/// A graceful stop waits for the work admitted on the host: work spawned while the close is under way still runs, and
/// the stop returns after it.
#[test]
fn a_graceful_stop_waits_for_the_work_admitted_before_it() {
    let rig = rig();
    let ran = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&ran);
    assert!(
        rig.host()
            .spawn_unordered(move |ran| flag.store(ran, Ordering::SeqCst))
            .is_ok()
    );
    rig.stop_within(HANG);
    assert!(
        ran.load(Ordering::SeqCst),
        "the stop returned before the admitted work ran"
    );
}

/// A stop whose graceful close cannot end because a unit is still admitted forces the close at the timeout and
/// returns, instead of leaving its caller waiting.
#[test]
fn a_stop_that_the_graceful_close_cannot_finish_forces_the_close_at_the_timeout() {
    let rig = rig();
    let admission = rig.host().admit().unwrap();
    let stopped = Handoff::new();
    let sender = Arc::clone(&stopped);
    thread::spawn(move || {
        rig.stop_within(Duration::ZERO);
        sender.send(());
    });
    stopped
        .wait(HANG)
        .expect("the stop waited for work the graceful close could not finish");
    drop(admission);
}

/// The hook runs once the host's close has reached the lattice, so the host admits nothing when it does; a hook
/// registered after the close runs at once.
#[test]
fn the_after_close_hook_runs_after_the_host_closed_and_at_once_when_it_already_has() {
    let rig = rig();
    let host = Arc::clone(rig.host());
    let told = Handoff::new();
    let (sender, seen) = (Arc::clone(&told), Arc::clone(&host));
    rig.after_close(move || sender.send(seen.admit().is_none()));
    host.close();
    assert!(
        told.wait(HANG).expect("the hook never ran"),
        "the hook ran before the host closed"
    );

    let late = Handoff::new();
    let sender = Arc::clone(&late);
    let again = Rig::start(&Settings::with_model(ModelSettings::default())).unwrap();
    again.host().close();
    again.after_close(move || sender.send(()));
    late.wait(HANG).expect("a hook registered after the close never ran");
}
