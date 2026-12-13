use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use euhedral_inference_runtime::Handoff;
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};

use super::{Closed, HookRefused, OwnedHost};

const HANG: Duration = Duration::from_secs(60);

fn owned(timeout: Duration) -> OwnedHost {
    let mut settings = Settings::with_model(ModelSettings::default());
    settings.host.cpus = Auto::Value(CpuList::parse("0-1").unwrap());
    OwnedHost::start_within(&settings, timeout).unwrap()
}

/// A graceful stop of a host with no work ends it gracefully: it admits nothing afterwards.
#[test]
fn stopping_an_idle_host_closes_it_gracefully() {
    let owned = owned(HANG);
    let host = Arc::clone(owned.host());
    assert!(host.admit().is_some());
    assert_eq!(owned.stop(), Closed::Gracefully);
    assert!(host.admit().is_none());
}

/// A graceful stop waits for the work admitted on the host: work spawned before the close still runs, and the stop
/// returns after it. Dropping the host ends it the same way.
#[test]
fn a_graceful_stop_and_a_drop_wait_for_the_work_admitted_before_them() {
    for by_drop in [false, true] {
        let owned = owned(HANG);
        let ran = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ran);
        assert!(
            owned
                .host()
                .spawn_unordered(move |ran| flag.store(ran, Ordering::SeqCst))
                .is_ok()
        );
        if by_drop {
            drop(owned);
        } else {
            assert_eq!(owned.stop(), Closed::Gracefully);
        }
        assert!(
            ran.load(Ordering::SeqCst),
            "the close returned before the admitted work ran (dropped: {by_drop})"
        );
    }
}

/// A close the graceful close cannot finish, because a unit stays admitted, is forced at the timeout, and the stop
/// says so instead of leaving its caller waiting.
#[test]
fn a_close_the_graceful_close_cannot_finish_is_forced_at_the_timeout() {
    let owned = owned(Duration::ZERO);
    let admission = owned.host().admit().unwrap();
    let stopped = Handoff::new();
    let sender = Arc::clone(&stopped);
    thread::spawn(move || sender.send(owned.stop()));
    let closed = stopped
        .wait(HANG)
        .expect("the stop waited for work the graceful close could not finish");
    assert_eq!(closed, Closed::ByForce);
    drop(admission);
}

/// The hook runs once the host's close has reached the lattice, so the host admits nothing when it does; a hook
/// registered after the close runs at once; a second hook is refused and the first is kept.
#[test]
fn the_after_close_hook_runs_after_the_close_and_at_once_when_it_already_has() {
    let owned = owned(HANG);
    let host = Arc::clone(owned.host());
    let told = Handoff::new();
    let (sender, seen) = (Arc::clone(&told), Arc::clone(&host));
    assert_eq!(owned.after_close(move || sender.send(seen.admit().is_none())), Ok(()));
    assert_eq!(owned.after_close(|| {}), Err(HookRefused::Taken));
    host.close();
    assert!(
        told.wait(HANG).expect("the hook never ran"),
        "the hook ran before the host closed"
    );

    let late = Handoff::new();
    let sender = Arc::clone(&late);
    let again = self::owned(HANG);
    again.host().close();
    assert_eq!(again.after_close(move || sender.send(())), Ok(()));
    late.wait(HANG).expect("a hook registered after the close never ran");
}
