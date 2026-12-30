use std::cell::Cell;
use std::sync::Once;
use std::sync::atomic::AtomicU32;

use euhedral_inference_runtime::HostRuntime;
use euhedral_io::AsyncIoOptions;
use test_host::host_settings;

use super::*;
use crate::runtime::Ended;
use crate::runtime::Teardown;
use crate::tasks::Tasks;

/// A runtime stand-in that counts its drops.
struct Counted(Arc<AtomicU32>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
    }
}

#[test]
fn a_runtime_nobody_else_holds_is_handed_back_with_its_owner_and_nothing_is_closed() {
    let drops = Arc::new(AtomicU32::new(0));
    let runtime = Arc::new(Counted(Arc::clone(&drops)));
    let (back, _owner) = sole(runtime, RuntimeOwner::idle(), Closing::Forced, 0).expect("the only handle");
    assert_eq!(drops.load(Ordering::Acquire), 0);
    drop(back);
    assert_eq!(drops.load(Ordering::Acquire), 1);
}

thread_local! {
    static EXTRA_REPORTS: Cell<usize> = const { Cell::new(0) };
}

struct RetentionLog;

impl log::Log for RetentionLog {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() == log::Level::Error
    }

    fn log(&self, record: &log::Record<'_>) {
        if self.enabled(record.metadata())
            && record
                .args()
                .to_string()
                .contains("64 bytes of device memory stay allocated")
        {
            EXTRA_REPORTS.with(|count| count.set(count.get() + 1));
        }
    }

    fn flush(&self) {}
}

#[test]
fn a_shared_runtime_keeps_its_bytes_and_closes_with_the_requested_policy() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        log::set_logger(&RetentionLog).expect("test retention logger");
        log::set_max_level(log::LevelFilter::Error);
    });
    EXTRA_REPORTS.with(|count| count.set(0));
    let settings = host_settings();
    let host = Arc::new(HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _| drop(frame)).unwrap());
    let tasks = Arc::new(Tasks::attach(host.lattice(), 2, 1, host.dead_letters().clone(), || false).unwrap());
    let teardown = Teardown::new(Arc::clone(&host), tasks);
    teardown.device_bytes.store(64, Ordering::Release);
    let drops = Arc::new(AtomicU32::new(0));
    let runtime = Arc::new(Counted(Arc::clone(&drops)));
    let other = Arc::clone(&runtime);

    let result = sole(runtime, RuntimeOwner::over(Arc::clone(&teardown)), Closing::Forced, 64);

    assert!(matches!(result, Err(EngineError::Runtime(message))
        if message.contains("another handle") && message.contains("64 bytes")));
    assert_eq!(
        EXTRA_REPORTS.with(Cell::get),
        0,
        "the close reported before returning its error"
    );
    assert!(host.admit().is_none());
    assert_eq!(teardown.close_by(Closing::Forced), Ended::Forced);
    assert_eq!(teardown.device_bytes.load(Ordering::Acquire), 64);
    drop(other);
    assert_eq!(drops.load(Ordering::Acquire), 0);
}
