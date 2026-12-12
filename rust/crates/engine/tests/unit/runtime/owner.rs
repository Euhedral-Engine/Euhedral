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
