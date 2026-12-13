//! A backend that follows a script, on a host runtime of its own: for testing the process without a device. The binary
//! offers it behind the hidden `--scripted-backend[=hello|endless|hung]` argument when built with the `scripted` feature.

use std::sync::Arc;
use std::sync::mpsc::channel;

use euhedral_inference_api_server::scripted::{Script, ScriptedBackend};
use euhedral_inference_runtime::HostRuntime;
use euhedral_inference_settings::Settings;
use euhedral_io::AsyncIoOptions;

use crate::{Close, StartError, Started};

/// A host runtime on `settings`.
fn host(settings: &Settings) -> Result<Arc<HostRuntime>, StartError> {
    HostRuntime::start(settings, AsyncIoOptions::default(), |_frame, reason| {
        log::warn!("a frame of the host runtime was not run: {reason:?}");
    })
    .map(Arc::new)
    .map_err(|error| StartError::new("Starting the host runtime", [error.to_string()]))
}

/// A scripted backend that follows `script`.
pub fn start_with(settings: &Settings, script: Script) -> Result<Started, StartError> {
    start_scripted(settings, script).map(|(started, _)| started)
}

/// A scripted backend that follows `script`, and the backend itself, for a test that steers its generations.
pub fn start_scripted(settings: &Settings, script: Script) -> Result<(Started, Arc<ScriptedBackend>), StartError> {
    let host = host(settings)?;
    let backend = ScriptedBackend::on(host.lattice());
    backend.set_script(script);
    let stop = (backend.clone(), host.clone());
    let started = Started {
        lattice: host.lattice().clone(),
        backend: backend.clone(),
        io: Some(host.io().clone()),
        shutdown: Box::new(move |close| {
            let (backend, host) = stop;
            backend.release();
            let (closing, started) = channel();
            let heard = host.on_complete(Box::new(move || {
                closing.send(()).ok();
            }));
            if heard.is_err() {
                return Err("the host runtime was closing already".to_owned());
            }
            match close {
                Close::Graceful(deadline) => host.close_gracefully(deadline),
                Close::Forced => host.close(),
            }
            // The lattice's close starts by the deadline at the latest: a graceful close forces itself there.
            started
                .recv()
                .map_err(|_| "the host runtime closed without saying so".to_owned())
        }),
    };
    Ok((started, backend))
}

/// A scripted backend that says `Hello, world`.
pub fn start(settings: &Settings) -> Result<Started, StartError> {
    start_with(settings, Script::hello())
}

/// The script a name stands for: `hello`, `endless` (until cancelled) or `hung` (never ends, even when cancelled).
pub fn script_named(name: &str) -> Option<Script> {
    match name {
        "hello" => Some(Script::hello()),
        "endless" => Some(Script::Endless),
        "hung" => Some(Script::Hung),
        _ => None,
    }
}
