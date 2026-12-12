//! The host runtime of the commands that move files and need no device: a [`HostRuntime`] the command owns. The
//! calling thread only starts a run and waits for its one completion.

use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::Settings;
use euhedral_io::{AsyncIo, AsyncIoOptions};

/// What a command runs when its host's close has reached the lattice, whichever close it was.
type AfterClose = Box<dyn Fn() + Send + Sync>;

/// A running host runtime and the time its graceful close may take.
pub struct Rig {
    host: Arc<HostRuntime>,
    timeout: Duration,
    closed: Arc<Handoff<()>>,
    after: Arc<OnceLock<AfterClose>>,
}

impl Rig {
    /// Starts the runtime the settings describe; its graceful close waits `server.shutdown-timeout`.
    pub fn start(settings: &Settings) -> Result<Rig, String> {
        let host = HostRuntime::start(settings, AsyncIoOptions::default(), |frame, _| drop(frame))
            .map_err(|error| error.to_string())?;
        let (closed, after) = (Handoff::new(), Arc::new(OnceLock::<AfterClose>::new()));
        let (sender, hook) = (Arc::clone(&closed), Arc::clone(&after));
        host.on_complete(Box::new(move || {
            sender.send(());
            if let Some(after) = hook.get() {
                after();
            }
        }))
        .map_err(|_| "the host runtime's close was claimed before the command could".to_owned())?;
        Ok(Rig {
            host: Arc::new(host),
            timeout: settings.server.shutdown_timeout,
            closed,
            after,
        })
    }

    /// Has `hook` run once the host's close has reached the lattice, by the graceful close or the forced one, on the
    /// thread that closed it (so it must not wait); at once when it has. Only the first hook is kept. Idempotent hooks
    /// only: a close racing the registration may run it twice.
    pub fn after_close(&self, hook: impl Fn() + Send + Sync + 'static) {
        if self.after.set(Box::new(hook)).is_ok()
            && self.closed.is_set()
            && let Some(after) = self.after.get()
        {
            after();
        }
    }

    pub fn host(&self) -> &Arc<HostRuntime> {
        &self.host
    }

    pub fn io(&self) -> &Arc<AsyncIo> {
        self.host.io()
    }

    /// Closes the runtime gracefully, waiting for the work admitted on it up to the shutdown timeout, then forces the
    /// close. Returns once the close has reached the lattice. Called from the command's own thread, never a worker.
    pub fn stop(self) {
        let timeout = self.timeout;
        self.stop_within(timeout);
    }

    /// As [`stop`](Self::stop) with `timeout` for the graceful close.
    pub fn stop_within(self, timeout: Duration) {
        self.host.close_gracefully(Instant::now() + timeout);
        if self.closed.wait(timeout).is_err() {
            self.host.close();
            // The forced close starts the lattice's close, which the callback reports.
            let _ = self.closed.wait(timeout);
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "a test: a failed unwrap is the failure, a stop runs on a thread of its own, and a hang deadline names what never happened"
)]
#[path = "../tests/unit/rig.rs"]
mod tests;
