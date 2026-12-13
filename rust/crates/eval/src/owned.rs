//! A host runtime a command owns: it starts it, runs work on it, and ends it with a graceful close that is forced when
//! it does not finish in time. A command that also runs an engine does not own one: it runs on the engine's host
//! runtime, which the engine's owner closes.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::Settings;
use euhedral_io::AsyncIoOptions;
use thiserror::Error;

/// What a command runs when its host's close has reached the lattice, whichever close it was.
type AfterClose = Box<dyn Fn() + Send + Sync>;

/// How an owned host's close ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Closed {
    /// The work admitted on the host ended within the timeout.
    Gracefully,
    /// The graceful close did not reach the lattice within the timeout, so the close was forced.
    ByForce,
}

/// Why the host's start was refused.
#[derive(Debug, Error)]
pub enum StartError {
    /// The host runtime would not start.
    #[error("the host runtime would not start: {0}")]
    Host(String),
    /// Something else had already registered for the close's completion.
    #[error("the host runtime's close was claimed before the command could")]
    Claimed,
}

/// Why a close hook was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum HookRefused {
    /// The host already has a hook; it keeps the first.
    #[error("the host's close already has a hook")]
    Taken,
    /// The host is another owner's: its close is not this command's to hook.
    #[error("the host belongs to the engine: its close is not the command's")]
    NotOwned,
}

/// A running host runtime and the time its graceful close may take. Dropping it ends it as [`stop`](Self::stop) does,
/// so drop it after anything that runs on it.
pub struct OwnedHost {
    host: Arc<HostRuntime>,
    timeout: Duration,
    closed: Arc<Handoff<()>>,
    after: Arc<OnceLock<AfterClose>>,
    stopped: AtomicBool,
}

impl fmt::Debug for OwnedHost {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("OwnedHost").finish_non_exhaustive()
    }
}

impl OwnedHost {
    /// Starts the runtime `settings` describe; its graceful close waits `server.shutdown-timeout`.
    pub fn start(settings: &Settings) -> Result<OwnedHost, StartError> {
        OwnedHost::start_within(settings, settings.server.shutdown_timeout)
    }

    /// As [`start`](Self::start) with `timeout` for the graceful close.
    pub fn start_within(settings: &Settings, timeout: Duration) -> Result<OwnedHost, StartError> {
        let host = HostRuntime::start(settings, AsyncIoOptions::default(), |frame, _| drop(frame))
            .map_err(|error| StartError::Host(error.to_string()))?;
        let (closed, after) = (Handoff::new(), Arc::new(OnceLock::<AfterClose>::new()));
        let (sender, hook) = (Arc::clone(&closed), Arc::clone(&after));
        host.on_complete(Box::new(move || {
            sender.send(());
            if let Some(after) = hook.get() {
                after();
            }
        }))
        .map_err(|_| StartError::Claimed)?;
        Ok(OwnedHost {
            host: Arc::new(host),
            timeout,
            closed,
            after,
            stopped: AtomicBool::new(false),
        })
    }

    /// The runtime, to run work on.
    pub fn host(&self) -> &Arc<HostRuntime> {
        &self.host
    }

    /// The time the graceful close waits before it is forced.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Has `hook` run once the host's close has reached the lattice, by the graceful close or the forced one, on the
    /// thread that closed it (so it must not wait); at once when it has. Only the first hook is kept, and a second is
    /// refused. Idempotent hooks only: a close racing the registration may run it twice.
    pub fn after_close(&self, hook: impl Fn() + Send + Sync + 'static) -> Result<(), HookRefused> {
        self.after.set(Box::new(hook)).map_err(|_| HookRefused::Taken)?;
        if self.closed.is_set()
            && let Some(after) = self.after.get()
        {
            after();
        }
        Ok(())
    }

    /// Closes the runtime gracefully, waiting for the work admitted on it up to the timeout, then forces the close.
    /// Returns once the close has reached the lattice, and how it ended. Called from the command's own thread, never
    /// a worker.
    pub fn stop(self) -> Closed {
        self.close()
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "a command's own thread waits for the close it started, after the work it ran on the host has ended"
    )]
    fn close(&self) -> Closed {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return Closed::Gracefully;
        }
        self.host.close_gracefully(Instant::now() + self.timeout);
        if self.closed.wait(self.timeout).is_ok() {
            return Closed::Gracefully;
        }
        self.host.close();
        // The forced close starts the lattice's close, which the callback reports.
        let _ = self.closed.wait(self.timeout);
        Closed::ByForce
    }
}

impl Drop for OwnedHost {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "a test: a failed unwrap is the failure, a stop runs on a thread of its own, and a hang deadline names what never happened"
)]
#[path = "../tests/unit/owned.rs"]
mod tests;
