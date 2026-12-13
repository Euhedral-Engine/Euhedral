//! The host runtime of a command: the one the command owns, or the one of the engine it runs. The calling thread only
//! starts a run and waits for its one completion.

use std::sync::Arc;

use euhedral_inference_eval::owned::{HookRefused, OwnedHost};
use euhedral_inference_runtime::HostRuntime;
use euhedral_inference_settings::Settings;
use euhedral_io::AsyncIo;

/// A host runtime a command runs its work on.
pub(crate) struct Rig {
    host: Arc<HostRuntime>,
    /// Present for a host the command started; the engine's owner closes the host of an engine.
    owned: Option<OwnedHost>,
}

impl Rig {
    /// Starts the runtime the settings describe; its graceful close waits `server.shutdown-timeout`. For a command with
    /// no engine.
    pub(crate) fn start(settings: &Settings) -> Result<Rig, String> {
        let owned = OwnedHost::start(settings).map_err(|error| error.to_string())?;
        Ok(Rig {
            host: Arc::clone(owned.host()),
            owned: Some(owned),
        })
    }

    /// The runtime of the engine the command runs, which the command's work ends on before the engine's owner shuts
    /// down: [`stop`](Self::stop) leaves the host to it.
    pub(crate) fn over(host: &Arc<HostRuntime>) -> Rig {
        Rig {
            host: Arc::clone(host),
            owned: None,
        }
    }

    /// Has `hook` run once the host's close has reached the lattice (see [`OwnedHost::after_close`]). Refused for the
    /// host of an engine, and for a second hook.
    pub(crate) fn after_close(&self, hook: impl Fn() + Send + Sync + 'static) -> Result<(), HookRefused> {
        self.owned.as_ref().ok_or(HookRefused::NotOwned)?.after_close(hook)
    }

    pub(crate) fn host(&self) -> &Arc<HostRuntime> {
        &self.host
    }

    pub(crate) fn io(&self) -> &Arc<AsyncIo> {
        self.host.io()
    }

    /// Ends the command's use of the host: closes a host the command started (see [`OwnedHost::stop`]), and leaves an
    /// engine's to its owner. Called from the command's own thread, never a worker.
    pub(crate) fn stop(self) {
        if let Some(owned) = self.owned {
            owned.stop();
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test: a failed unwrap is the failure"
)]
#[path = "../tests/unit/rig.rs"]
mod tests;
