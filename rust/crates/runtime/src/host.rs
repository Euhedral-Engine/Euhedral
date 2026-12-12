//! The host runtime: a lattice, the asynchronous file I/O attached to it and a pool of closure frames, started and
//! closed together.

use std::error::Error;
use std::fmt;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use euhedral_core::control_plane::{CloseHandle, ControlPlaneLattice, LatticeError};
use euhedral_core::frames::TypedFrame;
use euhedral_core::impls::FrameFactory;
use euhedral_graph::{Clock, WorkPool, WorkPoolError, WorkPoolSpec};
use euhedral_inference_settings::{Auto, Settings};
use euhedral_io::{AsyncIo, AsyncIoOptions};

use crate::config::lattice_config;
use crate::once::OnceFrame;

/// Why [`HostRuntime::start`] refused or failed.
#[derive(Debug)]
pub enum StartError {
    /// `host.task-parallelism` is 0: the host pool needs at least one partition.
    TaskParallelism(u32),
    /// `host.cpus` leaves the lattice no worker.
    NoWorkers { cpus: String },
    /// The lattice would not start.
    Lattice(LatticeError),
    /// The asynchronous I/O would not open.
    Io(io::Error),
    /// The host pool would not build.
    Pool(WorkPoolError),
}

impl fmt::Display for StartError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TaskParallelism(count) => {
                write!(formatter, "host.task-parallelism must be at least 1, got {count}")
            }
            Self::NoWorkers { cpus } => {
                write!(
                    formatter,
                    "host.cpus names no CPU of this machine a worker can run on: {cpus}"
                )
            }
            Self::Lattice(error) => write!(formatter, "the lattice would not start: {error}"),
            Self::Io(error) => write!(formatter, "the asynchronous I/O would not open: {error}"),
            Self::Pool(error) => write!(formatter, "the host pool would not build: {error:?}"),
        }
    }
}

impl Error for StartError {}

/// A lattice, its asynchronous I/O and a pool of closure frames.
///
/// Open from [`start`](Self::start) until [`close`](Self::close), or until the drop of a runtime that was not closed,
/// which starts the same shutdown. The shutdown is the last step: a caller with work to finish finishes it first. It
/// returns at once, from any thread, a lattice worker's included, and:
/// - denies everything that has not entered the lattice: [`spawn_unordered`](Self::spawn_unordered) and the I/O refuse
///   new work, the frames still queued in the host pool are dropped unrun (each closure is called with `false`, once,
///   on the thread that drops its frame), and I/O operations not yet handed to the lattice are dropped with the I/O;
/// - gives the frames already inside the lattice up to `server.shutdown_timeout`, then the lattice drops what is
///   left, best effort.
pub struct HostRuntime {
    pool: WorkPool<(), OnceFrame>,
    io: Arc<AsyncIo>,
    lattice: Arc<ControlPlaneLattice>,
    /// How long the frames inside the lattice may run once the shutdown began: `server.shutdown_timeout`.
    shutdown_timeout: Duration,
    /// The seed of the next unordered frame's routing hash.
    seeds: AtomicU64,
    /// Set once the shutdown began.
    closed: bool,
}

impl fmt::Debug for HostRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HostRuntime")
            .field("io_operations", &self.io.pending())
            .field("shutdown_timeout", &self.shutdown_timeout)
            .field("closed", &self.closed)
            .finish()
    }
}

impl HostRuntime {
    /// Starts a lattice as [`lattice_config`] describes it, attaches `AsyncIo` built from `io_options` and a host pool
    /// with `host.task-parallelism` partitions. The shutdown gives the lattice's frames `server.shutdown_timeout`.
    ///
    /// Refuses `host.task-parallelism` of 0 and a `host.cpus` that gives the lattice no worker, naming the value; a
    /// lattice, I/O or pool that fails to build is returned as its error, and what was already started is closed.
    pub fn start(settings: &Settings, io_options: AsyncIoOptions) -> Result<HostRuntime, StartError> {
        let partitions = settings.host.task_parallelism;
        if partitions == 0 {
            return Err(StartError::TaskParallelism(partitions));
        }
        let lattice = ControlPlaneLattice::new(lattice_config(settings)).map_err(StartError::Lattice)?;
        let io = match AsyncIo::attached(&lattice, io_options) {
            Ok(io) => io,
            Err(error) => {
                lattice.close();
                return Err(StartError::Io(error));
            }
        };
        let pool = match WorkPool::attached(&lattice, pool_spec(partitions as usize)) {
            Ok(pool) => pool,
            Err(error) => {
                io.complete();
                lattice.close();
                return Err(StartError::Pool(error));
            }
        };
        if lattice.active_workers() == 0 {
            io.complete();
            pool.complete();
            lattice.close();
            return Err(StartError::NoWorkers {
                cpus: cpus_named(settings),
            });
        }
        Ok(HostRuntime {
            pool,
            io,
            lattice,
            shutdown_timeout: settings.server.shutdown_timeout,
            seeds: AtomicU64::new(0),
            closed: false,
        })
    }

    /// The lattice, to attach more sources to.
    pub fn lattice(&self) -> &Arc<ControlPlaneLattice> {
        &self.lattice
    }

    /// The asynchronous I/O attached to the lattice. A handle kept past the shutdown refuses new operations.
    pub fn io(&self) -> &Arc<AsyncIo> {
        &self.io
    }

    /// Offers `work` to the host pool as an unordered frame: a worker calls it with `true`, or it is called with `false`
    /// when the frame is ended without running (see [`OnceFrame`]). It is called exactly once either way, and a frame
    /// that started has no later call.
    ///
    /// Refused once the shutdown began: the frame comes back untouched and uncalled, and its closure is called with
    /// `false` only when the caller drops it. Thread safe.
    pub fn spawn_unordered(&self, work: impl FnOnce(bool) + Send + 'static) -> Result<(), TypedFrame<OnceFrame>> {
        let seed = self.seeds.fetch_add(1, Ordering::Relaxed);
        self.pool.offer_by_hash(OnceFrame::unordered(seed, work))
    }

    /// Shuts the runtime down, as the type describes: denies and drops everything not yet inside the lattice, and
    /// gives the lattice's frames up to `server.shutdown_timeout`. Returns at once, from any thread, with the handle
    /// on the lattice's shutdown ([`CloseHandle::wait`] blocks until it has finished).
    pub fn close(mut self) -> CloseHandle {
        self.closed = true;
        self.shut_down()
    }

    /// Stops the pool's and the I/O's intake, dropping what they hold, then closes the lattice gracefully.
    fn shut_down(&self) -> CloseHandle {
        self.pool.complete();
        self.io.complete();
        self.lattice.close_gracefully(self.shutdown_timeout)
    }
}

impl Drop for HostRuntime {
    /// A runtime dropped without `close` starts the same shutdown and does not wait for it; after `close` it does
    /// nothing.
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        self.shut_down();
    }
}

/// The pool of closure frames: `partitions` partitions, no waits and no reuse of frames (they are built by the callers).
fn pool_spec(partitions: usize) -> WorkPoolSpec<(), OnceFrame> {
    WorkPoolSpec::new(partitions, 0, Clock::wall(), |_recycler| {
        FrameFactory::new(|id, ()| OnceFrame::ordered(id, |_| {}), |(), _frame| {})
    })
    .with_frame_capacity(0)
}

/// The CPUs `host.cpus` names, as the error reports them.
fn cpus_named(settings: &Settings) -> String {
    match &settings.host.cpus {
        Auto::Value(cpus) => cpus.ids().map(|cpu| cpu.to_string()).collect::<Vec<_>>().join(","),
        Auto::Auto => "auto".to_string(),
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "the tests wait on their own thread with a hang deadline"
)]
#[path = "../tests/unit/host.rs"]
mod tests;
