//! The host runtime: a lattice, the asynchronous file I/O attached to it and a pool of closure frames, started and
//! closed together.

use std::error::Error;
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use euhedral_core::control_plane::{ControlPlaneLattice, LatticeError};
use euhedral_core::frames::TypedFrame;
use euhedral_core::impls::FrameFactory;
use euhedral_graph::{Clock, TrackedWorkPool, WorkPool, WorkPoolError, WorkPoolSpec};
use euhedral_inference_settings::{Auto, Settings};
use euhedral_io::{AsyncIo, AsyncIoOptions};

use crate::config::lattice_config;
use crate::handoff::Handoff;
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

/// What a [`HostRuntime`] did not finish when it closed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShutdownError {
    /// Frames of the host pool still queued when the bound passed: they were ended by force and their closures were
    /// called with `false`. Frames that had already left the queue ran to the end and are not counted.
    pub host_frames: usize,
    /// I/O operations still in flight when the lattice closed. They are not forced: forcing an operation drops its
    /// continuation uncalled, so it is left to finish by itself (the I/O completes gracefully).
    pub io_operations: usize,
}

impl fmt::Display for ShutdownError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the host runtime closed with {} host frames forced and {} I/O operations still in flight",
            self.host_frames, self.io_operations
        )
    }
}

impl Error for ShutdownError {}

/// A lattice, its asynchronous I/O and a pool of closure frames.
///
/// Lifecycle: `start`, then any number of [`spawn_unordered`](Self::spawn_unordered) and uses of the lattice and I/O,
/// then [`drain`](Self::drain) (optional, stops intake) and [`close`](Self::close) (consumes the runtime). The thread
/// that starts and closes the runtime is outside the lattice; nothing here waits for a worker.
pub struct HostRuntime {
    pool: Arc<TrackedWorkPool<(), OnceFrame>>,
    io: Arc<AsyncIo>,
    lattice: Arc<ControlPlaneLattice>,
    /// The seed of the next unordered frame's routing hash.
    seeds: AtomicU64,
    ledger: Arc<Ledger>,
}

/// What the frames of the host pool report to the thread that closes the runtime.
struct Ledger {
    /// Sent once, by the frame whose retirement completed the drained pool.
    drained: Handoff<()>,
    sent: AtomicBool,
    /// Frames ended without running.
    unrun: AtomicUsize,
}

impl fmt::Debug for HostRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HostRuntime")
            .field("host_frames", &self.pool.live())
            .field("io_operations", &self.io.pending())
            .finish()
    }
}

impl HostRuntime {
    /// Starts a lattice as [`lattice_config`] describes it, attaches `AsyncIo` built from `io_options` and a host pool
    /// with `host.task-parallelism` partitions.
    ///
    /// Refuses `host.task-parallelism` of 0 and a `host.cpus` that gives the lattice no worker, naming the value; a
    /// lattice, I/O or pool that fails to build is returned as its error, and what was already started is stopped.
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
            Ok(pool) => TrackedWorkPool::new(pool),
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
            pool: Arc::new(pool),
            io,
            lattice,
            seeds: AtomicU64::new(0),
            ledger: Arc::new(Ledger {
                drained: Handoff::empty(),
                sent: AtomicBool::new(false),
                unrun: AtomicUsize::new(0),
            }),
        })
    }

    /// The lattice, to attach more sources to.
    pub fn lattice(&self) -> &Arc<ControlPlaneLattice> {
        &self.lattice
    }

    /// The asynchronous I/O attached to the lattice.
    pub fn io(&self) -> &Arc<AsyncIo> {
        &self.io
    }

    /// Offers `work` to the host pool as an unordered frame: a worker calls it with `true`, or it is called with `false`
    /// when the frame is ended without running (see [`OnceFrame`]). It is called exactly once either way, and a frame
    /// that started has no later call.
    ///
    /// Refused once [`drain`](Self::drain) or [`close`](Self::close) began: the frame comes back untouched and
    /// uncalled, and its closure is called with `false` only when the caller drops it. Thread safe.
    pub fn spawn_unordered(&self, work: impl FnOnce(bool) + Send + 'static) -> Result<(), TypedFrame<OnceFrame>> {
        let seed = self.seeds.fetch_add(1, Ordering::Relaxed);
        if !self.pool.admit() {
            return Err(OnceFrame::unordered(seed, work));
        }
        let pool = Arc::downgrade(&self.pool);
        let ledger = Arc::clone(&self.ledger);
        self.pool.offer_by_hash(OnceFrame::unordered(seed, move |ran| {
            report(&pool, &ledger, ran);
            work(ran);
        }))
    }

    /// Stops intake: the host pool and the I/O refuse new work, and what they admitted keeps running. Idempotent and
    /// thread safe; does not wait.
    pub fn drain(&self) {
        self.pool.complete_gracefully();
        self.io.complete_gracefully();
    }

    /// Drains, waits up to `bound` for the host pool to finish what it admitted, forces what is left, and closes the
    /// lattice.
    ///
    /// The wait is on the caller's thread and ends when the last admitted frame has started, so a frame queued behind
    /// a busy worker runs if it gets its turn within `bound`. After the bound the pool's queued frames are ended by
    /// force (called with `false`) and counted in the error. I/O is drained and never forced: operations in flight when
    /// the lattice closes are counted in the error and finish by themselves, and their continuations run only if a
    /// worker is left to run them, so the caller waits for its own I/O (its hand-offs) before closing. Handles of the
    /// I/O that the caller still holds stay valid and refuse new operations. The lattice's own close waits for its
    /// workers.
    pub fn close(self, bound: Duration) -> Result<(), ShutdownError> {
        self.shut(bound)
    }

    fn shut(&self, bound: Duration) -> Result<(), ShutdownError> {
        self.drain();
        if !bound.is_zero() && !self.pool.is_complete() {
            // A timeout is the answer "not drained within the bound"; what is left is forced below.
            let _ = self.ledger.drained.wait(bound);
        }
        self.pool.complete();
        self.lattice.close();
        let unfinished = ShutdownError {
            host_frames: self.ledger.unrun.load(Ordering::Acquire),
            io_operations: self.io.pending(),
        };
        if unfinished.host_frames == 0 && unfinished.io_operations == 0 {
            Ok(())
        } else {
            Err(unfinished)
        }
    }
}

impl Drop for HostRuntime {
    /// A runtime dropped without `close` is closed with a zero bound: what the pool has not started is forced.
    fn drop(&mut self) {
        let _ = self.shut(Duration::ZERO);
    }
}

/// Retires the admitted unit of the frame that starts or is ended, counts a frame that did not run, and sends the
/// drained mark when that completed the pool.
fn report(pool: &Weak<TrackedWorkPool<(), OnceFrame>>, ledger: &Ledger, ran: bool) {
    if !ran {
        ledger.unrun.fetch_add(1, Ordering::AcqRel);
    }
    if let Some(pool) = pool.upgrade() {
        pool.retire();
        if pool.is_complete() && !ledger.sent.swap(true, Ordering::AcqRel) {
            ledger.drained.send(());
        }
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
