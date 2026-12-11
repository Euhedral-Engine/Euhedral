//! The host runtime: a lattice, the asynchronous file I/O attached to it and a pool of closure frames, started and
//! closed together.

use std::error::Error;
use std::fmt;
use std::io;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use euhedral_core::control_plane::{ControlPlaneLattice, LatticeError};
use euhedral_core::frames::TypedFrame;
use euhedral_core::impls::FrameFactory;
use euhedral_core::utils::FlowContext;
use euhedral_graph::{Clock, TrackedWorkPool, WorkPool, WorkPoolError, WorkPoolSpec};
use euhedral_inference_settings::{Auto, Settings};
use euhedral_io::{AsyncIo, AsyncIoOptions};

use crate::config::lattice_config;
use crate::handoff::{Handoff, wait_until};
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

/// Why [`HostRuntime::close`] did not end clean.
pub enum ShutdownError {
    /// `close` was called on a lattice worker, which would wait for itself. Nothing was stopped: the runtime is handed
    /// back, to be closed from a thread outside the lattice.
    OnWorker(HostRuntime),
    /// The runtime is closed, and what the bound did not cover was forced.
    Forced {
        /// Frames of the host pool whose closures were called with `false` (ended without running) by the time the
        /// lattice's close returned: the frames still queued when the bound passed and the frames a worker held and
        /// never started. Frames that started ran to the end and are not counted. The lattice's close waits for its
        /// workers up to its shutdown timeout; a frame a worker still holds after that is called later, and is not
        /// counted.
        host_frames: usize,
        /// I/O operations in flight when the bound passed. Each was abandoned by force: its continuation is never
        /// called (and RustEE keeps it, with its buffer, for as long as the operation is in the device), so nothing
        /// may wait for it.
        io_operations: usize,
    },
}

impl fmt::Debug for ShutdownError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OnWorker(_) => formatter.write_str("OnWorker"),
            Self::Forced {
                host_frames,
                io_operations,
            } => formatter
                .debug_struct("Forced")
                .field("host_frames", host_frames)
                .field("io_operations", io_operations)
                .finish(),
        }
    }
}

impl fmt::Display for ShutdownError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OnWorker(_) => formatter
                .write_str("the host runtime cannot be closed on a lattice worker: close it from another thread"),
            Self::Forced {
                host_frames,
                io_operations,
            } => write!(
                formatter,
                "the host runtime closed with {host_frames} host frames and {io_operations} I/O operations ended by force"
            ),
        }
    }
}

impl Error for ShutdownError {}

/// A lattice, its asynchronous I/O and a pool of closure frames.
///
/// Lifecycle, each step one-shot:
/// - Open: after [`start`](Self::start). [`spawn_unordered`](Self::spawn_unordered) and the lattice and I/O take work.
/// - Draining: after [`drain`](Self::drain), which stops the pool's intake only. What the pool admitted keeps running
///   and the I/O still takes operations.
/// - Closed: after [`close`](Self::close), or after the drop of a runtime that was not closed. Nothing is left running.
///
/// `close` and the drop of an open runtime belong to a thread outside the lattice. `close` on a worker returns
/// [`ShutdownError::OnWorker`] and leaves the runtime as it was. The drop of an open runtime on a worker forces the
/// pool and the I/O at once and does not wait; it cannot close the lattice, which waits for its workers, so it leaves
/// the lattice open and held for good (the caller's own holders of [`lattice`](Self::lattice) can still close it). The
/// drop of a closed runtime does nothing.
pub struct HostRuntime {
    parts: Parts,
    /// The seed of the next unordered frame's routing hash.
    seeds: AtomicU64,
    /// Set once `close` or the drop closed the runtime.
    closed: bool,
}

/// What the runtime holds.
struct Parts {
    pool: Arc<TrackedWorkPool<(), OnceFrame>>,
    io: Arc<AsyncIo>,
    lattice: Arc<ControlPlaneLattice>,
    ledger: Arc<Ledger>,
}

/// What the frames of the host pool report to the thread that closes the runtime.
struct Ledger {
    /// Sent once, by the frame whose retirement completed the drained pool: every admitted frame has finished.
    drained: Handoff<()>,
    sent: AtomicBool,
    /// Frames ended without running.
    unrun: AtomicUsize,
}

impl fmt::Debug for HostRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HostRuntime")
            .field("host_frames", &self.parts.pool.live())
            .field("io_operations", &self.parts.io.pending())
            .field("closed", &self.closed)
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
            parts: Parts {
                pool: Arc::new(pool),
                io,
                lattice,
                ledger: Arc::new(Ledger {
                    drained: Handoff::empty(),
                    sent: AtomicBool::new(false),
                    unrun: AtomicUsize::new(0),
                }),
            },
            seeds: AtomicU64::new(0),
            closed: false,
        })
    }

    /// The lattice, to attach more sources to.
    pub fn lattice(&self) -> &Arc<ControlPlaneLattice> {
        &self.parts.lattice
    }

    /// The asynchronous I/O attached to the lattice.
    pub fn io(&self) -> &Arc<AsyncIo> {
        &self.parts.io
    }

    /// Offers `work` to the host pool as an unordered frame: a worker calls it with `true`, or it is called with `false`
    /// when the frame is ended without running (see [`OnceFrame`]). It is called exactly once either way, and a frame
    /// that started has no later call.
    ///
    /// Refused once [`drain`](Self::drain) or [`close`](Self::close) began: the frame comes back untouched and
    /// uncalled, and its closure is called with `false` only when the caller drops it. Thread safe.
    pub fn spawn_unordered(&self, work: impl FnOnce(bool) + Send + 'static) -> Result<(), TypedFrame<OnceFrame>> {
        let seed = self.seeds.fetch_add(1, Ordering::Relaxed);
        if !self.parts.pool.admit() {
            return Err(OnceFrame::unordered(seed, work));
        }
        let pool = Arc::downgrade(&self.parts.pool);
        let ledger = Arc::clone(&self.parts.ledger);
        self.parts.pool.offer_by_hash(OnceFrame::unordered(seed, move |ran| {
            let _retire = Retire { pool, ledger: &ledger };
            if !ran {
                ledger.unrun.fetch_add(1, Ordering::AcqRel);
            }
            work(ran);
        }))
    }

    /// Stops the host pool's intake: [`spawn_unordered`](Self::spawn_unordered) refuses from now on, and the frames
    /// the pool admitted keep running. The I/O stays open, so an admitted frame can still submit operations. Idempotent
    /// and thread safe; does not wait.
    pub fn drain(&self) {
        self.parts.pool.complete_gracefully();
    }

    /// Closes the runtime, keeping all admitted work up to `bound` and forcing only what is left.
    ///
    /// In order, on the calling thread:
    /// 1. stops the pool's intake and waits until every admitted frame has finished, up to `bound`;
    /// 2. stops the I/O's intake and waits until no operation is in flight (each continuation's frame handed out), for
    ///    what remains of `bound`; frames that ran in step 1 could submit I/O, and it finishes here;
    /// 3. forces what is left: the pool's queued frames are called with `false`, then the in-flight I/O operations are
    ///    abandoned (their continuations are never called), and the lattice is closed.
    ///
    /// Returns `Ok` when nothing was forced, and [`ShutdownError::Forced`] with exactly what was. A zero `bound` forces
    /// whatever has not started or finished at once. I/O handles the caller still holds stay valid and refuse new
    /// operations. The lattice's close waits for its workers, up to its shutdown timeout.
    ///
    /// Call it from a thread outside the lattice: on a worker it returns [`ShutdownError::OnWorker`] with the runtime
    /// untouched, and nothing waits.
    pub fn close(mut self, bound: Duration) -> Result<(), ShutdownError> {
        if on_worker() {
            return Err(ShutdownError::OnWorker(self));
        }
        self.closed = true;
        self.parts.shut(bound)
    }
}

impl Parts {
    fn shut(&self, bound: Duration) -> Result<(), ShutdownError> {
        let io_operations = self.settle(bound);
        self.lattice.close();
        let host_frames = self.ledger.unrun.load(Ordering::Acquire);
        if host_frames == 0 && io_operations == 0 {
            Ok(())
        } else {
            Err(ShutdownError::Forced {
                host_frames,
                io_operations,
            })
        }
    }

    /// Everything of the close but the lattice's: keeps the work admitted up to `bound`, then forces the pool and the
    /// I/O, in that order. Returns the number of I/O operations abandoned.
    /// Waits only for a non-zero `bound`, so a zero one is safe on a worker.
    fn settle(&self, bound: Duration) -> usize {
        let start = Instant::now();
        self.pool.complete_gracefully();
        if !bound.is_zero() && !self.pool.is_complete() {
            // A timeout is the answer "not drained within the bound"; what is left is forced below.
            let _ = self.ledger.drained.wait(bound);
        }
        self.io.complete_gracefully();
        if !bound.is_zero() {
            // The same answer for the I/O: what is still in flight is forced below.
            let _ = wait_until(bound.saturating_sub(start.elapsed()), || self.io.pending() == 0);
        }
        self.pool.complete();
        let io_operations = self.io.pending();
        self.io.complete();
        io_operations
    }
}

impl Drop for HostRuntime {
    /// A runtime dropped without `close` is closed with a zero bound: what the pool has not started and the I/O has
    /// not finished is forced. On a lattice worker the lattice is left open and held for good, because closing it
    /// there waits for the worker itself.
    fn drop(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if on_worker() {
            self.parts.settle(Duration::ZERO);
            mem::forget(Arc::clone(&self.parts.lattice));
            return;
        }
        let _ = self.parts.shut(Duration::ZERO);
    }
}

/// Whether the calling thread is a lattice worker: a worker holds a [`FlowContext`] for as long as it runs, in a
/// release build too.
fn on_worker() -> bool {
    FlowContext::with(|context| context.is_some())
}

/// Retires the admitted unit of a frame when it drops, after the frame's work returned (or unwound), and sends the
/// drained mark when that completed the pool.
struct Retire<'a> {
    pool: Weak<TrackedWorkPool<(), OnceFrame>>,
    ledger: &'a Ledger,
}

impl Drop for Retire<'_> {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.upgrade() {
            pool.retire();
            if pool.is_complete() && !self.ledger.sent.swap(true, Ordering::AcqRel) {
                self.ledger.drained.send(());
            }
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
