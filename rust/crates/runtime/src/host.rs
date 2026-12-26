//! The host runtime: a lattice, the asynchronous file I/O attached to it and a pool of closure frames, started and
//! closed together.

use std::error::Error;
use std::fmt;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

use euhedral_core::control_plane::{ControlPlaneLattice, LatticeError};
use euhedral_core::frames::{FrameBox, TypedFrame};
use euhedral_core::impls::FrameFactory;
use euhedral_core::ingest::{DeadLetterHandle, DeadLetterReason, IngestSink, QueueIngestSink};
use euhedral_data_structures::sync::Callback;
use euhedral_graph::{Clock, WorkPool, WorkPoolError, WorkPoolSpec};
use euhedral_inference_settings::{Auto, Settings};
use euhedral_io::{AsyncIo, AsyncIoOptions};

use crate::admission::Admissions;
use crate::closing::{Closing, Layer, Layers};
use crate::config::lattice_config;
use crate::once::{AfterWork, OnceFrame};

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

/// A lattice, its asynchronous I/O, a pool of closure frames and the dead letters of that pool, open from
/// [`start`](Self::start).
///
/// - [`close_gracefully`](Self::close_gracefully) closes from the top down: the pool, then the I/O, then the dead
///   letters, then the lattice, each once the layer above it reported it is empty. The pool is empty once every frame
///   it admitted was called, so the follow-ups and I/O of a running frame are taken. The lattice runs the frames
///   queued in it before it closes.
/// - [`close`](Self::close) closes from the bottom up: the lattice at once, then the pool, the I/O and the dead letters.
/// - [`on_complete`](Self::on_complete) hears that the lattice's close has started; after a graceful start the
///   lattice still runs its queued frames, unless [`close`](Self::close) cuts it short.
/// - Dropped without a close, it closes as [`close`](Self::close) does.
///
/// None of these waits: each returns at once, from any thread, a lattice worker's included. Thread safe.
pub struct HostRuntime {
    closing: Arc<Closing<Parts>>,
    /// Sends a frame the pool refused to the dead letters.
    dead_letters: DeadLetterHandle,
    /// The seed of the next unordered frame's routing hash.
    seeds: AtomicU64,
}

/// The layers a [`HostRuntime`] closes.
struct Parts {
    pool: Arc<HostPool>,
    io: Arc<AsyncIo>,
    dead_letters: Arc<QueueIngestSink>,
    lattice: Arc<ControlPlaneLattice>,
}

impl Layers for Parts {
    fn complete_gracefully(&self, layer: Layer) {
        match layer {
            Layer::Pool => {
                if self.pool.admissions.close() {
                    self.pool.frames.complete_gracefully();
                }
            }
            Layer::Io => self.io.complete_gracefully(),
            Layer::DeadLetters => self.dead_letters.complete_gracefully(),
        }
    }

    fn complete(&self, layer: Layer) {
        match layer {
            Layer::Pool => {
                self.pool.admissions.close();
                self.pool.frames.complete();
            }
            Layer::Io => self.io.complete(),
            Layer::DeadLetters => {
                self.dead_letters.complete();
                self.dead_letters.clear();
            }
        }
    }

    fn on_complete(&self, layer: Layer, callback: Callback) -> Result<(), Callback> {
        match layer {
            Layer::Pool => self.pool.frames.on_complete(callback),
            Layer::Io => self.io.on_complete(callback),
            Layer::DeadLetters => self.dead_letters.delegate().on_complete(callback),
        }
    }

    /// The lattice's shutdown waits for its queued frames until `deadline`, the owner's, then closes hard.
    fn lattice_close_gracefully(&self, deadline: Instant) {
        self.lattice
            .close_gracefully(deadline.saturating_duration_since(Instant::now()));
    }

    fn lattice_close(&self) {
        self.lattice.close();
    }
}

/// The host pool and the count of the frames it admitted. A graceful close ends the pool once the count drained.
#[derive(Debug)]
struct HostPool {
    frames: WorkPool<(), OnceFrame>,
    admissions: Admissions,
}

impl HostPool {
    /// Retires one admitted frame; the retire that drains the count after a graceful close ends the pool.
    fn retire(&self) {
        if self.admissions.retire() {
            self.frames.complete_gracefully();
        }
    }
}

/// One admitted unit of work, retired when dropped: after its closure returned or unwound, or with a closure never
/// called. A graceful close of the host waits for every admission, so work parked outside the host pool (behind a
/// device marker, say) holds one while it is parked.
#[derive(Debug)]
pub struct Admission(Weak<HostPool>);

impl Drop for Admission {
    fn drop(&mut self) {
        if let Some(pool) = self.0.upgrade() {
            pool.retire();
        }
    }
}

impl fmt::Debug for HostRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HostRuntime")
            .field("io_operations", &self.closing.layers().io.pending())
            .field("closing", &self.closing.started())
            .finish()
    }
}

impl HostRuntime {
    /// Starts a lattice as [`lattice_config`] describes it, attaches the dead letters, `AsyncIo` built from
    /// `io_options` and a host pool with `host.task-parallelism` partitions. `dead_letter` runs on a worker with each
    /// frame the pool refused after it ended or let go of unrun; dropping the frame tells its closure it never ran.
    ///
    /// Refuses `host.task-parallelism` of 0 and a `host.cpus` that gives the lattice no worker, naming the value; a
    /// lattice, I/O or pool that fails to build is returned as its error, and what was already started is closed.
    pub fn start(
        settings: &Settings,
        io_options: AsyncIoOptions,
        dead_letter: impl Fn(FrameBox, DeadLetterReason) + Send + Sync + 'static,
    ) -> Result<HostRuntime, StartError> {
        let partitions = settings.host.task_parallelism;
        if partitions == 0 {
            return Err(StartError::TaskParallelism(partitions));
        }
        let lattice = ControlPlaneLattice::new(lattice_config(settings)).map_err(StartError::Lattice)?;
        Self::on_lattice(lattice, settings, io_options, dead_letter)
    }

    /// Builds the runtime on `lattice`, not yet started, as [`start`](Self::start) describes, after `start` checked
    /// `host.task-parallelism`; closes `lattice` when it fails.
    pub(crate) fn on_lattice(
        lattice: Arc<ControlPlaneLattice>,
        settings: &Settings,
        io_options: AsyncIoOptions,
        dead_letter: impl Fn(FrameBox, DeadLetterReason) + Send + Sync + 'static,
    ) -> Result<HostRuntime, StartError> {
        let sink = Arc::new(QueueIngestSink::new());
        if let Err(error) = lattice.add_upstream(sink.delegate()) {
            lattice.close();
            return Err(StartError::Lattice(error));
        }
        let dead_letters = DeadLetterHandle::new(Arc::clone(&sink), dead_letter);
        let io = match AsyncIo::attached(&lattice, io_options) {
            Ok(io) => io,
            Err(error) => {
                lattice.close();
                sink.complete();
                return Err(StartError::Io(error));
            }
        };
        let partitions = settings.host.task_parallelism as usize;
        let pool = match WorkPool::attached(&lattice, pool_spec(partitions, dead_letters.clone())) {
            Ok(pool) => pool,
            Err(error) => {
                lattice.close();
                io.complete();
                sink.complete();
                return Err(StartError::Pool(error));
            }
        };
        if lattice.active_workers() == 0 {
            lattice.close();
            pool.complete();
            io.complete();
            sink.complete();
            return Err(StartError::NoWorkers {
                cpus: cpus_named(settings),
            });
        }
        Ok(HostRuntime {
            closing: Closing::attach(Parts {
                pool: Arc::new(HostPool {
                    frames: pool,
                    admissions: Admissions::default(),
                }),
                io,
                dead_letters: sink,
                lattice,
            }),
            dead_letters,
            seeds: AtomicU64::new(0),
        })
    }

    /// The lattice, to attach more sources to.
    pub fn lattice(&self) -> &Arc<ControlPlaneLattice> {
        &self.closing.layers().lattice
    }

    /// The asynchronous I/O attached to the lattice. Its `on_complete` is the runtime's.
    pub fn io(&self) -> &Arc<AsyncIo> {
        &self.closing.layers().io
    }

    /// The dead letters: send a frame a layer above this one refused, so that it ends where the runtime's own refusals do.
    pub fn dead_letters(&self) -> &DeadLetterHandle {
        &self.dead_letters
    }

    /// Offers `work` to the host pool as an unordered frame: a worker calls it with `true`, or it is called with `false`
    /// when the frame is ended without running (see [`OnceFrame`]). It is called exactly once either way.
    ///
    /// The pool admits the frame until a graceful close has drained it: before that close, and after it while a frame
    /// it admitted has not yet been called, so the follow-up a running frame spawns is admitted. A frame it refuses
    /// goes to the dead letters with [`DeadLetterReason::SourceCompleted`], uncalled, until they have ended; after that
    /// it comes back to the caller. Thread safe.
    pub fn spawn_unordered(&self, work: impl FnOnce(bool) + Send + 'static) -> Result<(), FrameBox> {
        self.spawn(|seed, admission| {
            OnceFrame::unordered(seed, move |ran| {
                let _admission = admission;
                work(ran);
            })
        })
    }

    /// Offers an unordered host step and calls `next` from the step's finalizer with any value it produced.
    /// An unrun step receives `false` once and cannot hand off a successor. An accepted step holds admission until
    /// it and its finalizer settle, so that a graceful close still admits the follow-up.
    pub fn spawn_then<T: Send + 'static>(
        &self,
        step: impl FnOnce(bool) -> Option<T> + Send + 'static,
        next: impl FnOnce(T) + Send + 'static,
    ) -> Result<(), FrameBox> {
        self.spawn(|seed, admission| {
            OnceFrame::transition(seed, move |ran| {
                let staged = step(ran);
                if !ran {
                    return None;
                }
                staged.map(|staged| -> AfterWork {
                    Box::new(move || {
                        let _admission = admission;
                        next(staged);
                    })
                })
            })
        })
    }

    fn spawn(&self, make: impl FnOnce(u64, Option<Admission>) -> TypedFrame<OnceFrame>) -> Result<(), FrameBox> {
        let seed = self.seeds.fetch_add(1, Ordering::Relaxed);
        let pool = &self.closing.layers().pool;
        let Some(admitted) = self.admit() else {
            return self
                .dead_letters
                .try_send(make(seed, None).into_box(), DeadLetterReason::SourceCompleted);
        };
        let frame = make(seed, Some(admitted));
        match pool.frames.offer_by_hash(frame) {
            Ok(()) => Ok(()),
            Err(refused) => self
                .dead_letters
                .try_send(refused.into_box(), DeadLetterReason::SourceCompleted),
        }
    }

    /// Counts one unit of work in until the returned [`Admission`] is dropped, so a graceful close waits for it, and
    /// the work may still spawn follow-ups and submit I/O while the close is under way. `None` once the pool has
    /// drained: the host no longer takes work, and the caller reports the refusal. Thread safe.
    pub fn admit(&self) -> Option<Admission> {
        let pool = &self.closing.layers().pool;
        pool.admissions.admit().then(|| Admission(Arc::downgrade(pool)))
    }

    /// Starts the graceful close: the pool ends once every frame it admitted was called, then the I/O once nothing is
    /// in flight, then the dead letters once none is queued, then the lattice closes once its workers have run every
    /// frame queued in them. A frame waiting on a gate that never opens keeps it waiting: [`close`](Self::close)
    /// forces. A frame an I/O completion spawns once every frame the pool admitted was called goes to the dead letters.
    /// The lattice, once the layers above it ended, waits for the frames queued in it until `deadline`, the owner's:
    /// then it closes as [`close`](Self::close) does, and a worker still inside a frame finishes that call on its own.
    /// Returns at once; idempotent; a no-op after [`close`](Self::close). Thread safe.
    pub fn close_gracefully(&self, deadline: Instant) {
        self.closing.close_gracefully(deadline);
    }

    /// Forces the close: closes the lattice at once, freeing the frames queued in it unrun, then ends the pool, the
    /// I/O and the dead letters, dropping what they hold. Takes over a graceful close under way, the lattice's wait
    /// included, so the owner that started a graceful close forces it through a shared handle. Returns at once;
    /// idempotent. Thread safe.
    pub fn close(&self) {
        self.closing.force();
    }

    /// Runs `callback` once the lattice's close has started, by either close; at once, on the caller, if it has. After a
    /// graceful start the lattice still runs the frames queued in it, unless [`close`](Self::close) cuts it short.
    /// Otherwise it runs on the thread that starts the lattice's close, which may be a worker, so it must not wait.
    /// Hands the callback back when one is registered already or another registration is in progress. Thread safe.
    pub fn on_complete(&self, callback: Callback) -> Result<(), Callback> {
        self.closing.on_complete(callback)
    }
}

impl Drop for HostRuntime {
    /// Without a close, starts [`close`](Self::close) and returns at once; after either close, does nothing.
    fn drop(&mut self) {
        if self.closing.started() {
            return;
        }
        self.closing.force();
    }
}

/// The pool of closure frames: `partitions` partitions, no waits, no reuse of frames (they are built by the callers),
/// and frames still held when it completes sent to `dead_letters`.
fn pool_spec(partitions: usize, dead_letters: DeadLetterHandle) -> WorkPoolSpec<(), OnceFrame> {
    WorkPoolSpec::new(partitions, 0, Clock::wall(), |_recycler| {
        FrameFactory::new(|id, ()| OnceFrame::unordered(id, |_| {}), |(), _frame| {})
    })
    .with_frame_capacity(0)
    .with_dead_letters(dead_letters)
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
