//! The engine's work pool: the frames of its host work, ordered by kind and chain, and the ones that wait for a marker
//! of a device lane.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::frames::{Frame, FrameError, FrameHeader, TypedFrame};
use euhedral_core::impls::FrameFactory;
use euhedral_core::ingest::{DeadLetterHandle, DeadLetterReason};
use euhedral_data_structures::sync::Callback;
use euhedral_graph::{Clock, Deferrable, LanePool, Marker, Wait, WorkPool, WorkPoolError, WorkPoolSpec};

use crate::context::DeviceContext;
use crate::frames::{Kind, Task, step, unordered_step};

/// What a task calls once: `true` when it ran on a worker, `false` when it never did.
type Work = Box<dyn FnOnce(bool) + Send>;

/// A closure that runs once, after its marker when it has one. It is called with `true` on the worker that runs it,
/// and with `false` when the frame ends without running (killed, refused and dropped, or let go of by a pool that
/// completed), so a continuation it holds is released on every path.
pub struct EngineTask {
    work: Option<Work>,
    after: Option<Marker>,
    context: DeviceContext,
}

impl EngineTask {
    /// A task that runs `work` once, with `true`, on a worker, and with `false` when it ends unrun. It waits for no
    /// marker until [`Tasks::after`] says which.
    pub(crate) fn new(work: impl FnOnce(bool) + Send + 'static) -> Self {
        Self {
            work: Some(Box::new(work)),
            after: None,
            context: DeviceContext::default(),
        }
    }
}

impl EngineTask {
    /// A task with no work, for a pooled frame that is filled before it is offered.
    pub(crate) fn empty(context: DeviceContext) -> Self {
        Self {
            work: None,
            after: None,
            context,
        }
    }
}

impl Frame for EngineTask {
    fn execute(&mut self, _header: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(work) = self.work.take() {
            work(true);
        }
        Ok(())
    }
}

impl Drop for EngineTask {
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            work(false);
        }
    }
}

impl fmt::Debug for EngineTask {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EngineTask")
            .field("pending", &self.work.is_some())
            .field("after", &self.after)
            .finish()
    }
}

impl Deferrable for EngineTask {
    /// The timeline is the marker's lane; markers of one lane rise with their values.
    fn wait(&self) -> Option<Wait> {
        self.after.map(|marker| Wait::Timeline {
            timeline: usize::from(marker.lane.0),
            marker: marker.value,
        })
    }

    fn is_ready(&self, _now: Instant) -> bool {
        self.after.is_none_or(|marker| self.context.is_over(marker))
    }
}

/// The spec of the engine's work pool.
pub(crate) type PoolSpec = WorkPoolSpec<DeviceContext, EngineTask>;

/// The engine's work pool and where its refusals go.
pub struct Tasks {
    pool: WorkPool<DeviceContext, EngineTask>,
    /// The lanes' context, once they are opened; the pool's health check and the frames that wait read it.
    context: Arc<OnceLock<DeviceContext>>,
    dead_letters: DeadLetterHandle,
    /// The seed of the next unordered frame's routing hash.
    seeds: AtomicU64,
}

impl fmt::Debug for Tasks {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tasks").finish_non_exhaustive()
    }
}

impl Tasks {
    /// A pool of `partitions` partitions on `lattice`, with a timeline for each of `lanes` lane ids. Every readiness
    /// visit of a partition calls `poisoned`: once the device is poisoned the lanes are declared dead, which ends every
    /// wait on them. Frames the pool refuses go to `dead_letters`.
    pub(crate) fn attach(
        lattice: &ControlPlaneLattice,
        partitions: usize,
        lanes: usize,
        dead_letters: DeadLetterHandle,
        poisoned: impl Fn() -> bool + Send + Sync + 'static,
    ) -> Result<Self, WorkPoolError> {
        Self::on(partitions, lanes, dead_letters, poisoned, |spec| {
            WorkPool::attached(lattice, spec)
        })
    }

    /// As [`attach`](Self::attach), the pool built from its spec by `build`.
    pub(crate) fn on(
        partitions: usize,
        lanes: usize,
        dead_letters: DeadLetterHandle,
        poisoned: impl Fn() -> bool + Send + Sync + 'static,
        build: impl FnOnce(PoolSpec) -> Result<WorkPool<DeviceContext, EngineTask>, WorkPoolError>,
    ) -> Result<Self, WorkPoolError> {
        let context = Arc::new(OnceLock::<DeviceContext>::new());
        let watched = Arc::clone(&context);
        let spec = WorkPoolSpec::new(partitions, lanes, Clock::wall(), |_recycler| {
            FrameFactory::new(
                |id, context| TypedFrame::new(FrameHeader::new(id), EngineTask::empty(context)),
                |context, frame| frame.context = context,
            )
        })
        .with_frame_capacity(0)
        .with_dead_letters(dead_letters.clone())
        .with_readiness(move |_partition, _limit, _emit| {
            if let Some(context) = watched.get() {
                context.check_health(poisoned());
            }
        });
        Ok(Self {
            pool: build(spec)?,
            context,
            dead_letters,
            seeds: AtomicU64::new(0),
        })
    }

    /// Opens the pool's waits on `lanes`. Hands them back when they were opened already.
    pub(crate) fn watch(&self, lanes: Arc<LanePool>) -> Result<(), Arc<LanePool>> {
        self.context
            .set(DeviceContext::over(Arc::clone(&lanes)))
            .map_err(|_| lanes)
    }

    /// Runs `work` once on a worker, in the order of the frames of `kind` and `chain` offered before and after it.
    /// `work` is not called when the pool refuses it, which returns `false`.
    pub(crate) fn run(&self, kind: Kind, chain: usize, work: impl FnOnce() + Send + 'static) -> bool {
        self.offer(step(kind, chain, work))
    }

    /// Offers `task` to the pool, ordered with the frames of its id hash. A task the pool refuses goes to the dead
    /// letters, and is dropped unrun when they refuse it too; `false` then.
    pub(crate) fn offer(&self, task: Task) -> bool {
        match self.pool.offer_by_hash(task) {
            Ok(()) => true,
            Err(refused) => {
                self.refuse(refused);
                false
            }
        }
    }

    /// Offers `task` to the pool, to run once the lane of `marker` reached it (or the lanes were declared dead: the
    /// task then learns of the failure by what it finds). It is dropped unrun when the lanes are not open.
    pub(crate) fn after(&self, marker: Marker, mut task: Task) -> bool {
        let Some(context) = self.context.get() else {
            self.refuse(task);
            return false;
        };
        task.after = Some(marker);
        task.context = context.clone();
        self.offer(task)
    }

    /// Runs `work` once on any worker: it keeps no order with other frames. `work` is not called when the pool
    /// refuses it, which returns `false`.
    pub(crate) fn unordered(&self, work: impl FnOnce() + Send + 'static) -> bool {
        let seed = self.seeds.fetch_add(1, Ordering::Relaxed);
        self.offer(unordered_step(seed, work))
    }

    /// Sends a task the pool refused to the dead letters; it ends there, or here when they have ended, never run.
    fn refuse(&self, task: Task) {
        drop(
            self.dead_letters
                .try_send(task.into_box(), DeadLetterReason::SourceCompleted),
        );
    }

    /// Asks the pool to end once it holds nothing. Offers are taken until it has.
    pub(crate) fn complete_gracefully(&self) {
        self.pool.complete_gracefully();
    }

    /// Ends the pool at once: the frames it holds go to the dead letters, unrun.
    pub(crate) fn complete(&self) {
        self.pool.complete();
    }

    /// Runs `callback` once the pool has ended (see [`WorkPool::on_complete`]).
    pub(crate) fn on_complete(&self, callback: Callback) -> Result<(), Callback> {
        self.pool.on_complete(callback)
    }
}

#[cfg(test)]
#[path = "../tests/unit/tasks.rs"]
mod tests;
