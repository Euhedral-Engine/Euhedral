//! The timers of the server: closures that run at a moment of a [`Clock`], on the workers of the lattice.

use std::fmt::{self, Debug, Formatter};
use std::time::Instant;

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::frames::{Frame, FrameError, FrameHeader, TypedFrame};
use euhedral_core::impls::FrameFactory;
use euhedral_graph::{Clock, Deferrable, Wait, WorkPool, WorkPoolError, WorkPoolSpec};

/// What a timer calls once: `true` when its moment came and it ran on a worker, `false` when it never will.
type Work = Box<dyn FnOnce(bool) + Send>;

/// A frame that waits until `at`, then calls its closure.
struct Timer {
    at: Instant,
    work: Option<Work>,
}

impl Frame for Timer {
    fn execute(&mut self, _header: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(work) = self.work.take() {
            work(true);
        }
        Ok(())
    }
}

impl Drop for Timer {
    /// A timer that never ran (the pool completed, or refused it) tells its closure so.
    fn drop(&mut self) {
        if let Some(work) = self.work.take() {
            work(false);
        }
    }
}

impl Deferrable for Timer {
    fn wait(&self) -> Option<Wait> {
        Some(Wait::Until(self.at))
    }

    fn is_ready(&self, now: Instant) -> bool {
        self.at <= now
    }
}

/// A pool of timers attached to a lattice, reading time from one [`Clock`].
pub struct Timers {
    pool: WorkPool<(Instant, Work), Timer>,
    clock: Clock,
}

impl Debug for Timers {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("Timers").finish_non_exhaustive()
    }
}

impl Timers {
    /// A pool of timers on `lattice`, on `clock`.
    pub fn attach(lattice: &ControlPlaneLattice, clock: Clock) -> Result<Timers, WorkPoolError> {
        let spec = WorkPoolSpec::new(1, 0, clock.clone(), |_recycler| {
            FrameFactory::new(
                |id, (at, work): (Instant, Work)| {
                    let mut header = FrameHeader::new(id);
                    header.randomize_hash(id);
                    TypedFrame::new(header, Timer { at, work: Some(work) })
                },
                |(at, work), frame: &mut TypedFrame<Timer>| {
                    frame.at = at;
                    frame.work = Some(work);
                },
            )
        })
        .with_frame_capacity(0);
        Ok(Timers {
            pool: WorkPool::attached(lattice, spec)?,
            clock,
        })
    }

    /// The moment now, on the pool's clock.
    pub fn now(&self) -> Instant {
        self.clock.now()
    }

    /// Calls `work(true)` on a worker at or after `deadline`; a deadline that has passed runs at once. `work(false)` is
    /// called, on the calling thread, if the pool is complete and so refuses the timer.
    pub fn at(&self, deadline: Instant, work: impl FnOnce(bool) + Send + 'static) {
        let frame = self.pool.take_frame((deadline, Box::new(work)));
        // A refused frame is dropped here, which tells its closure.
        drop(self.pool.offer_by_hash(frame));
    }

    /// Completes the pool: the timers it still holds are dropped, each told it never ran.
    pub fn complete(&self) {
        self.pool.complete();
    }
}
