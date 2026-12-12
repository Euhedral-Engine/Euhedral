//! Work that runs on a lattice worker once a lane's marker is reached.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;
use std::time::Instant;

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::frames::{Frame, FrameError, FrameHeader, TypedFrame};
use euhedral_core::impls::FrameFactory;
use euhedral_gpu::Gpu;
use euhedral_graph::{Clock, Deferrable, LanePool, Marker, Wait, WorkPool, WorkPoolError, WorkPoolSpec};

use crate::chain::health_check;

/// What a held frame runs: called with `true` when the marker was reached (or the device was declared dead) and the
/// frame ran, with `false` when the pool let the frame go unrun. Called exactly once.
type Work = Box<dyn FnOnce(bool) + Send>;

/// The marker a piece of work waits behind, and the work.
pub struct Held {
    marker: Marker,
    work: Work,
}

/// The frame that holds the work in the pool's heap.
struct Waiting {
    lanes: Arc<LanePool>,
    held: Option<Held>,
}

impl Frame for Waiting {
    fn execute(&mut self, _header: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(held) = self.held.take() {
            (held.work)(true);
        }
        Ok(())
    }
}

impl Deferrable for Waiting {
    fn wait(&self) -> Option<Wait> {
        self.held.as_ref().map(|held| Wait::Timeline {
            timeline: usize::from(held.marker.lane.0),
            marker: held.marker.value,
        })
    }

    fn is_ready(&self, _now: Instant) -> bool {
        self.held
            .as_ref()
            .is_none_or(|held| self.lanes.reached(held.marker) || self.lanes.is_dead())
    }
}

impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some(held) = self.held.take() {
            (held.work)(false);
        }
    }
}

/// Runs work behind markers of one set of lanes. Thread safe.
pub struct AfterMarker {
    pool: WorkPool<Held, Waiting>,
}

impl Debug for AfterMarker {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("AfterMarker").finish_non_exhaustive()
    }
}

impl AfterMarker {
    /// A pool over `lanes`, added to `lattice`, whose readiness check is the lanes' health check over `gpu`. Every
    /// marker given to [`after`](Self::after) is one of `lanes`.
    pub fn new<G: Gpu>(
        lattice: &ControlPlaneLattice,
        gpu: &Arc<G>,
        lanes: &Arc<LanePool>,
        partitions: usize,
    ) -> Result<Arc<AfterMarker>, WorkPoolError> {
        let held = Arc::clone(lanes);
        let spec = WorkPoolSpec::<Held, Waiting>::new(partitions, lanes.len(), Clock::wall(), move |_recycler| {
            let lanes = Arc::clone(&held);
            FrameFactory::without_origin(
                move |id, held| {
                    TypedFrame::new(
                        FrameHeader::new(id),
                        Waiting {
                            lanes: Arc::clone(&lanes),
                            held: Some(held),
                        },
                    )
                },
                |held, frame| frame.parts_mut().1.held = Some(held),
            )
        })
        .with_frame_capacity(0)
        .with_readiness(health_check(gpu, lanes));
        WorkPool::attached(lattice, spec).map(|pool| Arc::new(AfterMarker { pool }))
    }

    /// Runs `work` on a lattice worker once `marker` is reached: with `true` then, and with `false` when the pool
    /// was completed first or does not know the marker's lane, so the work never ran. Returns false when the pool
    /// refused the work at once.
    pub fn after(&self, marker: Marker, work: impl FnOnce(bool) + Send + 'static) -> bool {
        let partition = usize::from(marker.lane.0) % self.pool.sources().len();
        let frame = self.pool.take_frame(Held {
            marker,
            work: Box::new(work),
        });
        self.pool.offer(partition, frame).is_ok()
    }
}
