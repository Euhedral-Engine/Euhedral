//! Work that runs on a lattice worker once a lane's marker is reached.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::Arc;
use std::time::Instant;

use euhedral_core::frames::{Frame, FrameError, FrameHeader, TypedFrame};
use euhedral_core::impls::FrameFactory;
use euhedral_gpu::Gpu;
use euhedral_graph::{Clock, Deferrable, LanePool, Marker, Wait, WorkPool, WorkPoolError, WorkPoolSpec};
use euhedral_inference_runtime::{Admission, HostRuntime};

use crate::chain::health_check;

/// Why a marker wait ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    Reached,
    Dead,
    Unrun,
}

type Work = Box<dyn FnOnce(WaitOutcome) + Send>;

/// The marker a piece of work waits behind, and the work.
pub(crate) struct Held {
    marker: Marker,
    work: Work,
    /// Counts the work in the host until it ran or was given up.
    admission: Admission,
}

/// The frame that holds the work in the pool's heap.
struct Waiting {
    lanes: Arc<LanePool>,
    held: Option<Held>,
    ready: Option<WaitOutcome>,
}

impl Frame for Waiting {
    fn execute(&mut self, _header: &mut FrameHeader) -> Result<(), FrameError> {
        self.ready = self.held.as_ref().map(|held| {
            if self.lanes.reached(held.marker) {
                WaitOutcome::Reached
            } else {
                WaitOutcome::Dead
            }
        });
        Ok(())
    }
    fn do_finally(mut frame: TypedFrame<Self>) {
        if let Some(outcome) = frame.ready.take()
            && let Some(Held { work, admission, .. }) = frame.held.take()
        {
            work(outcome);
            drop(admission);
        }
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
        if let Some(Held { work, admission, .. }) = self.held.take() {
            work(WaitOutcome::Unrun);
            drop(admission);
        }
    }
}

/// Runs work behind markers of one set of lanes. Thread safe.
pub struct AfterMarker {
    pool: WorkPool<Held, Waiting>,
    host: Arc<HostRuntime>,
    lanes: Arc<LanePool>,
}

impl Debug for AfterMarker {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("AfterMarker").finish_non_exhaustive()
    }
}

impl AfterMarker {
    /// A pool over `lanes`, added to the lattice of `host`, whose readiness check is the lanes' health check over
    /// `gpu`. Every marker given to [`after`](Self::after) is one of `lanes`. Work parked in it holds an admission of
    /// `host`, so the host's graceful close waits for it.
    pub fn new<G: Gpu>(
        host: &Arc<HostRuntime>,
        gpu: &Arc<G>,
        lanes: &Arc<LanePool>,
        partitions: usize,
    ) -> Result<Arc<AfterMarker>, WorkPoolError> {
        let held = Arc::clone(lanes);
        let check = health_check(gpu, lanes);
        let spec = WorkPoolSpec::<Held, Waiting>::new(partitions, lanes.len(), Clock::wall(), move |_recycler| {
            let lanes = Arc::clone(&held);
            FrameFactory::without_origin(
                move |id, held| {
                    let mut header = FrameHeader::new(id);
                    header.randomize_hash(id);
                    TypedFrame::new(
                        header,
                        Waiting {
                            lanes: Arc::clone(&lanes),
                            held: Some(held),
                            ready: None,
                        },
                    )
                },
                |held, frame| frame.parts_mut().1.held = Some(held),
            )
        })
        .with_frame_capacity(0)
        .with_readiness(move |_partition, _limit, _emit| check());
        WorkPool::attached(host.lattice(), spec).map(|pool| {
            Arc::new(AfterMarker {
                pool,
                host: Arc::clone(host),
                lanes: Arc::clone(lanes),
            })
        })
    }

    /// Calls `work` once with whether the marker was reached. Returns false for an immediate refusal, which
    /// calls `work(false)` before returning.
    pub fn after(&self, marker: Marker, work: impl FnOnce(bool) + Send + 'static) -> bool {
        self.after_outcome(marker, move |outcome| work(outcome == WaitOutcome::Reached))
    }

    pub(crate) fn after_outcome(&self, marker: Marker, work: impl FnOnce(WaitOutcome) + Send + 'static) -> bool {
        if !self.lanes.contains_marker(marker) {
            work(WaitOutcome::Unrun);
            return false;
        }
        let Some(admission) = self.host.admit() else {
            work(WaitOutcome::Unrun);
            return false;
        };
        let partition = usize::from(marker.lane.0) % self.pool.sources().len();
        let frame = self.pool.take_frame(Held {
            marker,
            work: Box::new(work),
            admission,
        });
        self.pool.offer(partition, frame).is_ok()
    }
}

#[cfg(test)]
#[path = "../tests/unit/after.rs"]
mod tests;
