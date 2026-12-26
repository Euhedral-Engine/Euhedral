//! The engine's implementations of the cache's two interfaces: the frames go to the engine's pool and the copies run on
//! one transfer lane of the runtime, retiring through the pool's waits on its markers.

use std::cell::Cell;
use std::fmt::{self, Formatter};
use std::sync::Arc;

use euhedral_gpu::Lane;
use euhedral_gpu::cuda::CudaQueue;
use euhedral_graph::{LaneControl, Marker};
use euhedral_inference_cuda::DevicePtr;

use super::host::{CopyJob, CopyLane, Frames, SubmitFailure};
use crate::frames::Task;
use crate::residency::loader::retry_or_offer;
use crate::runtime::Core;
use crate::stages::SubmitError;

/// The runtime's pool and one transfer lane, as the cache's frames and copy lane.
pub(crate) struct RuntimeLanes {
    core: Arc<Core>,
    chain: usize,
}

impl fmt::Debug for RuntimeLanes {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RuntimeLanes")
            .field("chain", &self.chain)
            .finish_non_exhaustive()
    }
}

impl RuntimeLanes {
    /// The lanes of `core`, copying on upload chain `chain`'s transfer lane. Refuses a chain the runtime has no lane for.
    pub(crate) fn new(core: Arc<Core>, chain: usize) -> Result<RuntimeLanes, String> {
        if chain >= core.transfer_lanes() {
            return Err(format!(
                "transfer chain {chain} was asked for: the runtime has {} transfer lanes",
                core.transfer_lanes()
            ));
        }
        Ok(RuntimeLanes { core, chain })
    }

    fn lane(&self) -> &Arc<CudaQueue> {
        self.core.transfer_lane(self.chain)
    }
}

impl Frames for RuntimeLanes {
    fn offer(&self, task: Task) -> bool {
        self.core.tasks.offer(task)
    }

    fn after_marker(&self, marker: Marker, task: Task) {
        self.core.tasks.after(marker, task);
    }
}

impl CopyLane for RuntimeLanes {
    fn submit(&self, job: &CopyJob) -> Result<Marker, SubmitFailure> {
        let Some((buffer, offset)) = job.staging.pinned() else {
            return Err(SubmitFailure::Refused(
                "the staging memory is not page-locked: a device copy cannot read it".to_owned(),
            ));
        };
        let lane = self.lane();
        for wait in &job.waits {
            if wait.lane != Lane::lane(&**lane) {
                lane.await_marker(*wait)
                    .map_err(|error| SubmitFailure::Refused(error.to_string()))?;
            }
        }
        // SAFETY: the device address is the slot of a pool the cache leased; the cache never leases a slot out for
        // anything else while this load is out.
        let destination = unsafe { DevicePtr::from_raw(job.device) };
        let copied = Cell::new(false);
        let queued = self.core.lane_table().submit_ops(lane, false, |ops| {
            // SAFETY: the job, which holds the staging slot's read lease, is kept by the caller until the marker this
            // submission returns has completed, so the bytes stay alive and unmodified until the copy has run.
            let result = unsafe { ops.copy_upload_to_device(destination, buffer, offset, job.bytes) };
            copied.set(result.is_ok());
            result
        });
        match queued {
            Ok(((), marker)) => Ok(marker),
            Err(SubmitError::Busy) => Err(SubmitFailure::Busy),
            // The work's own refusal (validation, or the copy call failing): the lane queued nothing of it.
            Err(SubmitError::Work(why)) => Err(SubmitFailure::Refused(why)),
            // The copy was queued and the lane failed after it (the marker, the claim): it may still run, with no
            // marker to say when. A failure before the copy was made queued nothing.
            Err(SubmitError::Lane(error)) if copied.get() => Err(SubmitFailure::Uncertain(error.to_string())),
            Err(SubmitError::Lane(error)) => Err(SubmitFailure::Refused(error.to_string())),
        }
    }

    fn mark(&self) -> Result<Marker, SubmitFailure> {
        match self
            .core
            .lane_table()
            .submit_ops(self.lane(), false, |_| Ok::<(), String>(()))
        {
            Ok(((), marker)) => Ok(marker),
            Err(SubmitError::Busy) => Err(SubmitFailure::Busy),
            Err(error) => Err(SubmitFailure::Refused(error.to_string())),
        }
    }

    fn confirmed(&self, marker: Marker) -> bool {
        self.core.tasks.confirmed(marker)
    }

    fn when_room(&self, task: Task) {
        let tasks = &self.core.tasks;
        retry_or_offer(
            &**self.lane(),
            task,
            |marker, task| {
                let _ = tasks.after(marker, task);
            },
            |task| {
                let _ = tasks.offer(task);
            },
        );
    }
}
