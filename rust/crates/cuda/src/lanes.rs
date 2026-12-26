//! The device lanes of an engine: opening the device and its shared lanes, the table the stages submit through, and the
//! record of work a failed submission left on a lane.
//!
//! RustEE retires a quantum after the latest marker each of its lanes recorded, and records a stage's marker only when
//! the stage succeeded. A submission that fails after it queued kernels (a fused unit whose second stage refused, or a
//! launch that panicked) leaves those kernels on its lane, and when that lane is not the quantum's home lane nothing
//! orders the retirement behind them: the quantum could retire, and give its pages back, while a kernel of its own
//! still runs.
//!
//! A marked submission therefore always publishes its marker, and when the launch failed the marker is kept in the
//! quantum's [`Unmarked`], the latest per lane. A stage's `abandoned` hook orders the home lane behind the kept markers
//! ([`Unmarked::await_on`]), and RustEE arms the quantum's retirement on the home lane after that hook.

use std::collections::HashMap;
use std::fmt::Display;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use euhedral_gpu::cuda::{CudaGpu, CudaQueue};
use euhedral_gpu::{Gpu, GpuError, Lane, SharedLanes, Stream, StreamOptions, open_shared_lanes};
use euhedral_graph::{ControlError, LaneId, LanePool, Marker, QueueId, Timeline};
use thiserror::Error;

use crate::error::CudaError;
use crate::launch::load::KernelTable;
use crate::launch::ops::RusteeOps;
use crate::library::CudaLibrary;
use crate::ops::LaneOps;
use crate::types::Modes;

/// The device the native library bound, opened through RustEE. The library reports the device's properties and not its
/// ordinal, so the device is the first whose compute capability is the library's. `Err` when no device has it.
pub fn open_device(library: &CudaLibrary) -> Result<Arc<CudaGpu>, CudaError> {
    let compute_capability = library.device().compute_capability;
    let (major, minor) = compute_capability;
    let wanted = (i32::try_from(major).unwrap_or(0), i32::try_from(minor).unwrap_or(0));
    for ordinal in 0.. {
        let Ok(candidate) = CudaGpu::open(ordinal) else { break };
        if candidate.arch() == wanted {
            return Ok(candidate);
        }
    }
    Err(CudaError::DeviceNotFound { compute_capability })
}

/// The most lanes one RustEE pool holds.
const MAX_LANES: usize = 64;

/// The lanes of an engine and the lane ids its stage graphs must reserve.
#[derive(Debug)]
#[must_use = "the reserved lanes go to the stage graph's `set_reserved_lanes`"]
pub struct OpenedLanes<L: Lane> {
    /// The shared lanes, typed and as queues.
    pub lanes: SharedLanes<L>,
    /// The lanes no run of a graph may be homed on: the owner's lane and the transfer lanes, the ids after the compute
    /// lanes. The engine passes them to `StageGraphSpec::set_reserved_lanes`.
    pub reserved: Vec<LaneId>,
}

/// Opens the lanes of an engine on shared RustEE lanes: `compute` lanes for the stage graphs (ids `0..compute`), the
/// owner's lane, then `transfers` transfer lanes. The stage lanes, the owner's and the last transfer lane (the one the
/// staging transfers run on) record a marker for each submission in a ring of `ring` markers; the other transfer lanes
/// use rings of `transfer_ring`. Nothing is opened when the total `compute + 1 + transfers` overflows, exceeds the 64
/// lanes of a pool, or when a ring does not fit 32 bits: `Err(Invalid)` names the values.
pub fn open_lane_set<G: Gpu>(
    gpu: &Arc<G>,
    compute: usize,
    ring: usize,
    transfers: usize,
    transfer_ring: usize,
) -> Result<OpenedLanes<<G::Stream as Stream>::Lane>, GpuError> {
    let total = compute
        .checked_add(1)
        .and_then(|lanes| lanes.checked_add(transfers))
        .filter(|&lanes| lanes <= MAX_LANES)
        .ok_or_else(|| {
            GpuError::Invalid(format!(
                "{compute} compute lanes, the owner's lane and {transfers} transfer lanes do not fit a pool of {MAX_LANES} lanes"
            ))
        })?;
    let invalid =
        |name: &str, value: usize| GpuError::Invalid(format!("the {name} ring of {value} markers is too large"));
    let stage = StreamOptions {
        markers: u32::try_from(ring).map_err(|_| invalid("stage", ring))?,
        spans: 0,
        ..StreamOptions::default()
    };
    let transfer = StreamOptions {
        markers: u32::try_from(transfer_ring).map_err(|_| invalid("transfer", transfer_ring))?,
        spans: 0,
        ..StreamOptions::default()
    };
    let mut specs: Vec<(&str, StreamOptions)> = Vec::with_capacity(total);
    specs.extend((0..=compute).map(|_| ("stage", stage)));
    specs.extend((0..transfers).map(|index| match index + 1 == transfers {
        true => ("staging", stage),
        false => ("transfer", transfer),
    }));
    let reserved = (compute..total)
        .filter_map(|lane| u16::try_from(lane).ok().map(LaneId))
        .collect();
    Ok(OpenedLanes {
        lanes: open_shared_lanes(gpu, &specs)?,
        reserved,
    })
}

/// What [`Unmarked::await_on`] could not do for a lane.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum UnmarkedError {
    /// `queue_of` named no queue for the lane: its kept marker cannot be awaited and stays kept.
    #[error("lane {} of a failed quantum is not in its lane table", .lane.0)]
    MissingQueue { lane: LaneId },
    /// The home lane has no control side (a query-only lane), so no marker was ordered: the kept markers stay kept and
    /// the quantum's work on other lanes is not ordered before its retirement.
    #[error("the home lane {queue} cannot be ordered behind anything, and the quantum kept markers")]
    NoControl { queue: QueueId },
    /// A marker names lane `lane`, but the record covers `lanes` lanes: the marker was not kept.
    #[error("a marker of lane {} was not kept: the record covers {lanes} lanes", .lane.0)]
    OutOfRange { lane: LaneId, lanes: usize },
    /// The home lane refused to order itself behind the lane's kept marker (only a poisoned device or an invalid marker
    /// does that): the marker stays kept, and retirement proceeds without it.
    #[error(
        "the home lane could not be ordered behind the work a failed submission left on lane {}: {source}",
        .lane.0
    )]
    AwaitFailed { lane: LaneId, source: ControlError },
}

/// The latest marker of a failed submission of a quantum, for each lane. Marker values start at 1, so 0 is none.
/// Thread safe.
#[derive(Debug)]
pub struct Unmarked {
    lanes: Box<[AtomicU64]>,
}

impl Unmarked {
    /// The record of a quantum over `lanes` lanes.
    pub fn new(lanes: usize) -> Self {
        Self {
            lanes: (0..lanes).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// A submission on `marker`'s lane failed after it may have queued work: the marker covers that work. The record
    /// keeps the highest value of a lane. `Err(OutOfRange)` when the lane is beyond the record's: the marker is not
    /// kept, and nothing orders the retirement behind its work.
    pub fn record(&self, marker: Marker) -> Result<(), UnmarkedError> {
        let slot = self
            .lanes
            .get(usize::from(marker.lane.0))
            .ok_or(UnmarkedError::OutOfRange {
                lane: marker.lane,
                lanes: self.lanes.len(),
            })?;
        slot.fetch_max(marker.value, Ordering::AcqRel);
        Ok(())
    }

    /// The kept marker of `lane`, if any.
    pub fn latest(&self, lane: LaneId) -> Option<u64> {
        self.lanes
            .get(usize::from(lane.0))
            .map(|slot| slot.load(Ordering::Acquire))
            .filter(|&value| value != 0)
    }

    /// Orders `home` behind the kept markers of the other lanes, on the device: nothing waits. `queue_of` names the
    /// queue of a lane. A marker that was ordered is dropped from the record; the home lane's own marker is dropped
    /// without an order (its work is behind the retirement already). Every lane is swept: the errors of the lanes that
    /// could not be ordered are returned, in lane order, and their markers stay kept. A home lane that cannot order
    /// anything (a query-only lane) leaves all markers kept and returns [`UnmarkedError::NoControl`] when any is kept.
    #[must_use]
    pub fn await_on(&self, home: &dyn Timeline, queue_of: impl Fn(LaneId) -> Option<QueueId>) -> Vec<UnmarkedError> {
        let Some(control) = home.control() else {
            let kept = self.lanes.iter().any(|slot| slot.load(Ordering::Acquire) != 0);
            return if kept {
                vec![UnmarkedError::NoControl { queue: home.id() }]
            } else {
                Vec::new()
            };
        };
        let mut errors = Vec::new();
        for (index, slot) in self.lanes.iter().enumerate() {
            let value = slot.load(Ordering::Acquire);
            let (Some(lane), true) = (u16::try_from(index).ok().map(LaneId), value != 0) else {
                continue;
            };
            let Some(queue) = queue_of(lane) else {
                errors.push(UnmarkedError::MissingQueue { lane });
                continue;
            };
            if queue == home.id() {
                let _ = slot.compare_exchange(value, 0, Ordering::AcqRel, Ordering::Acquire);
                continue;
            }
            match control.await_marker(Marker::new(queue, lane, value)) {
                Ok(()) => {
                    let _ = slot.compare_exchange(value, 0, Ordering::AcqRel, Ordering::Acquire);
                }
                Err(source) => errors.push(UnmarkedError::AwaitFailed { lane, source }),
            }
        }
        errors
    }
}

/// Why a [`LaneTable`] was not built.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LaneTableError {
    /// Two lanes of the pool are one queue: a marker of it would name two lanes.
    #[error("lanes {} and {} of the pool are the same queue ({queue})", .first.0, .second.0)]
    DuplicateQueue {
        first: LaneId,
        second: LaneId,
        queue: QueueId,
    },
}

/// Refuses a pool in which one queue holds two lanes: the first pair found, in lane order.
pub(crate) fn check_distinct_queues<L: Timeline + ?Sized>(pool: &LanePool<L>) -> Result<(), LaneTableError> {
    let mut seen: HashMap<QueueId, LaneId> = HashMap::with_capacity(pool.len());
    for lane in (0..pool.len()).filter_map(|index| u16::try_from(index).ok().map(LaneId)) {
        let Ok(queue) = pool.lane(lane).map(|queue| queue.id()) else {
            continue;
        };
        if let Some(&first) = seen.get(&queue) {
            return Err(LaneTableError::DuplicateQueue {
                first,
                second: lane,
                queue,
            });
        }
        seen.insert(queue, lane);
    }
    Ok(())
}

/// The device lanes the stage graphs run on, by lane id: the typed pool of RustEE's shared lanes (the stage runs on the
/// lane the graph chose, which is a position in the pool), the kernels loaded for them, and the C library whose process
/// state the launches' modes come from.
#[derive(Clone, Debug)]
pub struct LaneTable {
    lanes: Arc<LanePool<CudaQueue>>,
    kernels: Arc<KernelTable>,
    library: Arc<CudaLibrary>,
}

impl LaneTable {
    /// The table of `lanes`, whose kernels `kernels` launch. `Err` naming the lanes when one queue holds two of them
    /// (RustEE's pool already refuses an empty one).
    pub fn new(
        lanes: Arc<LanePool<CudaQueue>>,
        kernels: Arc<KernelTable>,
        library: Arc<CudaLibrary>,
    ) -> Result<Self, LaneTableError> {
        check_distinct_queues(&lanes)?;
        Ok(Self {
            lanes,
            kernels,
            library,
        })
    }

    /// The lane `id`, or `None` when the table has no such lane.
    pub fn get(&self, id: LaneId) -> Option<&Arc<CudaQueue>> {
        self.lanes.lane(id).ok()
    }

    /// The number of lanes.
    pub fn len(&self) -> usize {
        self.lanes.len()
    }

    /// Whether the table has no lane.
    pub fn is_empty(&self) -> bool {
        self.lanes.is_empty()
    }

    /// The loaded kernels.
    pub fn kernels(&self) -> &Arc<KernelTable> {
        &self.kernels
    }

    /// The C library.
    pub fn library(&self) -> &Arc<CudaLibrary> {
        &self.library
    }

    /// The modes a submission of the table's lanes launches in: `row_exact` and `prompt` as the quantum says, exact
    /// numerics as the library has them selected for the process.
    pub fn modes(&self, row_exact: bool, prompt: bool) -> Modes {
        Modes {
            row_exact,
            exact_numerics: self.library.exact_numerics(),
            prompt,
        }
    }

    /// Runs `work` on `lane` as one marked submission, with the table's kernels and the lane's stream-ordered
    /// allocation: what it enqueues, and what it allocates and frees, are ordered on `lane`, and the marker is the
    /// submission's. Nothing waits: a lane with no free marker answers [`SubmitError::Busy`] and `work` has not run.
    /// `work` that fails gives its marker up.
    pub fn submit_ops<R, E: Display>(
        &self,
        lane: &CudaQueue,
        row_exact: bool,
        work: impl FnOnce(&mut dyn LaneOps) -> Result<R, E>,
    ) -> Result<(R, Marker), SubmitError> {
        let home = Marker::new(Timeline::id(lane), Lane::lane(lane), 0);
        let modes = self.modes(row_exact, false);
        let mut refused = None;
        let made = lane.submit_marked(|queue| {
            let mut ops = RusteeOps::new(queue, &self.kernels, modes).on_lane(&self.library, home);
            work(&mut ops).map_err(|error| {
                refused = Some(error.to_string());
                GpuError::Invalid("the work on the lane was refused".to_string())
            })
        });
        match made {
            Ok(made) => Ok(made),
            Err(GpuError::Busy) => Err(SubmitError::Busy),
            Err(error) => Err(refused.take().map_or(SubmitError::Lane(error), SubmitError::Work)),
        }
    }

    /// Runs `call` as one marked submission with the C library's stream set to `lane` for the call. The lane stays
    /// exclusive through the enclosing submission and its marker record. Do not re-enter the lane before this method
    /// returns. Follow [`euhedral_gpu::LaneStream`]: enqueue only self-completing work, restore the device context if
    /// changed, and keep every pointer valid through retirement. Wait for host completion after the submission.
    pub fn submit_host<R>(&self, lane: &CudaQueue, call: impl FnOnce() -> R) -> Result<(R, Marker), SubmitError> {
        let home = Marker::new(Timeline::id(lane), Lane::lane(lane), 0);
        let modes = self.modes(false, false);
        let made = lane.submit_marked(|queue| {
            let ops = RusteeOps::new(queue, &self.kernels, modes).on_lane(&self.library, home);
            ops.on_lent_stream(|_| call())
                .map_err(|error| GpuError::Invalid(error.to_string()))
        });
        made.map_err(|error| match error {
            GpuError::Busy => SubmitError::Busy,
            other => SubmitError::Lane(other),
        })
    }
}

/// Why a submission on a lane was not made.
#[derive(Debug, Error)]
pub enum SubmitError {
    /// The lane has no free marker: nothing was submitted, and the caller tries again once the lane has completed more.
    #[error("the lane has no free marker")]
    Busy,
    /// The work refused: its error.
    #[error("{0}")]
    Work(String),
    /// The lane failed.
    #[error("the lane failed: {0}")]
    Lane(GpuError),
}

#[cfg(test)]
#[path = "../tests/unit/lanes.rs"]
mod tests;
