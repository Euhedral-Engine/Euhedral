//! The host memory a load may use (`HostBudget`), and the size of one read of the artifact (`DiskReadPiece`).
//!
//! The budget is the memory the machine can spare now (`euhedral_memory::probe_host_memory`: the available memory,
//! clamped to the process's cgroup), less room for the operating system: `memory.host-margin`, by default 10% and never
//! closer than 4 GiB to exhaustion. `memory.host-limit` states the budget instead, in bytes, and is respected as
//! stated: it may be smaller than the automatic one (0 means no RAM tier). A stated figure larger than what the machine
//! can spare is refused by [`HostBudget::probe`], not clamped. When the machine's memory is unknown and nothing is
//! stated, the budget is unknown and allows no spill.

use euhedral_inference_settings::{Auto, ByteSize};
use euhedral_io::{MAX_PIECE, ReadOptions};
use euhedral_memory::{HostMemory, probe_host_memory};

use crate::error::PlanError;

/// The setting a stated host budget comes from.
const HOST_LIMIT: &str = "memory.host-limit";

/// The setting a stated pinned weights budget comes from.
const HOST_WEIGHTS_LIMIT: &str = "memory.host-weights-limit";

/// The alignment of a host object and the block a direct read moves.
pub const HOST_ALIGNMENT: u64 = 4096;

/// A budget never closer to exhaustion than this: the room the operating system needs.
const MARGIN_FLOOR: u64 = 4 << 30;

/// Where the budget came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetSource {
    /// Derived from the memory the machine can spare.
    Automatic,
    /// Stated by the user (`memory.host-limit`).
    Explicit,
    /// Neither stated nor derivable: the machine does not report what it can spare.
    Unknown,
}

/// The host memory a load may use: pinnable (page-locked) and resident (all uses).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostBudget {
    pub pinnable_bytes: u64,
    pub resident_bytes: u64,
    pub source: BudgetSource,
}

impl HostBudget {
    /// A stated budget.
    pub fn stated(bytes: u64) -> Self {
        Self {
            pinnable_bytes: bytes,
            resident_bytes: bytes,
            source: BudgetSource::Explicit,
        }
    }

    /// A budget with no figure: nothing may spill to the host.
    pub fn unknown() -> Self {
        Self {
            pinnable_bytes: 0,
            resident_bytes: 0,
            source: BudgetSource::Unknown,
        }
    }

    /// A budget from the memory the machine can spare, less `margin`: when `auto`, 10% of it but never closer than
    /// 4 GiB to exhaustion.
    pub fn of_available(available_bytes: u64, margin: Auto<ByteSize>) -> Self {
        let margin = margin
            .value()
            .map_or_else(|| MARGIN_FLOOR.max(available_bytes / 10), |size| size.bytes());
        let usable = available_bytes.saturating_sub(margin);
        Self {
            pinnable_bytes: usable,
            resident_bytes: usable,
            source: BudgetSource::Automatic,
        }
    }

    /// The budget of a machine that can spare `available` bytes now (`None`: unknown), keeping `margin` and
    /// `runtime_reserve` bytes for the system and the runtime, or `stated` bytes. Nothing stated and
    /// nothing known is [`BudgetSource::Unknown`].
    pub fn of(stated: Option<u64>, available: Option<u64>, margin: Auto<ByteSize>, runtime_reserve: u64) -> Self {
        let machine = available.map(|available| {
            Self::of_available(available, margin)
                .resident_bytes
                .saturating_sub(runtime_reserve)
        });
        match (stated, machine) {
            (None, None) => Self::unknown(),
            (None, Some(machine)) => Self {
                pinnable_bytes: machine,
                resident_bytes: machine,
                source: BudgetSource::Automatic,
            },
            (Some(bytes), machine) => Self {
                pinnable_bytes: machine.unwrap_or(u64::MAX / 4),
                resident_bytes: bytes,
                source: BudgetSource::Explicit,
            },
        }
    }

    /// The budget of this machine: [`HostBudget::of`] over what `euhedral_memory::probe_host_memory` reports it can
    /// spare now. Refuses a `stated` figure above that, naming both values; a stated figure is otherwise used as
    /// stated, and nothing stated on a machine that reports nothing is [`BudgetSource::Unknown`].
    pub fn probe(stated: Option<u64>, margin: Auto<ByteSize>, runtime_reserve: u64) -> Result<Self, PlanError> {
        Self::from_probe(probe_host_memory(), stated, margin, runtime_reserve)
    }

    /// [`HostBudget::probe`] over a probe result already read.
    fn from_probe(
        host: Option<HostMemory>,
        stated: Option<u64>,
        margin: Auto<ByteSize>,
        runtime_reserve: u64,
    ) -> Result<Self, PlanError> {
        let available = host.map(|host| host.available);
        if let Some(stated) = stated {
            refuse_beyond_available(HOST_LIMIT, stated, available)?;
        }
        Ok(Self::of(stated, available, margin, runtime_reserve))
    }

    /// The pinned allowance for Dense placement. The stated weights limit takes
    /// precedence over the total. Both must fit the same current machine sample.
    pub fn probe_dense(
        stated: Option<u64>,
        weights: Option<u64>,
        margin: Auto<ByteSize>,
    ) -> Result<Option<u64>, PlanError> {
        Self::dense_from_probe(probe_host_memory(), stated, weights, margin)
    }

    fn dense_from_probe(
        host: Option<HostMemory>,
        stated: Option<u64>,
        weights: Option<u64>,
        margin: Auto<ByteSize>,
    ) -> Result<Option<u64>, PlanError> {
        let budget = Self::checked_limits(host, stated, weights, margin)?;
        Ok(weights.or_else(|| budget.pinned_bytes()))
    }

    fn checked_limits(
        host: Option<HostMemory>,
        stated: Option<u64>,
        weights: Option<u64>,
        margin: Auto<ByteSize>,
    ) -> Result<Self, PlanError> {
        let budget = Self::from_probe(host, stated, margin, 0)?;
        if let Some(limit) = weights {
            refuse_weights_limit_against(host, limit)?;
        }
        Ok(budget)
    }

    /// Rechecks both Flash limits against one current sample after opening the lanes. Pinned storage
    /// consumes physical headroom too. With a zero host limit these bytes cover mandatory transport only.
    pub fn probe_flash(stated: Option<u64>, weights: Option<u64>, margin: Auto<ByteSize>) -> Result<Self, PlanError> {
        Self::flash_from_probe(probe_host_memory(), stated, weights, margin)
    }

    fn flash_from_probe(
        host: Option<HostMemory>,
        stated: Option<u64>,
        weights: Option<u64>,
        margin: Auto<ByteSize>,
    ) -> Result<Self, PlanError> {
        let mut budget = Self::checked_limits(host, stated, weights, margin)?;
        let machine = budget.pinnable_bytes;
        if stated == Some(0) {
            budget.resident_bytes = machine;
        }
        let allowance = budget.resident_bytes.min(machine);
        budget.pinnable_bytes = weights.map_or(allowance, |limit| limit.min(allowance));
        Ok(budget)
    }

    /// The pinned memory this budget allows: as stated when stated, else what the machine can spare;
    /// `None` when unknown.
    pub fn pinned_bytes(&self) -> Option<u64> {
        match self.source {
            BudgetSource::Explicit => Some(self.resident_bytes),
            BudgetSource::Automatic => Some(self.pinnable_bytes.min(self.resident_bytes)),
            BudgetSource::Unknown => None,
        }
    }
}

/// Refuses a `stated` figure of `setting` above what the machine can spare now (`available`, when known), naming the
/// setting and both values.
fn refuse_beyond_available(setting: &'static str, stated: u64, available: Option<u64>) -> Result<(), PlanError> {
    match available {
        Some(available) if stated > available => Err(PlanError::HostLimitBeyondAvailable {
            setting,
            stated,
            available,
        }),
        _ => Ok(()),
    }
}

/// Refuses a stated `memory.host-weights-limit` above what this machine can spare now, as [`HostBudget::probe`]
/// refuses `memory.host-limit`. Nothing is refused when the machine does not report it.
pub fn refuse_host_weights_limit(stated: u64) -> Result<(), PlanError> {
    refuse_weights_limit_against(probe_host_memory(), stated)
}

/// [`refuse_host_weights_limit`] over a probe result already read.
fn refuse_weights_limit_against(host: Option<HostMemory>, stated: u64) -> Result<(), PlanError> {
    refuse_beyond_available(HOST_WEIGHTS_LIMIT, stated, host.map(|host| host.available))
}

/// What `memory.pinned-buffer-pool: auto` resolves to: 1/256 of the machine's memory, at least 64 MiB
/// (`CudaGpuMemory.defaultPinnedPoolBytes`); 64 MiB when the machine's memory is unknown.
pub fn default_pinned_pool_bytes(total_memory: Option<u64>) -> u64 {
    (64 << 20).max(total_memory.unwrap_or(0) / 256)
}

/// The most bytes one piece of a read of the artifact moves (`memory.disk-read-piece`): from one block to what the ring
/// allows, a whole number of blocks, so that a direct read's every piece is aligned. A value of this type is valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskReadPiece(usize);

impl DiskReadPiece {
    /// The piece the setting `asked` names; `auto` is the most the ring allows, which reads each slot whole.
    /// Refuses a size that is not a whole number of blocks, or above the ring's limit, naming the value and the limit.
    pub fn from_setting(asked: Auto<ByteSize>) -> Result<DiskReadPiece, String> {
        let Some(asked) = asked.into_value() else {
            return Ok(DiskReadPiece(MAX_PIECE));
        };
        let bytes = asked.bytes();
        let block = HOST_ALIGNMENT;
        if bytes == 0 || bytes > MAX_PIECE as u64 || !bytes.is_multiple_of(block) {
            return Err(format!(
                "memory.disk-read-piece is {bytes} bytes: it must be a multiple of {block} bytes, from {block} to {MAX_PIECE}"
            ));
        }
        Ok(DiskReadPiece(bytes as usize))
    }

    /// The bytes of one piece.
    pub fn bytes(self) -> usize {
        self.0
    }

    /// The options of a read in pieces of this size.
    pub fn options(self) -> ReadOptions {
        ReadOptions::with_piece(self.0)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/residency/budget.rs"]
mod tests;
