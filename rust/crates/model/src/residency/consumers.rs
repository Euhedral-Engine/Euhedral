//! What the plan sets memory aside for: the consumers of the memory planner and the bytes each asks.

use std::fmt;

use euhedral_memory::{LocationId, PlanItem, Priority};

/// What the plan sets memory aside for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Consumer {
    /// The weight arena.
    Weights,
    /// What the runtime needs beyond the weights, the cache and the shared scratch: the workspace's slots and its
    /// second scratch region, the first sequence's state, and the kernel modules.
    RuntimeReserve,
    /// The workspace's first scratch region, the linear routes' expansion.
    Scratch,
    /// The device cache of every sequence.
    Cache,
    /// The state of every sequence beyond the first, besides its cache.
    ExtraSequences,
    /// The device ring that weights held outside the device are copied through before they are read.
    StagingRing,
    /// The pinned host pages of the cache of every sequence.
    HostPages,
    /// The pinned host arena of the weights the device does not hold, the embedding and the output head among them.
    HostWeights,
    /// The pinned host slots that reads of the artifact file land in.
    DiskWindow,
    /// The prefix cache's pinned arena, the one consumer the plan may drop.
    PrefixCache,
    /// Routed expert slots on the device or in ordinary host memory.
    ExpertCache,
    /// The pinned host slots every Flash-Next expert record passes through on its way to the device.
    ExpertStaging,
}

impl Consumer {
    /// The name the memory planner and the errors know it by.
    pub fn name(self) -> &'static str {
        match self {
            Consumer::Weights => "weights",
            Consumer::RuntimeReserve => "runtime reserve",
            Consumer::Scratch => "scratch",
            Consumer::Cache => "cache",
            Consumer::ExtraSequences => "state of the sequences beyond the first",
            Consumer::StagingRing => "staging ring",
            Consumer::HostPages => "cache pages on the host",
            Consumer::HostWeights => "weights on the host",
            Consumer::DiskWindow => "disk window",
            Consumer::PrefixCache => "prefix cache",
            Consumer::ExpertCache => "expert cache",
            Consumer::ExpertStaging => "expert staging",
        }
    }
}

impl fmt::Display for Consumer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// What the plan asks of one consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConsumerBytes {
    pub consumer: Consumer,
    /// Host memory when true, else the device.
    pub host: bool,
    pub bytes: u64,
    /// A required consumer is never dropped: the plan is refused instead.
    pub required: bool,
}

impl ConsumerBytes {
    /// The expert cache on the host is pageable. Other host consumers draw on the pinned account.
    pub fn pageable(&self) -> bool {
        self.host && self.consumer == Consumer::ExpertCache
    }

    pub(crate) fn location(&self, host: LocationId, device: LocationId, pageable: LocationId) -> LocationId {
        if self.pageable() {
            pageable
        } else if self.host {
            host
        } else {
            device
        }
    }

    pub(crate) fn device(consumer: Consumer, bytes: u64) -> ConsumerBytes {
        ConsumerBytes {
            consumer,
            host: false,
            bytes,
            required: true,
        }
    }

    pub(crate) fn host(consumer: Consumer, bytes: u64) -> ConsumerBytes {
        ConsumerBytes {
            consumer,
            host: true,
            bytes,
            required: true,
        }
    }

    pub(crate) fn optional_host(consumer: Consumer, bytes: u64) -> ConsumerBytes {
        ConsumerBytes {
            consumer,
            host: true,
            bytes,
            required: false,
        }
    }
}

/// The items of the memory planner's request for `consumers`: one each, in their order, the one that is not required
/// at the lowest priority.
pub(crate) fn plan_items(
    consumers: &[ConsumerBytes],
    host: LocationId,
    device: LocationId,
    pageable: LocationId,
) -> Vec<PlanItem> {
    consumers
        .iter()
        .map(|asked| {
            let location = asked.location(host, device, pageable);
            if asked.required {
                PlanItem::required(asked.consumer.name(), location, asked.bytes)
            } else {
                PlanItem::optional(asked.consumer.name(), Priority(0), location, asked.bytes)
            }
        })
        .collect()
}
