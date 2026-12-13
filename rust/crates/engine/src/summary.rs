//! The startup summary: what an operator reads in the log once the engine is ready. The lines are in MiB, as the
//! operations guide is.

use euhedral_inference_settings::Settings;

use euhedral_inference_model::residency::placement::Tier;
use euhedral_inference_model::residency::planner::ResidencyPlan;

const MIB: u64 = 1 << 20;

/// The numbers of the summary, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Facts {
    /// Tokens of the longest context of one sequence.
    pub context_tokens: u64,
    /// The sequences the engine holds.
    pub sequences: u64,
    /// The device bytes the plan reserves.
    pub device_bytes: u64,
    /// The device bytes the plan was made against.
    pub available_bytes: u64,
    /// The pinned host bytes that hold weights.
    pub host_weight_bytes: u64,
    /// The bytes of the weights the plan leaves in the artifact file, which are read through the disk window.
    pub disk_weight_bytes: u64,
    /// The prefix cache's bytes and the tokens between its checkpoints; `None` when it is off.
    pub prefix_cache: Option<(u64, u64)>,
}

impl Facts {
    /// The facts of a plan; `prefix_cache_bytes` is what the opened cache holds (`None` when it is off).
    pub fn of(plan: &ResidencyPlan, settings: &Settings, prefix_cache_bytes: Option<u64>) -> Facts {
        Facts {
            context_tokens: plan.max_context_tokens as u64,
            sequences: plan.sequences as u64,
            device_bytes: plan.device_bytes,
            available_bytes: plan.budget_bytes,
            host_weight_bytes: plan.offload.host_arena_bytes,
            disk_weight_bytes: plan
                .device
                .iter()
                .filter(|placement| placement.tier == Tier::Disk)
                .map(|placement| placement.bytes)
                .sum(),
            prefix_cache: prefix_cache_bytes.map(|bytes| (bytes, u64::from(settings.prefix_cache.checkpoint_tokens))),
        }
    }
}

/// The lines of the summary: the context's fit, then the prefix cache. Sizes are whole MiB, rounded down.
pub fn lines(facts: &Facts) -> Vec<String> {
    let sequences = if facts.sequences == 1 { "sequence" } else { "sequences" };
    let mut fit = format!(
        "Context {} tokens x {} {sequences}: {} MiB of the {} MiB available on the GPU, {} MiB of weights in host memory",
        facts.context_tokens,
        facts.sequences,
        facts.device_bytes / MIB,
        facts.available_bytes / MIB,
        facts.host_weight_bytes / MIB,
    );
    if facts.disk_weight_bytes > 0 {
        fit.push_str(&format!(
            ", {} MiB of weights read from the artifact file",
            facts.disk_weight_bytes / MIB
        ));
    }
    let cache = match facts.prefix_cache {
        Some((bytes, stride)) => format!(
            "Prefix cache: {} MiB pinned, a checkpoint every {stride} tokens",
            bytes / MIB
        ),
        None => "Prefix cache: off".to_owned(),
    };
    vec![fit, cache]
}

#[cfg(test)]
#[path = "../tests/unit/summary.rs"]
mod tests;
