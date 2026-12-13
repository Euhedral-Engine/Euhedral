//! Whether an allocation can be served: the residency plan of its composite artifact at the target context keeps every
//! object on the device.

use euhedral_inference_edrl::TensorTable;
use euhedral_inference_model::config::ModelConfig;
use euhedral_inference_model::error::PlanError;
use euhedral_inference_model::residency::planner::{PlanInputs, plan_closest};
use euhedral_inference_settings::{Auto, Settings};

use super::allocation::Allocation;
use super::error::MixedError;

/// The verdict on one allocation: whether it fits, and the device bytes the plan needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Check {
    pub fits: bool,
    pub device_bytes: i64,
}

/// A judge of allocations against a device.
pub trait Feasibility: Send + Sync {
    /// The device bytes the checks are made against.
    fn free_bytes(&self) -> i64;

    /// Whether `allocation` fits.
    fn check(&self, allocation: &Allocation) -> Result<Check, MixedError>;
}

/// The tensor table of the artifact an allocation makes: every object from the source its option names, the rest from
/// the base. It is the one piece the residency check needs that this module does not own.
pub trait Composites: Send + Sync {
    fn table(&self, allocation: &Allocation) -> Result<TensorTable, MixedError>;
}

/// The engine's residency planner on the composite of an allocation, for a device with `free_bytes` free and
/// sequences of up to `context` tokens, the composite drafting `draft_depth` tokens per verification (a mixed
/// artifact stores no depth until its finalist measurement). It fits when the plan is made and nothing is held in
/// host memory or left in the file. The plan keeps the whole context's cache on the device and is given an unlimited
/// pinned host budget, so the verdict is about the weights. The cache is planned in the artifact's own format whatever
/// `settings` say. `settings` otherwise govern the plan: `memory.gpu-limit` among them, so when it is set `check` judges
/// against less than `free_bytes()` reports.
#[derive(Debug)]
pub struct PlannerFeasibility<C> {
    composites: C,
    config: ModelConfig,
    settings: Settings,
    free_bytes: i64,
}

impl<C: Composites> PlannerFeasibility<C> {
    pub fn new(
        composites: C,
        config: &ModelConfig,
        settings: &Settings,
        free_bytes: i64,
        context: u32,
        draft_depth: u8,
    ) -> PlannerFeasibility<C> {
        let mut config = config.clone();
        config.draft_depth = Some(draft_depth);
        let mut settings = settings.clone();
        settings.context.max_tokens = context;
        settings.context.kv_cache_on_gpu_tokens = context;
        settings.context.kv_cache_format = Auto::Auto;
        PlannerFeasibility {
            composites,
            config,
            settings,
            free_bytes,
        }
    }
}

impl<C: Composites> Feasibility for PlannerFeasibility<C> {
    fn free_bytes(&self) -> i64 {
        self.free_bytes
    }

    fn check(&self, allocation: &Allocation) -> Result<Check, MixedError> {
        let table = self.composites.table(allocation)?;
        let inputs = PlanInputs {
            device_free: u64::try_from(self.free_bytes).unwrap_or(0),
            multiprocessors: None,
            exact_numerics: false,
            host_pinned_bytes: Some(u64::MAX),
            sequences: 1,
        };
        match plan_closest(&self.config, &table, &self.settings, inputs) {
            Ok((plan, refusal)) => Ok(Check {
                fits: refusal.is_none() && plan.offload.is_empty(),
                device_bytes: i64::try_from(plan.device_bytes).unwrap_or(i64::MAX),
            }),
            Err(failure) => Err(refused(failure)),
        }
    }
}

fn refused(failure: PlanError) -> MixedError {
    MixedError::Plan(failure.to_string())
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/feasibility.rs"]
mod tests;
