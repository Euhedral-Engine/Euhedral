//! The linear stage: one projection through its weight's format (`Stages.Linear`).

use std::fmt;
use std::sync::Arc;

use euhedral_graph::{Stage, StageCx, StageError, Submitted};
use euhedral_inference_cuda::KernelOps;

use super::{DenseQuantum, Launch, eager, fatal, launch_u32};
use euhedral_inference_model::formats::{LinearFormat, LinearMode, ScratchRegion};
use euhedral_inference_model::weights::WeightRef;
use euhedral_inference_model::workspace_layout::BufferSlot;

/// Which rows a linear covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearRows {
    /// The quantum's rows.
    All,
    /// The quantum's logits rows: the head. With none, nothing runs.
    Logits,
}

/// `output = weight * input` over the quantum's rows, launched by the format the weight is stored in. The format
/// decides the route from the rows and the mode; the stage hands it the mode of the quantum (row-exact for a
/// verification, prefill for a prompt's chunks) and the expansion scratch it asked for.
pub struct Linear {
    format: Arc<dyn LinearFormat>,
    weight: WeightRef,
    input: BufferSlot,
    output: BufferSlot,
    rows: LinearRows,
    scratch_region: Option<usize>,
    swiglu: Option<BufferSlot>,
}

impl Linear {
    /// The projection of `weight` by `format`, from `input` to `output`, taking the workspace's scratch region
    /// `scratch_region` when the route needs one.
    pub fn new(
        format: Arc<dyn LinearFormat>,
        weight: WeightRef,
        input: BufferSlot,
        output: BufferSlot,
        rows: LinearRows,
        scratch_region: Option<usize>,
    ) -> Self {
        Self {
            format,
            weight,
            input,
            output,
            rows,
            scratch_region,
            swiglu: None,
        }
    }

    /// The same projection followed by the SwiGLU of its output into `swiglu`: where the weight's format runs the
    /// pair as one launch it does, and everywhere else the stage queues the linear and then the SwiGLU, so the slots
    /// hold the same values either way.
    pub fn with_swiglu(mut self, swiglu: BufferSlot) -> Self {
        self.swiglu = Some(swiglu);
        self
    }
}

impl fmt::Debug for Linear {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Linear")
            .field("weight", &self.weight.name)
            .field("input", &self.input)
            .field("output", &self.output)
            .field("rows", &self.rows)
            .field("scratch_region", &self.scratch_region)
            .field("swiglu", &self.swiglu)
            .finish_non_exhaustive()
    }
}

impl Linear {
    /// The rows this linear covers in `quantum`.
    fn covered(&self, quantum: &DenseQuantum) -> usize {
        match self.rows {
            LinearRows::All => quantum.rows,
            LinearRows::Logits => quantum.logits_rows,
        }
    }
}

impl Launch for Linear {
    fn idle(&self, quantum: &DenseQuantum) -> bool {
        self.covered(quantum) == 0
    }

    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        if self.idle(quantum) {
            return Ok(());
        }
        let rows = self.covered(quantum);
        let mode = mode_of(quantum);
        let needed = self.format.scratch_bytes(&self.weight, rows, mode);
        let scratch = scratch_of(
            scratch_region_of(quantum, self.scratch_region),
            needed,
            &self.weight.name,
            rows,
        )?;
        if let Some(swiglu) = self.swiglu
            && self
                .format
                .submit_gate_up_swiglu(
                    kernels,
                    &self.weight,
                    quantum.slot(self.input),
                    quantum.slot(swiglu),
                    rows,
                    scratch,
                    mode,
                )
                .map_err(fatal)?
        {
            return Ok(());
        }
        self.format
            .submit(
                kernels,
                &self.weight,
                quantum.slot(self.input),
                quantum.slot(self.output),
                rows,
                scratch,
                mode,
            )
            .map_err(fatal)?;
        match self.swiglu {
            Some(swiglu) => kernels
                .swiglu_bf16(
                    quantum.slot(self.output),
                    quantum.slot(swiglu),
                    quantum.rows_u32()?,
                    launch_u32(quantum.config.intermediate_size, "the intermediate size")?,
                )
                .map_err(fatal),
            None => Ok(()),
        }
    }
}

/// The mode a format runs a linear of `quantum` in: row-exact for a verification, prefill for a quantum over a prompt's
/// rows (`SubmitMode::prompt`).
pub(super) fn mode_of(quantum: &DenseQuantum) -> LinearMode {
    LinearMode {
        row_exact: quantum.mode.row_exact,
        prefill: quantum.mode.prompt,
    }
}

/// The workspace region `region` of `quantum` as a [`ScratchRegion`], or `None` when there is no such region.
pub(super) fn scratch_region_of(quantum: &DenseQuantum, region: Option<usize>) -> Option<ScratchRegion> {
    region
        .and_then(|region| quantum.workspace.scratch(region))
        .map(|buffer| ScratchRegion {
            ptr: buffer.ptr(),
            bytes: buffer.bytes(),
        })
}

/// The scratch a linear of `weight` over `rows` rows takes from `region`, the region the stage found, when it needs
/// `needed` bytes. Returns `region` when it holds at least `needed` bytes, and [`ScratchRegion::NONE`] when nothing is
/// needed. Refuses an absent region or one smaller than `needed`, naming both sizes.
pub(super) fn scratch_of(
    region: Option<ScratchRegion>,
    needed: usize,
    weight: &str,
    rows: usize,
) -> Result<ScratchRegion, StageError> {
    match region {
        Some(region) if region.bytes >= needed => Ok(region),
        _ if needed == 0 => Ok(ScratchRegion::NONE),
        found => Err(fatal(format!(
            "{weight} needs {needed} scratch bytes for {rows} rows but the region holds {}",
            found.map_or(0, |region| region.bytes)
        ))),
    }
}

eager!(Linear);

#[cfg(test)]
#[path = "../../tests/unit/stages/linear.rs"]
mod tests;
