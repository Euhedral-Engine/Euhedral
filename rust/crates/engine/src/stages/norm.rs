//! The norms: the rounded residual add with the next RMSNorm in one launch, and the `(1 + w)` RMSNorm
//! (`Stages.ResidualNorm`, `Stages.RmsNorm`).

use euhedral_graph::{Stage, StageCx, StageError, Submitted};
use euhedral_inference_cuda::{DevicePtr, KernelOps};

use super::{DenseQuantum, Launch, QuantumKind, eager, fatal, launch_u32};
use euhedral_inference_model::workspace_layout::BufferSlot;

/// `hidden = residual + delta` and `normalized = rms_norm(hidden) * (1 + weight)`, for the rows of the quantum.
#[derive(Clone, Debug)]
pub struct ResidualRmsNorm {
    residual: BufferSlot,
    delta: BufferSlot,
    weight: DevicePtr,
    hidden: BufferSlot,
    normalized: BufferSlot,
}

impl ResidualRmsNorm {
    /// Adds `delta` to `residual` into `hidden` and normalizes it with the norm at `weight` into `normalized`.
    pub fn new(
        residual: BufferSlot,
        delta: BufferSlot,
        weight: DevicePtr,
        hidden: BufferSlot,
        normalized: BufferSlot,
    ) -> Self {
        Self {
            residual,
            delta,
            weight,
            hidden,
            normalized,
        }
    }
}

impl Launch for ResidualRmsNorm {
    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        kernels
            .residual_rms_norm_bf16(
                quantum.slot(self.residual),
                quantum.slot(self.delta),
                self.weight,
                quantum.slot(self.hidden),
                quantum.slot(self.normalized),
                quantum.rows_u32()?,
                launch_u32(quantum.config.hidden_size, "the hidden size")?,
                quantum.epsilon(),
            )
            .map_err(fatal)
    }
}

/// Which rows a norm covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormRows {
    /// The quantum's rows.
    All,
    /// The final norm, whose rows are the quantum's logits rows: the last ones of the input.
    ///
    /// It also keeps what drafting reads of it. A quantum that seeds drafting normalizes every row into the
    /// sequence's draft seed rows first (`docs/speculation/MTP_CONTRACT.md` section 2), and a draft quantum copies
    /// its last normalized row to the recursion hidden, which seeds the next recursive draft row.
    Final,
}

/// The `(1 + w)` RMSNorm of BF16 rows (`rms_norm_unit_offset_bf16`).
#[derive(Clone, Debug)]
pub struct RmsNormUnitOffset {
    input: BufferSlot,
    output: BufferSlot,
    weight: DevicePtr,
    rows: NormRows,
}

impl RmsNormUnitOffset {
    /// Normalizes `rows` of `input` with the norm at `weight` into `output`.
    pub fn new(input: BufferSlot, output: BufferSlot, weight: DevicePtr, rows: NormRows) -> Self {
        Self {
            input,
            output,
            weight,
            rows,
        }
    }
}

impl RmsNormUnitOffset {
    /// The rows this norm covers in `quantum`.
    fn covered(&self, quantum: &DenseQuantum) -> usize {
        match self.rows {
            NormRows::All => quantum.rows,
            NormRows::Final => quantum.logits_rows,
        }
    }

    fn seeds(&self, quantum: &DenseQuantum) -> bool {
        self.rows == NormRows::Final && quantum.segments().iter().any(|segment| segment.seeds_draft)
    }
}

impl Launch for RmsNormUnitOffset {
    fn idle(&self, quantum: &DenseQuantum) -> bool {
        self.covered(quantum) == 0 && !self.seeds(quantum)
    }

    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        if self.idle(quantum) {
            return Ok(());
        }
        let hidden = quantum.config.hidden_size;
        let width = launch_u32(hidden, "the hidden size")?;
        let row_bytes = hidden as u64 * 2;
        let covered = self.covered(quantum);
        let input = quantum.slot(self.input);
        if self.seeds(quantum) {
            // Each segment that seeds drafting normalizes its own rows into its own sequence's seed rows.
            for segment in quantum.segments().iter().filter(|segment| segment.seeds_draft) {
                let draft = segment
                    .refs
                    .device()
                    .scratch
                    .draft()
                    .ok_or_else(|| fatal("a quantum seeds drafting but the sequence has no draft buffers"))?;
                if segment.rows as u64 > draft.seed_capacity {
                    return Err(fatal(format!(
                        "{} draft seed rows exceed the {} the sequence holds",
                        segment.rows, draft.seed_capacity
                    )));
                }
                kernels
                    .rms_norm_unit_offset_bf16(
                        input.offset(segment.row_offset as u64 * row_bytes),
                        self.weight,
                        draft.seed_rows.ptr(),
                        launch_u32(segment.rows, "the seed rows")?,
                        width,
                        quantum.epsilon(),
                    )
                    .map_err(fatal)?;
            }
        }
        if covered == 0 {
            return Ok(());
        }
        // The final norm of fewer rows than the quantum has reads the last ones.
        let first = (quantum.rows - covered) as u64;
        let output = quantum.slot(self.output);
        kernels
            .rms_norm_unit_offset_bf16(
                input.offset(first * row_bytes),
                self.weight,
                output,
                launch_u32(covered, "the norm rows")?,
                width,
                quantum.epsilon(),
            )
            .map_err(fatal)?;
        if self.rows == NormRows::Final && quantum.kind == QuantumKind::Draft {
            // The last MTP row's hidden seeds the next recursive draft row.
            // A draft quantum is of one sequence.
            let draft = quantum
                .segment()
                .refs
                .device()
                .scratch
                .draft()
                .ok_or_else(|| fatal("a draft quantum's final norm needs the sequence's draft buffers"))?;
            let last = (covered as u64 - 1) * row_bytes;
            kernels
                .copy_device_to_device(draft.recursion_hidden.ptr(), output.offset(last), row_bytes)
                .map_err(fatal)?;
        }
        Ok(())
    }
}

eager!(ResidualRmsNorm, RmsNormUnitOffset);
