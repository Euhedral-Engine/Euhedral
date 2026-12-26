//! Device state retained at the first row of a two-row verification.

use std::sync::Arc;

use euhedral_graph::Marker;
use euhedral_inference_cuda::types::RecurrenceRecord;
use euhedral_inference_cuda::{CudaError, CudaLibrary, DeviceBuffer, DevicePtr, KernelOps};
use euhedral_inference_model::flash::buffers::Carver;
use euhedral_inference_model::flash::seq_state::{LayerSizes, LayerState, SequenceLayout, SequenceSpec};
use euhedral_inference_model::flash::sequence::{Op, OpList};

use super::FlashError;

const OP: &str = "Flash verification prefix";

#[derive(Clone, Copy, Debug)]
pub struct GdnPrefix {
    pub history: DevicePtr,
    pub recurrent: RecurrenceRecord,
}

#[derive(Debug)]
pub struct Checkpoint {
    _allocation: DeviceBuffer,
    layers: Vec<Option<GdnPrefix>>,
    ple: DevicePtr,
    repair: Vec<Op<'static>>,
}

fn carve(spec: &SequenceSpec, heads: u32, base: DevicePtr) -> (Carver, Vec<Option<GdnPrefix>>, DevicePtr) {
    let mut carver = Carver::new(base);
    let control_bytes = u64::from(heads) * 4;
    let layers = spec
        .layers
        .iter()
        .map(|layer| match *layer {
            LayerSizes::GatedDeltaNet {
                history_bytes,
                recurrent_bytes,
            } => Some(GdnPrefix {
                history: carver.take(history_bytes),
                recurrent: RecurrenceRecord {
                    state: carver.take(recurrent_bytes),
                    alpha: carver.take(control_bytes),
                    beta: carver.take(control_bytes),
                },
            }),
            LayerSizes::Attention => None,
        })
        .collect();
    let ple = carver.take(spec.ple_history_bytes);
    (carver, layers, ple)
}

impl Checkpoint {
    pub fn bytes(spec: &SequenceSpec, heads: u32) -> u64 {
        carve(spec, heads, DevicePtr::NULL).0.bytes()
    }

    pub fn allocate(
        library: &Arc<CudaLibrary>,
        spec: &SequenceSpec,
        heads: u32,
        live: &SequenceLayout,
    ) -> Result<Self, FlashError> {
        let bytes = Self::bytes(spec, heads) as usize;
        let allocation =
            DeviceBuffer::alloc(library, bytes).map_err(|error| FlashError::refused(OP, error.to_string()))?;
        let (_, layers, ple) = carve(spec, heads, allocation.ptr());
        let mut repair = Vec::new();
        for (index, layer) in spec.layers.iter().enumerate() {
            match (*layer, layers[index], live.layer(index)) {
                (LayerSizes::Attention, None, Some(LayerState::Attention(_))) => {}
                (
                    LayerSizes::GatedDeltaNet {
                        history_bytes,
                        recurrent_bytes,
                    },
                    Some(prefix),
                    Some(LayerState::Gdn(live)),
                ) => {
                    repair.push(Op::Copy {
                        source: prefix.history,
                        destination: live.conv_history,
                        bytes: history_bytes,
                    });
                    repair.push(Op::Copy {
                        source: prefix.recurrent.state,
                        destination: live.recurrent,
                        bytes: recurrent_bytes,
                    });
                }
                _ => {
                    return Err(FlashError::refused(
                        OP,
                        format!("layer {index} disagrees with the live layout"),
                    ));
                }
            }
        }
        repair.push(Op::Copy {
            source: ple,
            destination: live.ple_history(),
            bytes: spec.ple_history_bytes,
        });
        Ok(Self {
            _allocation: allocation,
            layers,
            ple,
            repair,
        })
    }

    pub fn gdn(&self, layer: usize) -> Option<GdnPrefix> {
        self.layers.get(layer).copied().flatten()
    }

    pub fn ple(&self) -> DevicePtr {
        self.ple
    }

    pub fn repair(&self, kernels: &mut dyn KernelOps) -> Result<(), CudaError> {
        for op in &self.repair {
            op.queue(kernels)?;
        }
        Ok(())
    }
}

/// Retains the history after one row, before the two-row update overwrites the live buffer.
pub(super) fn retain_history(
    ops: &mut OpList<'static>,
    old: DevicePtr,
    first: DevicePtr,
    prefix: DevicePtr,
    width: u32,
    rows: u32,
) {
    if rows == 0 {
        return;
    }
    let row_bytes = u64::from(width) * 2;
    let keep = u64::from(rows - 1) * row_bytes;
    if keep > 0 {
        ops.push(Op::Copy {
            source: old.offset(row_bytes),
            destination: prefix,
            bytes: keep,
        });
    }
    ops.push(Op::Copy {
        source: first,
        destination: prefix.offset(keep),
        bytes: row_bytes,
    });
}

/// The continuation of one verification attempt at the sequence owner.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Progress {
    Verifying { id: u64, proposed: u32 },
    Repairing(u64),
}

impl Progress {
    pub(super) fn proposed(&self, retired: u64) -> Option<u32> {
        match *self {
            Self::Verifying { id, proposed } if id == retired => Some(proposed),
            _ => None,
        }
    }

    pub(super) fn repairing(&self, id: u64) -> bool {
        matches!(self, Self::Repairing(active) if *active == id)
    }
}

/// The tokens and context produced by a retired verification graph. The owner settles this before emitting a result.
#[derive(Debug)]
pub struct Verified {
    pub(super) id: u64,
    pub(super) result: Result<Choices, String>,
}

#[derive(Debug)]
pub(super) struct Choices {
    pub(super) tokens: [u32; 2],
    pub(super) first_context: Box<[i32]>,
    pub(super) full_context: Box<[i32]>,
}

/// A repair marker's confirmation and the first-row context that was repaired.
#[derive(Debug)]
pub struct Repaired {
    pub(super) id: u64,
    pub(super) marker: Marker,
    pub(super) confirmed: bool,
    pub(super) result: Result<(u32, Box<[i32]>), String>,
}

/// What the owner may publish after it has advanced the matching device and host frontiers.
#[derive(Debug, PartialEq, Eq)]
pub enum Settled {
    /// Both rows committed. The proposed token is the first value.
    Accepted([u32; 2]),
    /// Only the anchor was consumed. The unconsumed replacement token is the value.
    Rejected(u32),
}

#[cfg(test)]
#[path = "../../tests/unit/flash/prefix.rs"]
mod tests;
