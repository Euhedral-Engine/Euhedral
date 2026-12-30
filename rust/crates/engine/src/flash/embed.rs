//! The embedding of a quantum's tokens over the residual streams (`Stages.Embed`): the table lookup into one row of
//! `hidden` values per token, then the repeat of each row into every stream.

use euhedral_graph::{Marker, StageError};
use euhedral_inference_cuda::{DevicePtr, KernelOps};

use super::{FlashError, ops};
use crate::flash::quantum::FlashQuantum;
use crate::stages::{Launch, StageQuantum, fatal, launch_u32};
use euhedral_inference_model::flash::buffers::Weight;
use euhedral_inference_model::flash::buffers::{FlashRegions, ScratchSizes, StreamShape};
use euhedral_inference_model::flash::sequence::{Op, OpList, queue_all};
use euhedral_inference_model::workspace_layout::BufferSlot;

/// The embedding lookup and the stream repeat of one quantum.
#[derive(Clone, Debug)]
pub struct EmbedStreams {
    table: Weight,
    vocabulary: u32,
    shape: StreamShape,
    regions: FlashRegions,
}

impl EmbedStreams {
    /// The lookup in `table` (`[vocabulary, hidden]` BF16) into the streams of `regions`. Refuses regions of another
    /// stream shape.
    pub fn new(table: Weight, vocabulary: u32, shape: StreamShape, regions: FlashRegions) -> Result<Self, FlashError> {
        let bytes = u64::from(vocabulary) * u64::from(shape.hidden) * 2;
        if vocabulary == 0 || table.bytes != bytes {
            return Err(FlashError::refused(
                "embed",
                format!(
                    "the table holds {} bytes, a {vocabulary} x {} BF16 table holds {bytes}",
                    table.bytes, shape.hidden
                ),
            ));
        }
        regions.require("embed", shape, ScratchSizes::default())?;
        Ok(Self {
            table,
            vocabulary,
            shape,
            regions,
        })
    }

    /// The operations for `rows` rows reading their ids from `ids`.
    pub fn ops(&self, ids: DevicePtr, rows: u32) -> Result<OpList<'static>, FlashError> {
        let mut list = OpList::new();
        list.push(Op::Launch(ops::embedding(
            self.table.address,
            ids,
            self.regions.embedded,
            rows,
            self.shape.hidden,
            self.vocabulary,
        )?));
        list.push(Op::Launch(ops::repeat_streams(
            self.regions.embedded,
            self.regions.state,
            rows,
            self.shape.streams,
            self.shape.hidden,
        )?));
        Ok(list)
    }
}

/// Input preparation the embedding borrows from its quantum.
trait EmbedInput: StageQuantum {
    fn rows(&self) -> usize;
    fn ids(&self) -> DevicePtr;
    fn preparation(&self) -> Option<Marker>;
}

impl EmbedInput for FlashQuantum {
    fn rows(&self) -> usize {
        self.rows
    }

    fn ids(&self) -> DevicePtr {
        self.slot(BufferSlot::TokenIds)
    }

    fn preparation(&self) -> Option<Marker> {
        self.prepared
    }
}

impl<Q: EmbedInput> Launch<Q> for EmbedStreams {
    fn idle(&self, quantum: &Q) -> bool {
        quantum.rows() == 0
    }

    /// The owner's marker covers the cache reservation and the quantum's input record. Blocks follow this stage.
    fn waits(&self, quantum: &Q) -> Vec<Marker> {
        quantum.preparation().into_iter().collect()
    }

    fn launch(&self, quantum: &Q, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let rows = launch_u32(quantum.rows(), "the Flash embedding rows")?;
        if rows > self.regions.capacity_rows() {
            return Err(fatal(format!(
                "a quantum of {rows} rows exceeds the {} rows the flash regions hold",
                self.regions.capacity_rows()
            )));
        }
        let ops = self.ops(quantum.ids(), rows).map_err(fatal)?;
        queue_all(&ops, kernels).map_err(fatal)
    }
}

eager!(EmbedStreams);

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/flash/preparation_wait.rs"]
mod preparation_wait;
