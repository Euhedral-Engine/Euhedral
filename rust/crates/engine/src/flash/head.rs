//! The head of a Flash-Next quantum (`Stages.Head`): the logits of the quantum's last row and what the host takes
//! from them, either the selection key of the greedy argmax or the whole BF16 row.
//!
//! The final mix of the last row is the head's norm: [`super::block::FinalMix`] writes it into
//! [`FlashRegions::final_mixed`], and the head multiplies it by the output
//! weights. The head runs only for a quantum that scores a row ([`FlashQuantum::logits_rows`] above 0), so it runs
//! only for the last chunk of a prompt.

use std::sync::Arc;

use euhedral_graph::StageError;
use euhedral_inference_cuda::launch::flash_kernels::Qwen4Kernel;
use euhedral_inference_cuda::shapes::KernelArguments;
use euhedral_inference_cuda::{DevicePtr, KernelOps};

use super::{FlashError, ops};
use crate::flash::quantum::FlashQuantum;
use crate::stages::sampling::KEY_BYTES;
use crate::stages::{Launch, fatal};
use euhedral_inference_model::flash::buffers::FlashRegions;
use euhedral_inference_model::flash::buffers::Weight;
use euhedral_inference_model::flash::sequence::{Op, OpList, queue_all};
use euhedral_inference_model::residency::flash::INT8_HEAD_BYTES;

const OP: &str = "head";
const BF16: u64 = 2;

/// What the host reads of the logits row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Select {
    /// The selection key of the greedy argmax, written at the address.
    Key(DevicePtr),
    /// The whole row.
    Row,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum HeadWeights {
    Bf16(Weight),
    Int8(Weight),
}

/// The logits of the last row and the copy of what the host reads.
#[derive(Debug)]
pub struct HeadStage {
    head: HeadWeights,
    logits: DevicePtr,
    final_mixed: DevicePtr,
    hidden: u32,
    vocabulary: u32,
    mix: Option<Arc<super::block::FinalMix>>,
}

impl HeadStage {
    /// The head over the output weights `head` (`vocabulary` rows of `hidden` BF16 entries), writing one BF16 logits
    /// row at `logits`, which the workspace owner carves (the residency plan counts it) and which holds at least
    /// `vocabulary` entries.
    pub fn new(
        head: Weight,
        logits: DevicePtr,
        regions: &FlashRegions,
        hidden: u32,
        vocabulary: u32,
    ) -> Result<Self, FlashError> {
        Self::with_weights(HeadWeights::Bf16(head), logits, regions, hidden, vocabulary)
    }

    pub(super) fn with_weights(
        head: HeadWeights,
        logits: DevicePtr,
        regions: &FlashRegions,
        hidden: u32,
        vocabulary: u32,
    ) -> Result<Self, FlashError> {
        if hidden == 0 || vocabulary == 0 || !hidden.is_multiple_of(8) {
            return Err(FlashError::refused(
                OP,
                format!(
                    "a head of {vocabulary} entries over {hidden} hidden values: both are positive and the width is a multiple of 8"
                ),
            ));
        }
        if hidden != regions.shape().hidden {
            return Err(FlashError::refused(
                OP,
                format!(
                    "a head over {hidden} hidden values, the regions hold {}",
                    regions.shape().hidden
                ),
            ));
        }
        let expected = u64::from(vocabulary) * u64::from(hidden) * BF16;
        match head {
            HeadWeights::Bf16(weight) if weight.bytes != expected => {
                return Err(FlashError::refused(OP, format!("BF16 head needs {expected} bytes")));
            }
            HeadWeights::Int8(weight)
                if (hidden, vocabulary, weight.bytes) != (2048, 248_320, INT8_HEAD_BYTES)
                    || weight.address.is_null()
                    || !weight.address.get().is_multiple_of(256) =>
            {
                return Err(FlashError::refused(OP, "invalid planar INT8 head arena"));
            }
            _ => {}
        }
        if !logits.get().is_multiple_of(16) {
            return Err(FlashError::refused(
                OP,
                format!("the logits row at {:#x} is not 16-byte aligned", logits.get()),
            ));
        }
        Ok(Self {
            head,
            logits,
            final_mixed: regions.final_mixed,
            hidden,
            vocabulary,
            mix: None,
        })
    }

    pub(super) fn with_verifier_mix(mut self, mix: Arc<super::block::FinalMix>) -> Self {
        self.mix = Some(mix);
        self
    }

    fn verify(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        if matches!(self.head, HeadWeights::Int8(_)) {
            return Err(fatal("the INT8 output head does not support verification"));
        }
        let selection = quantum
            .selection()
            .ok_or_else(|| fatal("verification has no selection"))?;
        let mix = self
            .mix
            .as_ref()
            .ok_or_else(|| fatal("verification has no final mix"))?;
        let exact = kernels.exact_numerics();
        for row in 0..2 {
            queue_all(&mix.ops_for_row(row, exact).map_err(fatal)?, kernels).map_err(fatal)?;
            let key = selection.device_keys().offset(u64::from(row) * KEY_BYTES as u64);
            queue_all(&self.ops(exact, Select::Key(key)).map_err(fatal)?, kernels).map_err(fatal)?;
        }
        Op::Readback {
            destination: selection.readback(),
            offset: 0,
            source: selection.device_keys(),
            bytes: 2 * KEY_BYTES,
        }
        .queue(kernels)
        .map_err(fatal)
    }

    /// The bytes of the logits row.
    pub fn row_bytes(&self) -> u64 {
        u64::from(self.vocabulary) * BF16
    }

    /// The operations that write the logits row, and the key when `select` names one, in the order they are queued.
    pub fn ops<'a>(&self, exact: bool, select: Select) -> Result<OpList<'a>, FlashError> {
        let mut list = OpList::new();
        let projection = match self.head {
            HeadWeights::Bf16(weight) => ops::linear_bf16(
                self.final_mixed,
                weight.address,
                self.logits,
                1,
                self.hidden,
                self.vocabulary,
                exact,
            )?,
            HeadWeights::Int8(weight) => {
                let scale_offset = u64::from(self.hidden) * u64::from(self.vocabulary);
                Qwen4Kernel::HeadInt8.launch(
                    [self.vocabulary / 8, 1, 1],
                    [256, 1, 1],
                    KernelArguments::new()
                        .pointer(self.final_mixed)
                        .pointer(weight.address)
                        .pointer(weight.address.offset(scale_offset))
                        .pointer(self.logits)
                        .int32(self.hidden)
                        .int32(self.vocabulary),
                )
            }
        };
        list.push(Op::Launch(projection));
        if let Select::Key(keys) = select {
            list.push(Op::Argmax {
                logits: self.logits,
                entries: self.vocabulary,
                keys,
            });
        }
        Ok(list)
    }

    /// The device bytes the host copy of `select` reads: where they are and how many.
    pub fn readback(&self, select: Select) -> (DevicePtr, usize) {
        match select {
            Select::Key(keys) => (keys, KEY_BYTES),
            Select::Row => (self.logits, self.row_bytes() as usize),
        }
    }

    /// Where the head's row goes and how the host reads it, from what the quantum scores and offers: `logits_rows`
    /// rows (the head writes one: the last of one sequence's rows), a row readback (`row_bytes` of its rows and where
    /// they are copied to) and a selection (its keys and where they are copied to). The row readback wins when both
    /// are offered. Refuses a count of rows other than one, a readback of another row size and an offer of neither.
    pub fn route<D>(
        &self,
        logits_rows: usize,
        row: Option<(usize, D)>,
        keys: Option<(DevicePtr, D)>,
    ) -> Result<(Select, D), FlashError> {
        if logits_rows != 1 {
            return Err(FlashError::refused(
                OP,
                format!("the head writes one logits row, the quantum scores {logits_rows}"),
            ));
        }
        match (row, keys) {
            (Some((bytes, destination)), _) => {
                if bytes as u64 != self.row_bytes() {
                    return Err(FlashError::refused(
                        OP,
                        format!(
                            "the row readback holds rows of {bytes} bytes, the logits row is {}",
                            self.row_bytes()
                        ),
                    ));
                }
                Ok((Select::Row, destination))
            }
            (None, Some((keys, destination))) => Ok((Select::Key(keys), destination)),
            (None, None) => Err(FlashError::refused(
                OP,
                "a quantum that scores a row has neither a selection nor a row readback".to_owned(),
            )),
        }
    }
}

impl Launch<FlashQuantum> for HeadStage {
    fn idle(&self, quantum: &FlashQuantum) -> bool {
        quantum.logits_rows == 0
    }

    fn launch(&self, quantum: &FlashQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        if self.idle(quantum) {
            return Ok(());
        }
        if quantum.verifies() {
            return self.verify(quantum, kernels);
        }
        let row = quantum
            .row_readback()
            // The pinned buffer belongs to the quantum, which retires only after the marker that follows this launch.
            .map(|rows| (rows.row(0).map_or(0, <[u8]>::len), rows.pinned()));
        let keys = quantum
            .selection()
            .map(|selection| (selection.device_keys(), selection.readback()));
        let (select, destination) = self.route(quantum.logits_rows, row, keys).map_err(fatal)?;
        let mut list = self.ops(kernels.exact_numerics(), select).map_err(fatal)?;
        let (source, bytes) = self.readback(select);
        list.push(Op::Readback {
            destination,
            offset: 0,
            source,
            bytes,
        });
        if let Some(bank) = quantum.static_route {
            list.push(Op::Readback {
                destination: quantum.moe_block().staging().descriptor(),
                offset: 0,
                source: bank.table.offset(super::static_bank::UPLOAD_BYTES as u64),
                bytes: super::static_bank::STATUS_BYTES,
            });
        }
        queue_all(&list, kernels).map_err(fatal)
    }
}

eager!(HeadStage);

#[cfg(test)]
mod tests;
