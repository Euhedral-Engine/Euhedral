//! The workspace: one device buffer per slot of the execution plan, sized once at load for a prefill chunk's rows.
//!
//! Nothing grows while quanta run: a quantum that needs more rows than the workspace holds is refused when it is
//! admitted. Two views of one slot may alias only where the plan's edges order their users; that ordering belongs to
//! the stage graph, not to this crate. Every slot holds the widest use any view of the plan makes of it, at
//! the workspace's rows.

use std::sync::Arc;

use euhedral_inference_cuda::{AllocationId, CudaError, CudaLibrary, DeviceBuffer, DevicePtr};
use euhedral_memory::Claim;

use crate::config::ModelConfig;
use crate::workspace_layout::{
    BufferSlot, INPUT_RECORDS, WorkspaceError, WorkspaceRows, copies, input_record_bytes, slot_bytes, slot_rows,
    workspace_bytes_with_records,
};

/// The device buffers of the workspace.
#[derive(Debug)]
pub struct Workspace {
    rows: WorkspaceRows,
    records: u64,
    slots: Vec<DeviceBuffer>,
    /// The expansion scratch regions of the linear routes.
    scratch: Vec<DeviceBuffer>,
    /// The buffers' bytes in the engine's memory account, released when the buffers are freed (declared last).
    claims: Vec<Claim>,
}

impl Workspace {
    /// The bytes [`Workspace::allocate_with_records`] allocates for `rows`, `records` input records and the scratch
    /// regions `scratch_bytes`: what to claim before it runs.
    pub fn allocation_bytes(config: &ModelConfig, rows: WorkspaceRows, scratch_bytes: &[u64], records: u64) -> u64 {
        workspace_bytes_with_records(config, rows, records.max(INPUT_RECORDS)) + scratch_bytes.iter().sum::<u64>()
    }

    /// The workspace, with `claim` for some of its bytes: it is held until the buffers are freed.
    pub fn hold(&mut self, claim: Claim) {
        self.claims.push(claim);
    }

    /// Allocates one buffer per slot for `rows`, and one per scratch region of `scratch_bytes`. A region of 0 bytes
    /// is not allocated. This allocates with the waiting `cudaMalloc`: startup only.
    pub fn allocate(
        library: &Arc<CudaLibrary>,
        config: &ModelConfig,
        rows: WorkspaceRows,
        scratch_bytes: &[u64],
    ) -> Result<Workspace, CudaError> {
        Self::allocate_with_records(library, config, rows, scratch_bytes, INPUT_RECORDS)
    }

    /// As [`Workspace::allocate`], holding `records` input records (at least [`INPUT_RECORDS`]): the quanta of a
    /// speculative step are admitted together and each reads its own record.
    pub fn allocate_with_records(
        library: &Arc<CudaLibrary>,
        config: &ModelConfig,
        rows: WorkspaceRows,
        scratch_bytes: &[u64],
        records: u64,
    ) -> Result<Workspace, CudaError> {
        let records = records.max(INPUT_RECORDS);
        let mut slots = Vec::with_capacity(BufferSlot::ALL.len());
        for slot in BufferSlot::ALL {
            slots.push(DeviceBuffer::alloc(
                library,
                (copies(slot, records) * slot_bytes(config, slot, rows)) as usize,
            )?);
        }
        let mut scratch = Vec::with_capacity(scratch_bytes.len());
        for bytes in scratch_bytes.iter().copied().filter(|bytes| *bytes > 0) {
            scratch.push(DeviceBuffer::alloc(library, bytes as usize)?);
        }
        let workspace = Workspace {
            rows,
            records,
            slots,
            scratch,
            claims: Vec::new(),
        };
        debug_assert_eq!(
            workspace.retained_bytes(),
            Workspace::allocation_bytes(config, rows, scratch_bytes, records),
            "the bytes claimed before the allocation are the bytes it took"
        );
        Ok(workspace)
    }

    /// The input records the workspace holds.
    pub fn records(&self) -> usize {
        self.records as usize
    }

    /// The rows the workspace was sized for.
    pub fn rows(&self) -> WorkspaceRows {
        self.rows
    }

    /// The view of a quantum of `rows` rows, or the refusal when the workspace is too small for it.
    pub fn view(&self, rows: u64) -> Result<WorkspaceView<'_>, WorkspaceError> {
        self.rows.check(rows)?;
        Ok(WorkspaceView { workspace: self, rows })
    }

    /// The expansion scratch region `region`, if the plan has one.
    pub fn scratch(&self, region: usize) -> Option<&DeviceBuffer> {
        self.scratch.get(region)
    }

    /// The allocation serial of every slot and scratch region, in slot order: what a captured graph that reads the
    /// workspace is keyed on.
    pub fn generations(&self) -> impl Iterator<Item = AllocationId> + '_ {
        self.slots.iter().chain(&self.scratch).map(DeviceBuffer::generation)
    }

    /// The device bytes the workspace holds.
    pub fn retained_bytes(&self) -> u64 {
        self.slots
            .iter()
            .chain(&self.scratch)
            .map(|buffer| buffer.bytes() as u64)
            .sum()
    }

    /// The buffer of `slot`. The input record's holds [`Workspace::records`] records, one after the other.
    pub fn buffer(&self, slot: BufferSlot) -> &DeviceBuffer {
        &self.slots[slot.index()]
    }

    /// The device address of input record `record` (counted modulo the records the workspace holds): the records follow
    /// one another, each at the size the workspace's rows give it.
    pub fn input_record(&self, record: usize) -> DevicePtr {
        let stride = input_record_bytes(self.rows.rows);
        self.slots[BufferSlot::TokenIds.index()]
            .ptr()
            .offset((record as u64 % self.records) * stride)
    }
}

/// A quantum's view of the workspace: its slots at its own row count.
#[derive(Clone, Copy, Debug)]
pub struct WorkspaceView<'w> {
    workspace: &'w Workspace,
    rows: u64,
}

impl WorkspaceView<'_> {
    /// The rows of the quantum.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// The device address of `slot`.
    pub fn ptr(&self, slot: BufferSlot) -> DevicePtr {
        self.workspace.buffer(slot).ptr()
    }

    /// The bytes of `slot` this view uses: its rows of the slot's width.
    pub fn bytes(&self, config: &ModelConfig, slot: BufferSlot) -> u64 {
        match slot.row(config) {
            None => input_record_bytes(self.rows),
            Some((width, element)) => {
                slot_rows(slot, self.rows, self.workspace.rows.logits_rows) * width * element.bytes()
            }
        }
    }

    /// The logits rows the workspace holds; asking for more is refused.
    pub fn logits(&self, rows: u64) -> Result<DevicePtr, WorkspaceError> {
        self.workspace.rows.check_logits(rows)?;
        Ok(self.ptr(BufferSlot::Logits))
    }
}
