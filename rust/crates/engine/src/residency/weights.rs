//! The loaded arena of the model's device tensors: the tensors keyed by `(LayerIndex, Role)` and the memory they
//! address.

use std::collections::HashMap;
use std::sync::Arc;

use euhedral_inference_cuda::{DeviceBuffer, DevicePtr, HostWeightsArena};
use euhedral_inference_model::weights::{LayerIndex, Role, WeightRef};
use euhedral_memory::Claim;

use crate::stages::transfer::DiskTier;

/// The device tensors of a loaded model, in one arena, keyed by `(LayerIndex, Role)`.
#[derive(Debug)]
pub struct Weights {
    tensors: HashMap<(LayerIndex, Role), WeightRef>,
    // Declared before the arenas and the claims: the tensors above address this memory.
    arena: DeviceBuffer,
    /// The pinned host arena the host-held tensors are read from, when the plan holds any.
    host: Option<Arc<HostWeightsArena>>,
    /// The window the disk-held tensors are read through, with the reader that fills it; it goes after the quanta that
    /// copy from it, with the weights.
    disk: Option<Arc<DiskTier>>,
    /// The device slots the staged weights are copied into, when the plan stages any.
    staging: Option<DeviceBuffer>,
    /// The arenas' bytes in the engine's memory account, released when the arenas are freed.
    claims: Vec<Claim>,
}

impl Weights {
    /// The weights of `tensors`, which address `device` and, for the ones the plan holds on the host, `host`.
    pub fn new(
        device: DeviceBuffer,
        host: Option<Arc<HostWeightsArena>>,
        tensors: HashMap<(LayerIndex, Role), WeightRef>,
    ) -> Self {
        Self {
            tensors,
            arena: device,
            host,
            disk: None,
            staging: None,
            claims: Vec::new(),
        }
    }

    /// The weights, with the device `ring` the staged weights are copied into: it lives as long as the weights, which
    /// the kernels that read its slots are over before they are dropped.
    pub fn with_staging(mut self, ring: DeviceBuffer) -> Self {
        self.staging = Some(ring);
        self
    }

    /// The weights, with the `disk` tier the tensors the plan leaves in the artifact file are read through.
    pub fn with_disk(mut self, disk: Arc<DiskTier>) -> Self {
        self.disk = Some(disk);
        self
    }

    /// The disk tier, when the plan leaves weights in the artifact file.
    pub fn disk_tier(&self) -> Option<&Arc<DiskTier>> {
        self.disk.as_ref()
    }

    /// The address of the first staging slot, when the plan stages weights.
    pub fn staging_base(&self) -> Option<DevicePtr> {
        self.staging.as_ref().map(DeviceBuffer::ptr)
    }

    /// The weights, with `claim` for the bytes of an arena: it is held until the arenas are freed.
    pub fn with_claim(mut self, claim: Claim) -> Self {
        self.claims.push(claim);
        self
    }

    /// The pinned host arena, when the plan holds weights on the host.
    pub fn host_arena(&self) -> Option<&Arc<HostWeightsArena>> {
        self.host.as_ref()
    }

    /// The bytes the host arena holds.
    pub fn host_bytes(&self) -> u64 {
        self.host.as_ref().map_or(0, |arena| arena.len() as u64)
    }

    /// The tensor of `layer` in `role`.
    pub fn get(&self, layer: LayerIndex, role: Role) -> Option<&WeightRef> {
        self.tensors.get(&(layer, role))
    }

    /// Every tensor with its key.
    pub fn iter(&self) -> impl Iterator<Item = (&(LayerIndex, Role), &WeightRef)> {
        self.tensors.iter()
    }

    /// How many tensors are loaded.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The bytes the arena holds on the device.
    pub fn device_bytes(&self) -> u64 {
        self.arena.bytes() as u64
    }
}
