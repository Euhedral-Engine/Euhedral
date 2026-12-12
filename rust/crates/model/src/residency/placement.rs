//! Where each object of the model is held: its place in the artifact, its tier and its offset in the arena of that tier.

use euhedral_inference_edrl::{TensorDataType, WeightFormat, WeightLayout};

use crate::weights::{LayerIndex, Role, object_key};

/// Device allocations start on this many bytes, like the driver's.
pub const ARENA_ALIGNMENT: u64 = 256;

/// Where an object's bytes come from in the artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementSource {
    /// The object's whole payload, as the artifact stores it.
    Object,
    /// Rows `first_row..first_row + rows` of the packed MTP attention projection `object`.
    Rows {
        object: String,
        first_row: u64,
        object_rows: u64,
    },
}

/// Where an object's bytes are held while the model runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// In the device arena, at the placement's `offset`.
    Device,
    /// In the pinned host arena, at `offset` (a multiple of [`HOST_ALIGNMENT`](super::budget::HOST_ALIGNMENT)).
    Host { offset: u64 },
    /// In the artifact file, read through the disk window.
    Disk,
}

/// One object of the model: what it is, where its bytes are in the artifact and where they are held.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    /// The artifact's name for the object (the name of the half for a split MTP projection).
    pub name: String,
    pub source: PlacementSource,
    pub shape: Vec<u64>,
    pub dtype: TensorDataType,
    pub format: WeightFormat,
    pub layout: WeightLayout,
    /// The first payload byte of the source object in the artifact.
    pub file_offset: u64,
    /// The bytes the object occupies on the device.
    pub bytes: u64,
    /// Where the object starts in the device weight arena (a multiple of [`ARENA_ALIGNMENT`]); 0 for an object that
    /// is not on the device, whose place is in `tier`.
    pub offset: u64,
    /// Where the object is held.
    pub tier: Tier,
}

impl Placement {
    /// The `(layer, role)` the object is found by, if it is an object and not a companion.
    pub fn key(&self, layers: usize) -> Option<(LayerIndex, Role)> {
        object_key(&self.name, layers)
    }
}
