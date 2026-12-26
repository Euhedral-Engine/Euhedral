//! Where a chunk's rows lie in their sequence: the position of its first row, the raw indexer tail it reads and the
//! page tables of each cache layer.

use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_cuda::flash_error::FlashError;
use euhedral_inference_settings::KvFormat;

/// Where a call's rows lie in their sequence, and the per-chunk device state of that sequence a token mixer reads. The
/// sequence's owner makes it (for sparse attention from [`QsaState::begin_chunk`](super::qsa_state::QsaState) and the
/// cache's page tables); a mixer with no state per position (GDN) ignores it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkAt {
    /// The position of the call's first row in its sequence.
    pub start: u32,
    /// The device tables of the K and V page addresses of the layer's cache.
    pub key_table: DevicePtr,
    pub value_table: DevicePtr,
    pub kv_format: KvFormat,
    /// The slot (0 or 1) of the raw indexer tail the chunk reads; it writes the other.
    pub tail_slot: u32,
}

impl Default for ChunkAt {
    /// The first chunk of a sequence that has no cache: no page tables, which the mixers that need them refuse.
    fn default() -> Self {
        Self {
            start: 0,
            key_table: DevicePtr::NULL,
            value_table: DevicePtr::NULL,
            kv_format: KvFormat::Nvfp4,
            tail_slot: 0,
        }
    }
}

/// Where one chunk's rows lie in their sequence, for every layer that reads the cache: what the sequence's owner makes
/// when it builds the chunk's quantum, and what a layer's block takes its [`ChunkAt`] from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkPlacement {
    start: u32,
    tail_slot: u32,
    kv_format: KvFormat,
    /// The K and V page tables of each cache layer, by cache layer index.
    tables: Vec<(DevicePtr, DevicePtr)>,
}

impl ChunkPlacement {
    /// The placement of a chunk starting at `start`, reading raw tail slot `tail_slot` (0 or 1), over `tables`.
    /// Refuses a slot that is neither.
    pub fn new(
        start: u32,
        tail_slot: u32,
        kv_format: KvFormat,
        tables: Vec<(DevicePtr, DevicePtr)>,
    ) -> Result<Self, FlashError> {
        if tail_slot > 1 {
            return Err(FlashError::refused(
                "chunk placement",
                format!("the raw tail has slots 0 and 1, not {tail_slot}"),
            ));
        }
        Ok(Self {
            start,
            tail_slot,
            kv_format,
            tables,
        })
    }

    /// The position of the chunk's first row.
    pub fn start(&self) -> u32 {
        self.start
    }

    /// The chunk of the cache layer `layer`: refuses a layer the placement has no tables for.
    pub fn at(&self, layer: usize) -> Result<ChunkAt, String> {
        let (key_table, value_table) = self.tables.get(layer).ok_or_else(|| {
            format!(
                "the chunk's placement has tables for {} cache layers, not layer {layer}",
                self.tables.len()
            )
        })?;
        Ok(ChunkAt {
            start: self.start,
            key_table: *key_table,
            value_table: *value_table,
            kv_format: self.kv_format,
            tail_slot: self.tail_slot,
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/flash/chunk.rs"]
mod tests;
