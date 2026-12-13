//! What a sequence owns on the device: its attention cache, its Gated DeltaNet state and its attention scratch.

pub mod attention;
pub mod gdn;
pub mod kv;

use euhedral_inference_cuda::AllocationId;

use attention::AttentionScratch;
use gdn::GdnStates;

/// A sequence of a runtime, the unit a step belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SequenceId(pub usize);

/// What the stages of a quantum read of a sequence: its GDN state and its attention scratch. Allocated once, at
/// full size, and shared by every quantum of the sequence; nothing about it changes while quanta run, except the
/// contents of the buffers the stages write.
#[derive(Debug)]
pub struct SequenceDevice {
    pub gdn: GdnStates,
    pub scratch: AttentionScratch,
}

impl SequenceDevice {
    /// The allocation serials of every buffer the stages of a quantum read or write here, in a fixed order: what a
    /// captured graph of the sequence is keyed on.
    pub fn generations(&self, out: &mut Vec<AllocationId>) {
        self.gdn.generations(out);
        self.scratch.generations(out);
    }
}
