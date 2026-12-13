//! The pinned memory the embedding read, the MTP block and the heads read their tensors into.
//!
//! These tensors are as large as a layer's, or larger (the embedding table and the output head are 2.5 GB each), and
//! they are read a few times in a run. The layers' pool rounds a loan up to a power of two and allocates it in the
//! frame that asks, and then keeps it until a trim that no calibration calls. So the heads have a buffer of their own:
//! [`HeadStaging`] holds one buffer of the size the largest group of head tensors needs, allocated at open, where a
//! blocking allocation is allowed, and freed with the calibration. A group is the tensors one call reads together.
//! [`HeadStaging::lease`] lends the whole buffer to one group at a time, cut into disjoint parts that start on a page,
//! and the [`Lease`] returns it when it is dropped. No frame allocates or frees pinned memory for these reads, and
//! nothing is rounded up.
//!
//! Call sequence: `open` once; per group `lease`, read each part, use the parts, drop the lease.

use std::slice;
use std::sync::Arc;

use euhedral_inference_cuda::{CudaError, CudaLibrary, PinnedBuffer, PinnedRange};
use euhedral_inference_runtime::Handoff;

use crate::calibrate::CalibrateError;

/// Each part starts on a page, as the layers' loans do.
const PART_ALIGN: usize = 4096;

/// Where each of `sizes` starts, and how many bytes the buffer needs for all of them; `None` when that overflows.
fn layout(sizes: &[usize]) -> Option<(Vec<(usize, usize)>, usize)> {
    let mut parts = Vec::with_capacity(sizes.len());
    let mut end = 0usize;
    for &bytes in sizes {
        let start = end.checked_next_multiple_of(PART_ALIGN)?;
        end = start.checked_add(bytes)?;
        parts.push((start, bytes));
    }
    Some((parts, end))
}

/// The bytes of the buffer the largest of `groups` needs; 0 for no group.
pub(super) fn capacity_of(groups: &[Vec<usize>]) -> Result<usize, CalibrateError> {
    groups
        .iter()
        .map(|sizes| layout(sizes).map(|(_, total)| total))
        .try_fold(0, |most: usize, total| total.map(|total| most.max(total)))
        .ok_or_else(|| CalibrateError::Invalid("the head tensors are too large for one buffer".to_owned()))
}

/// The one buffer of the heads' reads, lent to one group at a time. `B` is the buffer: a [`PinnedBuffer`] in a run.
pub(super) struct HeadStaging<B> {
    home: Arc<Handoff<B>>,
    capacity: usize,
}

impl<B> HeadStaging<B> {
    /// A staging that owns `buffer`, which holds `capacity` bytes.
    fn holding(buffer: Option<B>, capacity: usize) -> Self {
        let home = Arc::new(Handoff::empty());
        if let Some(buffer) = buffer {
            home.send(buffer);
        }
        HeadStaging { home, capacity }
    }

    /// Lends the buffer, cut into one part for each of `sizes`. Refused, with nothing taken, when the parts do not fit
    /// in the buffer, and when it is already lent.
    pub(super) fn lease(&self, sizes: &[usize]) -> Result<Lease<B>, CalibrateError> {
        let fits = layout(sizes).filter(|(_, total)| *total <= self.capacity);
        let Some((parts, _)) = fits else {
            return Err(CalibrateError::Failed(format!(
                "the head tensors {sizes:?} do not fit the staging buffer of {} bytes",
                self.capacity
            )));
        };
        let buffer = self
            .home
            .take()
            .ok_or_else(|| CalibrateError::Failed("the heads' staging buffer is in use".to_owned()))?;
        Ok(Lease {
            buffer: Some(Arc::new(buffer)),
            home: Arc::clone(&self.home),
            claimed: vec![false; parts.len()],
            parts,
        })
    }
}

#[cfg(test)]
impl<B> HeadStaging<B> {
    /// A staging that owns `buffer`, for tests with a stand-in for the pinned buffer.
    pub(super) fn open_with(buffer: B, capacity: usize) -> Self {
        Self::holding(Some(buffer), capacity)
    }
}

impl HeadStaging<PinnedBuffer> {
    /// Allocates the buffer for the largest of `groups` of tensor sizes. Blocks: call it from setup code.
    pub(super) fn open(library: &Arc<CudaLibrary>, groups: &[Vec<usize>]) -> Result<Self, CalibrateError> {
        let capacity = capacity_of(groups)?;
        let buffer = (capacity > 0)
            .then(|| PinnedBuffer::alloc(library, capacity))
            .transpose()
            .map_err(|error: CudaError| CalibrateError::failed("the heads' staging buffer", error))?;
        Ok(Self::holding(buffer, capacity))
    }
}

/// The staging buffer on loan, cut into parts. Dropping it gives the buffer back, unless a clone of it is still out
/// (a range a read never returned): the buffer then stays with that holder, and later leases are refused.
pub(super) struct Lease<B> {
    buffer: Option<Arc<B>>,
    home: Arc<Handoff<B>>,
    parts: Vec<(usize, usize)>,
    /// Which parts a read has been given: a part is given once.
    claimed: Vec<bool>,
}

impl<B> Lease<B> {
    /// Where part `index` starts in the buffer, and its bytes.
    pub(super) fn part(&self, index: usize) -> Option<(usize, usize)> {
        self.parts.get(index).copied()
    }

    /// Hands part `index` to a read: where it starts, its bytes, and a clone of the buffer that the read holds until it
    /// ends. Refused (`None`) for a part that does not exist and for one already given, so two reads never share bytes.
    pub(super) fn claim(&mut self, index: usize) -> Option<(usize, usize, Arc<B>)> {
        let (start, bytes) = self.part(index)?;
        let taken = self.claimed.get_mut(index).filter(|taken| !**taken)?;
        *taken = true;
        Some((start, bytes, Arc::clone(self.buffer())))
    }

    /// Where part `index` starts and its bytes, for the host to read them: refused (`None`) while a clone of the buffer
    /// is out, that is while a read may still be writing.
    pub(super) fn settled(&self, index: usize) -> Option<(usize, usize)> {
        (Arc::strong_count(self.buffer()) == 1)
            .then(|| self.part(index))
            .flatten()
    }

    pub(super) fn buffer(&self) -> &Arc<B> {
        #[allow(
            clippy::expect_used,
            reason = "invariant: a lease holds its buffer until it is dropped"
        )]
        self.buffer.as_ref().expect("a lease holds its buffer until dropped")
    }
}

impl<B> Drop for Lease<B> {
    fn drop(&mut self) {
        if let Some(Ok(buffer)) = self.buffer.take().map(Arc::try_unwrap) {
            self.home.send(buffer);
        }
    }
}

/// What the tensors are read from: it reads the tensor `name` into part `index` of `lease` and gives the lease back to
/// `then`, once, after the read has ended and let go of its part (or at once, with the error, when it cannot start).
pub(super) trait PartReader<B>: Send + Sync + 'static {
    fn read(
        &self,
        name: &str,
        index: usize,
        lease: Lease<B>,
        then: Box<dyn FnOnce(Result<Lease<B>, CalibrateError>) + Send>,
    );
}

/// Reads `names` one after the other, name `i` into part `i`, starting at `index`; `then` gets the lease with every
/// part read, or the first failure.
pub(super) fn read_parts<B: Send + Sync + 'static>(
    reader: Arc<dyn PartReader<B>>,
    names: Vec<String>,
    index: usize,
    lease: Lease<B>,
    then: Box<dyn FnOnce(Result<Lease<B>, CalibrateError>) + Send>,
) {
    let Some(name) = names.get(index).cloned() else {
        return then(Ok(lease));
    };
    let next = Arc::clone(&reader);
    reader.read(
        &name,
        index,
        lease,
        Box::new(move |read| match read {
            Ok(lease) => read_parts(next, names, index + 1, lease, then),
            Err(error) => then(Err(error)),
        }),
    );
}

/// The heads' tensors in pinned memory.
pub(super) type HeadMemory = Lease<PinnedBuffer>;

impl HeadMemory {
    /// The range of part `index`, for a read to fill; `None` when the part was already cut.
    pub(super) fn range(&mut self, index: usize) -> Option<PinnedRange> {
        let (start, bytes, buffer) = self.claim(index)?;
        // SAFETY: the lease is the buffer's only user, its parts do not overlap, and `claim` gave this part once.
        unsafe { PinnedRange::new(&buffer, start, bytes) }
    }

    /// The bytes of part `index`; `None` while any range is out, which is while a read may be writing.
    pub(super) fn bytes(&self, index: usize) -> Option<&[u8]> {
        let (start, bytes) = self.settled(index)?;
        // SAFETY: the part lies inside the buffer (the lease was cut to fit), and no range is out, so nothing writes.
        Some(unsafe { slice::from_raw_parts(self.buffer().as_ptr().add(start), bytes) })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/calibrate/device/staging.rs"]
mod tests;
