//! The device regions the dense part reads and writes: the residual streams and what feeds them, and the scratch of one
//! block. A session allocates one buffer of [`FlashRegions::bytes`] and carves it with [`FlashRegions::over`]; the
//! scratch of a block is carved from [`FlashRegions::layer_scratch`] with the block's own `carve`.
//!
//! Every region and every scratch buffer starts at a multiple of [`ALIGNMENT`], so a BF16 linear's 16-byte alignment holds whatever
//! the row count and the low rank are (back to back it holds only when each extent is a multiple of 8 values). A
//! kernel's results do not depend on where its buffers lie.

use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_cuda::flash_error::FlashError;

/// A weight tensor on the device: its address and its size in bytes (the NVFP4 linears take both).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    pub address: DevicePtr,
    pub bytes: u64,
}

/// The expansion scratch the native route quantizes the activations into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expansion {
    pub address: DevicePtr,
    pub bytes: u64,
}

/// The start of every region and scratch buffer.
pub const ALIGNMENT: u64 = 256;

const BF16: u64 = 2;

/// Hands out consecutive aligned ranges from a base address; with base 0 it sizes them.
#[derive(Clone, Copy, Debug)]
pub struct Carver {
    base: u64,
    used: u64,
}

impl Carver {
    pub fn new(base: DevicePtr) -> Self {
        Self {
            base: base.get(),
            used: 0,
        }
    }

    /// The next `bytes` bytes, at an aligned offset.
    pub fn take(&mut self, bytes: u64) -> DevicePtr {
        let start = self.used.next_multiple_of(ALIGNMENT);
        self.used = start + bytes;
        // SAFETY: an address inside the region the caller carves, or a size computed from base 0; carving never
        // dereferences it.
        unsafe { DevicePtr::from_raw(self.base + start) }
    }

    /// The bytes handed out so far, with the padding of the last.
    pub fn bytes(&self) -> u64 {
        self.used.next_multiple_of(ALIGNMENT)
    }
}

/// The shape of the residual streams the regions hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    pub hidden: u32,
    pub streams: u32,
}

impl StreamShape {
    /// Streams of `hidden` values. The embedding kernel reads rows of multiples of 8 values, so `hidden` is one.
    pub fn new(hidden: u32, streams: u32) -> Result<Self, FlashError> {
        if streams == 0 || hidden == 0 || !hidden.is_multiple_of(8) {
            return Err(FlashError::refused(
                "stream shape",
                format!("{streams} streams of {hidden} values: both are positive and the width is a multiple of 8"),
            ));
        }
        u64::from(hidden)
            .checked_mul(u64::from(streams))
            .filter(|width| *width <= u64::from(u32::MAX))
            .ok_or_else(|| {
                FlashError::refused(
                    "stream shape",
                    format!("{streams} streams of {hidden} values exceed 32 bits"),
                )
            })?;
        Ok(Self { hidden, streams })
    }

    /// The values of one row of all streams.
    pub fn state_width(&self) -> u32 {
        self.hidden * self.streams
    }
}

/// The sizes of the three scratch regions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScratchSizes {
    /// The scratch of a hyper-connection mix.
    pub hyper: u64,
    /// The scratch of the one block in flight (as large as the largest block's).
    pub layer: u64,
    /// The expansion scratch of the NVFP4 linears' native route (as large as the largest linear's).
    pub expansion: u64,
}

/// The regions of one session's rows, each addressed for up to [`FlashRegions::capacity_rows`] rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashRegions {
    capacity_rows: u32,
    shape: StreamShape,
    sizes: ScratchSizes,
    /// The residual streams: `[rows, streams, hidden]`.
    pub state: DevicePtr,
    /// The output of the PLE, added into `state`: `[rows, streams, hidden]`.
    pub ple_output: DevicePtr,
    /// The embedding of the tokens before the streams repeat it, and the mix that feeds a block: `[rows, hidden]`.
    pub embedded: DevicePtr,
    pub mixed: DevicePtr,
    /// What a block wrote, before it is injected into the streams: `[rows, hidden]`.
    pub block_output: DevicePtr,
    /// The last row after the final mixer, which the output head reads: `[hidden]`.
    pub final_mixed: DevicePtr,
    /// The scratch of the mixes, the scratch of the block in flight, and the NVFP4 expansion scratch.
    pub hyper_scratch: DevicePtr,
    pub layer_scratch: DevicePtr,
    pub expansion: DevicePtr,
}

impl FlashRegions {
    /// The bytes of the regions for `capacity_rows` rows with the scratch of `sizes`.
    pub fn bytes(capacity_rows: u32, shape: StreamShape, sizes: ScratchSizes) -> u64 {
        Self::carve(DevicePtr::NULL, capacity_rows, shape, sizes).1
    }

    /// The regions laid out over `base`, which holds [`FlashRegions::bytes`] bytes.
    pub fn over(
        base: DevicePtr,
        capacity_rows: u32,
        shape: StreamShape,
        sizes: ScratchSizes,
    ) -> Result<Self, FlashError> {
        if capacity_rows == 0 || base.is_null() || !base.get().is_multiple_of(ALIGNMENT) {
            return Err(FlashError::refused(
                "regions",
                format!(
                    "{capacity_rows} rows over {:#x}: rows are positive and the base is a multiple of {ALIGNMENT}",
                    base.get()
                ),
            ));
        }
        Ok(Self::carve(base, capacity_rows, shape, sizes).0)
    }

    fn carve(base: DevicePtr, capacity_rows: u32, shape: StreamShape, sizes: ScratchSizes) -> (Self, u64) {
        let rows = u64::from(capacity_rows);
        let streams = rows * u64::from(shape.state_width()) * BF16;
        let single = rows * u64::from(shape.hidden) * BF16;
        let mut carver = Carver::new(base);
        let regions = Self {
            capacity_rows,
            shape,
            sizes,
            state: carver.take(streams),
            ple_output: carver.take(streams),
            embedded: carver.take(single),
            mixed: carver.take(single),
            block_output: carver.take(single),
            final_mixed: carver.take(u64::from(shape.hidden) * BF16),
            hyper_scratch: carver.take(sizes.hyper),
            layer_scratch: carver.take(sizes.layer),
            expansion: carver.take(sizes.expansion),
        };
        (regions, carver.bytes())
    }

    /// The expansion scratch region with its size.
    pub fn expansion_scratch(&self) -> Expansion {
        Expansion {
            address: self.expansion,
            bytes: self.sizes.expansion,
        }
    }

    /// The rows the regions are sized for.
    pub fn capacity_rows(&self) -> u32 {
        self.capacity_rows
    }

    /// The stream shape the regions are laid out for.
    pub fn shape(&self) -> StreamShape {
        self.shape
    }

    /// The sizes of the scratch regions.
    pub fn sizes(&self) -> ScratchSizes {
        self.sizes
    }

    /// Refuses regions of another stream shape than `shape`, or with less scratch than `needed` (what the stage of
    /// `stage` takes at the capacity rows).
    pub fn require(&self, stage: &'static str, shape: StreamShape, needed: ScratchSizes) -> Result<(), FlashError> {
        if self.shape != shape {
            return Err(FlashError::refused(
                stage,
                format!(
                    "the regions hold {} streams of {} values, the stage {} of {}",
                    self.shape.streams, self.shape.hidden, shape.streams, shape.hidden
                ),
            ));
        }
        for (name, held, wanted) in [
            ("hyper scratch", self.sizes.hyper, needed.hyper),
            ("layer scratch", self.sizes.layer, needed.layer),
            ("expansion scratch", self.sizes.expansion, needed.expansion),
        ] {
            if held < wanted {
                return Err(FlashError::refused(
                    stage,
                    format!(
                        "the regions hold {held} bytes of {name}, {wanted} are needed for {} rows",
                        self.capacity_rows
                    ),
                ));
            }
        }
        Ok(())
    }
}

/// Bytes of a BF16 `[rows, width]` buffer.
pub fn bf16_bytes(rows: u32, width: u32) -> u64 {
    u64::from(rows) * u64::from(width) * BF16
}

/// Bytes of an FP32 `[rows, width]` buffer.
pub fn f32_bytes(rows: u32, width: u32) -> u64 {
    u64::from(rows) * u64::from(width) * 4
}

#[cfg(test)]
#[path = "../../tests/unit/flash/buffers.rs"]
mod tests;
