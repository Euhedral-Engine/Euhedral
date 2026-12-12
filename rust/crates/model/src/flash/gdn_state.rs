//! What the Flash-Next GDN block reads of a sequence's state.

use euhedral_inference_cuda::DevicePtr;

/// A sequence's Flash-Next GDN state: the last `taps - 1` qkv rows and the recurrent matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlashGdnState {
    pub conv_history: DevicePtr,
    pub recurrent: DevicePtr,
}
