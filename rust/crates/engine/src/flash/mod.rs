//! The dense part of a Flash-Next layer on the device: the hyper-connection mix and inject around each block, the GDN
//! block with the Flash-Next convolution, the embedding over the residual streams, and the per-layer n-gram embedding
//! with its host roots.
//!
//! [`ops`] holds the launches of the Flash-Next kernel table, one function per entry with the kernel's grid, block and
//! argument order; [`hyper`], [`gdn`], [`embed`] and [`ple`] are the stages; [`plan`] lays them out as the nodes and edges of one
//! layer. The stages run on the [`crate::flash::quantum::FlashQuantum`] and its lanes: they read its rows and tokens and hold
//! the device addresses of their own weights, scratch and state ([`buffers`]), which a session supplies.

/// Makes `$stage` a `Stage<FlashQuantum>` that runs eagerly, as the dense stages do.
macro_rules! eager {
    ($($stage:ty),+ $(,)?) => {$(
        impl euhedral_graph::Stage<crate::flash::quantum::FlashQuantum> for $stage {
            fn run(
                &self,
                quantum: &crate::flash::quantum::FlashQuantum,
                cx: &euhedral_graph::StageCx<'_>,
            ) -> Result<euhedral_graph::Submitted, euhedral_graph::StageError> {
                crate::stages::run_eager(self, quantum, cx)
            }
        }
    )+};
}

pub mod assembly;
pub mod block;
pub mod chunks;
mod compact_boot;
mod compact_route;
pub mod device;
pub mod draft;
pub mod embed;
pub mod engine;
pub mod gdn;
pub mod generate;
pub mod head;
mod head_sidecar;
pub mod hyper;
pub mod load;
pub mod moe;
pub mod plan;
pub mod ple;
pub mod prefix;
mod prefix_geometry;
pub mod qsa;
pub mod quantum;
mod release_handoff;
mod replay;
pub mod serve;
pub mod start;
pub mod startup;
pub mod static_bank;
pub mod step;

pub use euhedral_inference_cuda::flash_error::FlashError;
pub use euhedral_inference_cuda::launch::flash_kernels as kernels;
pub use euhedral_inference_cuda::launch::flash_ops as ops;
