//! The Qwen3.8 engine on RustEE: the runtime, the residency planner, the weight loader, the workspace and the
//! sequence state.

#![cfg_attr(not(test), warn(unreachable_pub))]

pub mod composite;
mod context;
pub mod error;
pub mod flash;
mod frames;
pub mod generation;
pub mod pass_assembler;
pub mod plan;
pub mod prefix;
pub mod quantum;
pub mod residency;
pub mod runtime;
pub mod stages;
mod startup;
pub mod state;
pub mod summary;
mod tasks;
mod warmup;

pub use composite::{Composite, Replacement};
pub use euhedral_inference_cuda::launch::images::KernelImages;
pub use runtime::{Closing, Ended, EngineRuntime, ReadyHandoff, RuntimeOwner, StartupReport, Teardown};
pub use warmup::Warmed;
