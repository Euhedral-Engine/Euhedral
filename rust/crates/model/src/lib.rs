//! The model the engine runs and the memory it plans, described without running anything: the kernel dispatch
//! settings, the model's dimensions and tensor identities, the linear formats and the Flash-Next operation list,
//! host sampling, and the residency arithmetic.
//!
//! Modules are layered. Bottom and frames use only the layers below them; top modules use the layers below and
//! each other in one direction ([`residency::planner`] uses [`inventory`]; [`residency::flash`] uses the planner;
//! [`residency::accounting`] uses both):
//! - bottom: [`error`], [`kernels`], [`config`], [`dflash2`], [`flash_config`], [`weights`], [`sampling`],
//!   [`workspace_layout`], [`residency::budget`], [`residency::layout`], [`residency::nvfp4_layout`],
//!   [`residency::scratch`], [`residency::placement`], [`residency::consumers`], [`residency::footprint`],
//!   [`residency::offload`], [`residency::p2e2`], [`flash::buffers`], [`flash::qsa_sizing`];
//! - frames (they queue launches or hold device memory): [`formats`], [`workspace`], [`state`], [`flash::sequence`],
//!   [`flash::chunk`], [`flash::gdn_state`], [`flash::qsa_state`], [`flash::seq_state`];
//! - top (what owns the plan): [`inventory`], [`residency::planner`], [`residency::flash`],
//!   [`residency::accounting`].
//!
//! Nothing here opens a device or a thread. Whatever launches or allocates goes through the library or the
//! [`KernelOps`] the caller supplies; the one read of the machine is [`residency::budget::HostBudget::probe`].
//!
//! [`KernelOps`]: euhedral_inference_cuda::KernelOps

#![cfg_attr(not(test), warn(unreachable_pub))]

pub mod config;
pub mod dflash2;
pub mod error;
pub mod flash;
pub mod flash_config;
pub mod formats;
pub mod inventory;
pub mod kernels;
pub mod residency;
pub mod sampling;
pub mod state;
pub mod weights;
pub mod workspace;
pub mod workspace_layout;
