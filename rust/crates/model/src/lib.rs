//! The model the engine runs and the memory it plans, described without running anything: the kernel dispatch
//! settings, the model's dimensions and tensor identities, the linear formats and the Flash-Next operation list,
//! host sampling, and the residency arithmetic.
//!
//! Modules are layered, each using only the ones below it:
//! - bottom: [`error`], [`kernels`], [`config`], [`dflash2`], [`flash_config`], [`weights`], [`sampling`],
//!   [`residency::budget`], [`residency::layout`], [`residency::nvfp4_layout`], [`residency::scratch`],
//!   [`flash::buffers`], [`flash::qsa_sizing`];
//! - frames (they queue launches): [`formats`], [`flash::sequence`];
//! - top (what owns the plan): [`inventory`].
//!
//! Nothing here opens a device or a thread. Whatever launches goes through a [`KernelOps`] the caller supplies; the
//! one read of the machine is [`residency::budget::HostBudget::probe`].
//!
//! [`KernelOps`]: euhedral_inference_cuda::KernelOps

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
pub mod weights;
