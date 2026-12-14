//! The host-side building blocks the engine, quantization and server crates share.
//!
//! Layered bottom to top, each layer using only the ones below it:
//! - bottom: [`Handoff`] (a value from any holder of the sending end to one thread outside the lattice), [`config`]
//!   (the lattice configuration from the settings), [`raw_file`] and [`java_random`] (seeded generators that give the
//!   draws of `java.util.Random` and `java.util.SplittableRandom`);
//! - frames: [`OnceFrame`], a closure that is called exactly once whether or not it runs;
//! - top: [`HostRuntime`], a lattice with its asynchronous I/O and a pool of [`OnceFrame`]s, started and closed together.

#![cfg_attr(not(test), warn(unreachable_pub))]

mod admission;
mod closing;
mod config;
mod file;
mod handoff;
mod host;
pub mod java_random;
mod once;
#[cfg(feature = "test-util")]
pub mod testing;

pub use config::{fragment_config, lattice_config};
pub use file::raw_file;
pub use handoff::{Handoff, TimedOut};
pub use host::{Admission, HostRuntime, StartError};
pub use once::OnceFrame;
