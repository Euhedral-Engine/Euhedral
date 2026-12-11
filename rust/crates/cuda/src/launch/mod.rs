//! Kernel launches as data: the catalog of every kernel the Rust engine launches, and the families that plan them.

pub mod attention;
pub mod catalog;
pub mod dflash;
pub mod elementwise;
pub mod embedding;
pub mod gdn;
pub mod load;
pub mod nvfp4;
pub mod ops;
pub mod q3;
pub mod queue;
pub mod table;
