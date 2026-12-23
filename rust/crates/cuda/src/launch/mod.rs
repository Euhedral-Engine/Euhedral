//! Kernel launches as data: the catalog of every kernel the Rust engine launches, and the families that plan them.

pub mod attention;
pub mod catalog;
pub mod dflash;
pub mod elementwise;
pub mod embedding;
pub mod flash_kernels;
pub mod flash_ops;
pub mod gdn;
pub mod images;
pub mod load;
pub mod moe_ops;
pub mod nvfp4;
pub mod ops;
pub mod q3;
pub mod qsa_ops;
pub mod queue;
pub mod table;
