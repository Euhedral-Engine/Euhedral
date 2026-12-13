//! The memory arithmetic of the plan: the host budget, the layout and scratch sizes of the linear routes, the page and
//! state sizes of a sequence, where each object is held, and the plans of the dense and the Flash-Next model.
//!
//! Modules are layered; the top ones also use each other in one direction ([`flash`] uses [`planner`]; [`accounting`]
//! uses both):
//! - bottom: [`budget`], [`layout`], [`nvfp4_layout`], [`scratch`], [`placement`], [`consumers`], [`p2e2`],
//!   [`footprint`] (sizes for a model), [`offload`] (which objects leave the device, with `flash::selection`);
//! - top: [`planner`] (the dense model's plan), [`flash`] (the Flash-Next model's), [`accounting`] (the memory
//!   planner's account of either).

pub mod accounting;
pub mod budget;
pub mod consumers;
pub mod flash;
pub mod footprint;
pub mod layout;
pub mod nvfp4_layout;
pub mod offload;
pub mod p2e2;
pub mod placement;
pub mod planner;
pub mod scratch;
