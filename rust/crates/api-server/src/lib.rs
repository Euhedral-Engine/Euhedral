//! The HTTP server of the API on RustEE's `euhedral-net`: it routes a request, answers the routes that need no
//! generation (health and the model lists), answers every failure with the JSON error of the surface the request
//! addressed, and hands the generating routes to a [`Backend`].
//!
//! Nothing here owns a thread or waits: the server is frames on the caller's lattice, and the backend's work is
//! reported through continuations and listeners.

#![cfg_attr(not(test), warn(unreachable_pub))]

pub mod admission;
pub mod answer;
pub mod backend;
pub mod endpoint;
pub mod engine_backend;
mod frames;
pub mod health;
pub mod http_reply;
pub mod limits;
pub mod metrics;
pub mod models;
pub mod planning;
pub mod refusals;
pub mod report;
pub mod router;
#[cfg(any(test, feature = "test-support"))]
pub mod scripted;
mod server;
#[cfg(any(test, feature = "test-support"))]
pub mod signal;
pub mod timers;

pub use admission::{Admission, Counts, Entry, Handle, Interruption, Slot};
pub use answer::Answerer;
pub use backend::{
    Backend, BackendError, DecodedText, EncodedPrompt, Generation, GenerationConfig, GenerationResult, Next,
    OutputSpec, TextListener,
};
pub use endpoint::Endpoint;
pub use engine_backend::{Codec, Engine, EngineBackend, EngineHost, EngineStarting, StartError, TextStream};
pub use limits::{Limits, MIN_STREAM_TX_BYTES};
pub use planning::{DefaultsError, Extras, Outcome, Planned, Planner, Publisher, RequestDefaults};
pub use report::{EngineReport, PrefixCacheReport};
pub use server::{ApiConfig, ApiServer, start, start_on};
pub use timers::Timers;
