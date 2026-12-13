//! The reference logits file of `llama-perplexity --kl-divergence-base`: its layout and parsing ([`format`]) and its
//! reading through `AsyncIo` ([`io`]).

mod format;
mod io;

pub use format::{FLOOR, HEADER_BYTES, KldError, MAGIC, Reference, Row, encode, encode_head};
pub use io::{ReadHandoff, RecordsHandoff, open_records};
