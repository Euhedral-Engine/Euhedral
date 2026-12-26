//! Hidden rows: a generation whose every row's post-final-norm hidden state is handed to a sink with the row's logits.
//!
//! The rows are the ones the draft layer reads to seed its catch-up: the engine's sequence already writes them for a
//! request that drafts, and a hidden request asks for the same write on every prompt chunk and decode row. After a
//! quantum retires its rows (and its logits row, when it has one) are copied to pinned memory on the owner's lane; once
//! the lane has reached the copy a task of the engine's pool calls the sink, and the next quantum, which would overwrite the
//! rows, is admitted after the copy. The tokens are selected by the host as for a sampled request and reported to the
//! request's listener as usual.

use std::collections::VecDeque;
use std::sync::Arc;

use euhedral_inference_cuda::PooledPinned;

use super::mailbox::Address;
use super::source::{Message, Owner};
use crate::frames::{Kind, Task, transition};

/// The most quanta whose rows wait in pinned memory for the sink: past it the request admits no quantum until the sink
/// has taken some, so a slow sink holds back the request instead of piling up pinned memory.
const MAX_QUEUED: usize = 2;

/// Receives the hidden rows of a generation. Every call runs as a frame on a worker of the engine's lattice, one at a
/// time and in order, before the generation's end is reported, and must not wait.
pub trait HiddenSink: Send {
    /// The rows of one quantum: `rows` rows from `first_position` on, each `hidden_size` BF16 values in little-endian
    /// bytes (the output of the final norm), back to back in `hidden`, and, when the quantum selected a token, the BF16
    /// logits row of its last row (`vocabulary` values). The bytes are valid for the call only.
    fn rows(&mut self, first_position: u64, rows: usize, hidden: &[u8], logits: Option<&[u8]>);
}

/// The rows of one quantum in pinned memory: the hidden rows, then the logits row when there is one.
pub(super) struct HiddenRows {
    pub(super) first_position: u64,
    pub(super) rows: usize,
    pub(super) hidden_bytes: usize,
    pub(super) logits_bytes: usize,
    pub(super) loan: PooledPinned,
}

/// What a hidden request keeps: the sink, which is out while a frame delivers to it, the rows waiting for it, and
/// whether the rows of a quantum are being copied.
pub(super) struct Hidden {
    sink: Option<Box<dyn HiddenSink>>,
    queue: VecDeque<HiddenRows>,
    pub(super) copying: bool,
    delivery_failed: bool,
}

impl Hidden {
    pub(super) fn new(sink: Box<dyn HiddenSink>) -> Hidden {
        Hidden {
            sink: Some(sink),
            queue: VecDeque::new(),
            copying: false,
            delivery_failed: false,
        }
    }

    /// Whether rows are still on their way to the sink: being copied, waiting, or being delivered.
    pub(super) fn busy(&self) -> bool {
        self.copying || !self.queue.is_empty() || (self.sink.is_none() && !self.delivery_failed)
    }

    /// Whether the sink has left a full queue of rows undelivered: the request offers no step until it drains.
    pub(super) fn behind(&self) -> bool {
        self.queue.len() >= MAX_QUEUED
    }

    /// Whether the sink is so far behind that no further rows are copied: the next quantum waits.
    pub(super) fn full(&self) -> bool {
        self.copying || self.queue.len() >= MAX_QUEUED
    }

    /// Takes in rows whose copy reached pinned memory.
    pub(super) fn arrived(&mut self, rows: HiddenRows) {
        self.copying = false;
        if self.delivery_failed {
            return;
        }
        self.queue.push_back(rows);
        assert!(
            self.queue.len() <= MAX_QUEUED,
            "{} rows wait for the sink, past the {MAX_QUEUED} the owner allows",
            self.queue.len()
        );
    }

    /// The sink came back from a delivery.
    pub(super) fn returned(&mut self, sink: Box<dyn HiddenSink>) {
        self.sink = Some(sink);
    }

    /// No further rows can be sent after delivery fails.
    pub(super) fn delivery_failed(&mut self) {
        self.delivery_failed = true;
        self.queue.clear();
    }

    /// The sink and the rows of the next delivery, when the sink is in and rows wait.
    pub(super) fn next_delivery(&mut self) -> Option<(Box<dyn HiddenSink>, HiddenRows)> {
        if self.queue.is_empty() {
            return None;
        }
        let sink = self.sink.take()?;
        let rows = self.queue.pop_front()?;
        Some((sink, rows))
    }
}

/// The frame that calls the sink and returns it only after delivery succeeds.
pub(super) fn delivery_frame(
    chain: usize,
    address: Arc<Address<Owner>>,
    sink: Box<dyn HiddenSink>,
    rows: HiddenRows,
) -> Task {
    deliver(
        chain,
        sink,
        move |sink| {
            let all = rows.loan.buffer().as_slice();
            let hidden = &all[..rows.hidden_bytes];
            let logits =
                (rows.logits_bytes > 0).then(|| &all[rows.hidden_bytes..rows.hidden_bytes + rows.logits_bytes]);
            sink.rows(rows.first_position, rows.rows, hidden, logits);
        },
        move |sink| address.post_from_frame(Message::HiddenDelivered(sink)),
    )
}

fn deliver(
    chain: usize,
    sink: Box<dyn HiddenSink>,
    rows: impl FnOnce(&mut dyn HiddenSink) + Send + 'static,
    post: impl FnOnce(Option<Box<dyn HiddenSink>>) + Send + 'static,
) -> Task {
    transition(
        Kind::Hidden,
        chain,
        sink,
        move |sink| rows(sink.as_mut()),
        move |sink, delivered| {
            if delivered.is_some() {
                post(Some(sink));
            } else {
                post(None);
                drop(sink);
            }
        },
    )
}

#[cfg(test)]
#[path = "../../tests/unit/generation/hidden.rs"]
mod tests;
