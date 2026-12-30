//! A one-shot notification for an accepted graph whose PLE parts have all published.

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering};

use euhedral_inference_runtime::Handoff;

use super::PARTS;
use crate::flash::release_handoff::AcceptedStart;
use crate::generation::CancelHandle;

const PART_MASK: u16 = (1 << PARTS) - 1;
const CONTEXT: u16 = 1 << PARTS;
const ARMED: u16 = CONTEXT << 1;
const READY: u16 = PART_MASK | CONTEXT | ARMED;

type Notify = Box<dyn FnOnce([i32; 2]) + Send>;

#[derive(Debug)]
pub(in crate::flash) struct Publication {
    state: AtomicU16,
    context: AtomicU64,
    claimed: AtomicBool,
    notify: Handoff<Notify>,
}

impl Default for Publication {
    fn default() -> Self {
        Self {
            state: AtomicU16::new(0),
            context: AtomicU64::new(0),
            claimed: AtomicBool::new(false),
            notify: Handoff::empty(),
        }
    }
}

impl Publication {
    pub(in crate::flash) fn arm(&self, accepted: AcceptedStart, cancel: CancelHandle, notify: Notify) {
        accepted.arm(move || {
            if self.claimed.swap(true, Ordering::AcqRel) {
                return;
            }
            self.notify.send(Box::new(move |context| {
                if !cancel.is_cancelled() {
                    notify(context);
                }
            }));
            self.publish(ARMED);
        });
    }

    pub(super) fn part_published(&self, part: usize, context: Option<[i32; 2]>) {
        let mut edge = 1 << part;
        if let Some([first, second]) = context {
            // Every part belongs to the same immutable row context.
            self.context.store(
                (u64::from(first as u32) << 32) | u64::from(second as u32),
                Ordering::Relaxed,
            );
            edge |= CONTEXT;
        }
        self.publish(edge);
    }

    fn publish(&self, edge: u16) {
        let state = self.state.fetch_or(edge, Ordering::AcqRel) | edge;
        if state == READY
            && let Some(notify) = self.notify.take()
        {
            let context = self.context.load(Ordering::Relaxed);
            notify([(context >> 32) as i32, context as i32]);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/flash/ple/publication.rs"]
mod tests;
