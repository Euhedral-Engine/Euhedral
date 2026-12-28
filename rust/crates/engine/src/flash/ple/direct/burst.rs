//! Refill wide resident file reads in fixed credit groups.
use std::iter::Enumerate;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::vec::IntoIter;

use euhedral_data_structures::sync::ClaimCell;
#[cfg(test)]
use euhedral_io::IoMemory;
use euhedral_io::{Continuation, IoDoneOwned};

use super::{Finish, GatherLoan, Group, Publish, ReadCancel, Slot, WIDTH, complete_slot, validate_map};
use crate::frames::{Kind, transition};
#[cfg(test)]
use crate::generation::CancelHandle;

const WINDOW: usize = 32;
const BURST: usize = 16;

struct Arrival<L: GatherLoan> {
    group: Arc<Group<L>>,
    output: usize,
    pump: Arc<Pump<L>>,
    settled: bool,
}
impl<L: GatherLoan> Drop for Arrival<L> {
    fn drop(&mut self) {
        if !self.settled {
            // A refusal can drop its callback before returning the more specific error to the issuer.
            self.group.discarded.store(true, Ordering::Release);
        }
        self.pump.outstanding.fetch_sub(1, Ordering::AcqRel);
        self.group.retire(1);
        self.pump.grant(1);
    }
}

fn complete<L: GatherLoan>(mut arrival: Arrival<L>, done: IoDoneOwned<Slot<L>>) -> impl FnOnce(Option<()>) + Send {
    let status = complete_slot(arrival.output, arrival.group.identity, done);
    move |ran| {
        match ran {
            Some(()) => {
                if let Err(why) = status {
                    arrival.group.fail(arrival.output, why)
                }
            }
            _ => arrival.group.fail(arrival.output, "read frame was discarded".into()),
        }
        arrival.settled = true;
        drop(arrival);
    }
}

/// Issues the first window, then refills when a whole group of credits has returned.
#[allow(clippy::too_many_arguments, reason = "one bounded gather plan and its I/O callbacks")]
pub(in crate::flash::ple) fn split<L: GatherLoan>(
    mut loan: L,
    places: Vec<(usize, u64)>,
    first: Vec<usize>,
    outputs: Vec<usize>,
    cancel: impl Into<ReadCancel>,
    issue: impl FnMut(usize, u64, Slot<L>, Continuation<IoDoneOwned<Slot<L>>>) -> Result<(), String> + Send + 'static,
    publish: Publish<L>,
) -> Result<(), String> {
    let reads = places.len();
    validate_map(reads, loan.len(), &first, &outputs)?;
    let base = NonNull::new(loan.as_mut_ptr()).ok_or("null loan")?;
    let owner = Arc::new(loan);
    let group = Arc::new(Group {
        identity: Arc::as_ptr(&owner) as usize,
        left: AtomicUsize::new(reads + 1),
        failure: OnceLock::new(),
        discarded: AtomicBool::new(false),
        finish: ClaimCell::new(None),
        cancel: cancel.into(),
    });

    let cursor = Cursor {
        base,
        positions: places.into_iter().enumerate(),
        finish: Finish {
            owner,
            first,
            outputs,
            publish,
        },
        issue: Box::new(issue),
    };
    let pump = Arc::new(Pump {
        group,
        cursor: ClaimCell::new(Some(cursor)),
        credits: AtomicUsize::new(0),
        outstanding: AtomicUsize::new(0),
    });
    pump.grant(WINDOW);
    Ok(())
}
type Issue<L> = Box<dyn FnMut(usize, u64, Slot<L>, Continuation<IoDoneOwned<Slot<L>>>) -> Result<(), String> + Send>;
struct Cursor<L> {
    base: NonNull<u8>,
    positions: Enumerate<IntoIter<(usize, u64)>>,
    finish: Finish<L>,
    issue: Issue<L>,
}
// SAFETY: Loan behind finish.owner remains stationary. Only the elected issuer advances checked, disjoint pointers.
unsafe impl<L: GatherLoan> Send for Cursor<L> {}
struct Pump<L> {
    group: Arc<Group<L>>,
    cursor: ClaimCell<Option<Cursor<L>>>,
    credits: AtomicUsize,
    outstanding: AtomicUsize,
}
impl<L: GatherLoan> Pump<L> {
    fn grant(self: &Arc<Self>, mut count: usize) {
        // One issuer wins the crossing of the refill threshold. Leave a partial credit group pending.
        // Active issuance retains at least that threshold until it has released its claim.
        let prior = self.credits.fetch_add(count, Ordering::AcqRel);
        if prior >= BURST || prior + count < BURST {
            return;
        }
        count = (prior + count) & !(BURST - 1);
        loop {
            self.issue(count);
            let old = self.credits.fetch_sub(count, Ordering::AcqRel);
            assert!(old >= count);
            count = (old - count) & !(BURST - 1);
            if count == 0 {
                return;
            }
        }
    }
    #[allow(
        clippy::expect_used,
        reason = "only the elected issuer can claim the cursor and transfer its starter hold"
    )]
    fn issue(self: &Arc<Self>, mut count: usize) {
        let mut claim = self.cursor.try_claim().expect("single issuer");
        let Some(cursor) = claim.as_mut() else { return };
        let group = &self.group;
        while count > 0
            && !group.cancel.is_cancelled()
            && !group.discarded.load(Ordering::Acquire)
            && group.failure.get().is_none()
        {
            let Some((index, (shard, offset))) = cursor.positions.next() else {
                break;
            };
            count -= 1;
            let output = cursor.finish.first.get(index).copied().unwrap_or(index);
            assert!(self.outstanding.fetch_add(1, Ordering::AcqRel) < WINDOW);
            let arrival = Arrival {
                group: Arc::clone(group),
                pump: Arc::clone(self),
                output,
                settled: false,
            };
            let slot = Slot {
                owner: Arc::clone(&cursor.finish.owner),
                // SAFETY: output was checked against the extent before constructing this cursor.
                pointer: unsafe { cursor.base.add(output * WIDTH) },
                output,
            };
            let then: Continuation<IoDoneOwned<Slot<L>>> = Box::new(move |done| {
                let settle = complete(arrival, done);
                transition(Kind::NgramRead, output, (), |_| (), move |_, ran| settle(ran)).into_box()
            });
            if let Err(why) = (cursor.issue)(shard, offset, slot, then) {
                group.fail(output, why);
            }
        }
        if cursor.positions.len() != 0
            && !group.cancel.is_cancelled()
            && !group.discarded.load(Ordering::Acquire)
            && group.failure.get().is_none()
        {
            return;
        }
        let Cursor { finish, positions, .. } = claim.take().expect("issuer still owns the cursor");
        drop(claim);
        let remaining = positions.len();
        drop(positions);
        *group.finish.try_claim().expect("starter still holds completion") = Some(finish);
        group.retire(remaining + 1);
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/flash/ple/burst.rs"]
mod tests;
