//! An in-flight row owns a disjoint part of the final output loan.
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use euhedral_data_structures::sync::ClaimCell;
#[cfg(any(not(target_os = "linux"), test))]
use euhedral_io::Continuation;
use euhedral_io::{IoDoneOwned, IoMemory};

use super::PARTS;
#[cfg(any(not(target_os = "linux"), test))]
use crate::frames::{Kind, transition};
use crate::generation::CancelHandle;

#[cfg(target_os = "linux")]
pub(super) mod burst;

// One FP8 record per head. A wider planner bucket must qualify separately.
pub(super) const WIDTH: usize = 128;
const HEADS: usize = 16;
const MAX_ROWS: usize = 7_936;
const MAX_RECORDS: usize = MAX_ROWS * HEADS / PARTS;

pub(super) fn fits(rows: usize, records: usize) -> bool {
    rows <= MAX_ROWS && records == rows * HEADS
}

/// A gather may be canceled by either its request or its speculative offer.
#[derive(Clone)]
pub(super) struct ReadCancel {
    request: CancelHandle,
    offer: Option<CancelHandle>,
}

impl From<CancelHandle> for ReadCancel {
    fn from(request: CancelHandle) -> Self {
        Self { request, offer: None }
    }
}

impl ReadCancel {
    pub(super) fn prepared(request: CancelHandle, offer: CancelHandle) -> Self {
        Self {
            request,
            offer: Some(offer),
        }
    }

    fn is_cancelled(&self) -> bool {
        self.request.is_cancelled() || self.offer.as_ref().is_some_and(CancelHandle::is_cancelled)
    }
}

/// A split loan can prevent further work if an accepted slot is never returned.
pub(super) trait GatherLoan: IoMemory + Sync {
    fn quarantine(&self);
}

impl GatherLoan for euhedral_inference_cuda::PooledPinned {
    fn quarantine(&self) {}
}

#[cfg(test)]
impl GatherLoan for Vec<u8> {
    fn quarantine(&self) {}
}

pub(super) type Publish<L> = Box<dyn FnOnce(Result<L, String>) + Send>;

/// Created only by the single ordered issuer. No view into the allocation is
/// exposed while the kernel owns any range.
pub(super) struct Slot<L> {
    owner: Arc<L>,
    pointer: NonNull<u8>,
    output: usize,
}

// SAFETY: the loan owns initialized, stationary host bytes and may be sent
// between threads. The pointer addresses one checked, exclusive row.
unsafe impl<L: IoMemory + Sync> Send for Slot<L> {}
// SAFETY: split validates every first output before issuing any operation.
// There is exactly one Slot per first output. The loan stays live via the
// slot's Arc even if the transport forgets the slot on a broken ring.
// No CPU access is made until the entire loan can be recovered exclusively.
unsafe impl<L: IoMemory + Sync> IoMemory for Slot<L> {
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.pointer.as_ptr()
    }
    fn len(&self) -> usize {
        WIDTH
    }
}

struct Finish<L> {
    owner: Arc<L>,
    first: Vec<usize>,
    outputs: Vec<usize>,
    publish: Publish<L>,
}
struct Group<L> {
    identity: usize,
    left: AtomicUsize,
    failure: OnceLock<String>,
    discarded: AtomicBool,
    finish: ClaimCell<Option<Finish<L>>>,
    cancel: ReadCancel,
}
#[cfg(any(not(target_os = "linux"), test))]
struct Arrival<L: GatherLoan> {
    group: Arc<Group<L>>,
    output: usize,
    settled: bool,
}
#[cfg(any(not(target_os = "linux"), test))]
impl<L: GatherLoan> Drop for Arrival<L> {
    fn drop(&mut self) {
        if !self.settled {
            // A refusal can drop its callback before returning the more specific error to the issuer.
            self.group.discarded.store(true, Ordering::Release);
        }
        self.group.retire(1);
    }
}

impl<L: GatherLoan> Group<L> {
    fn fail(&self, index: usize, why: String) {
        let _ = self.failure.set(format!("row {index}: {why}"));
    }
    // Each writer releases its result. The last release acquires all earlier writes before publication.
    #[allow(
        clippy::expect_used,
        reason = "only the last arrival can take the installed publisher"
    )]
    fn retire(&self, count: usize) {
        if self.left.fetch_sub(count, Ordering::AcqRel) != count {
            return;
        }
        let mut claim = self
            .finish
            .try_claim()
            .expect("only the final arrival claims completion");
        let Finish {
            owner,
            first,
            outputs,
            publish,
        } = claim.take().expect("one completion per part");
        drop(claim);
        if Arc::strong_count(&owner) != 1 {
            owner.quarantine();
        }
        let joined = (|| {
            if let Some(why) = self.failure.get() {
                return Err(why.clone());
            }
            if self.discarded.load(Ordering::Acquire) {
                return Err("unrun n-gram read or frame".into());
            }
            if self.cancel.is_cancelled() {
                return Err("canceled before join".into());
            }
            let mut loan = Arc::try_unwrap(owner).map_err(|_| String::from("unreturned or leaked read slot"))?;
            let base = loan.as_mut_ptr();
            for (output, &read) in outputs.iter().enumerate() {
                let from = first[read];
                if from == output {
                    continue;
                }
                // SAFETY: the only loan is back, and split checked that from
                // is a distinct earlier full row and never itself a duplicate.
                unsafe { ptr::copy_nonoverlapping(base.add(from * WIDTH), base.add(output * WIDTH), WIDTH) }
            }
            if self.cancel.is_cancelled() {
                return Err("canceled before publication".into());
            }
            Ok(loan)
        })();
        publish(joined);
    }
}

/// Validate completion and release the slot before reporting a settled arrival.
fn complete_slot<L: IoMemory + Sync>(output: usize, identity: usize, done: IoDoneOwned<Slot<L>>) -> Result<(), String> {
    let IoDoneOwned { buf, result, filled } = done;
    let status = match (&buf, result) {
        (Some(slot), Ok(WIDTH))
            if filled == WIDTH && slot.output == output && Arc::as_ptr(&slot.owner) as usize == identity =>
        {
            Ok(())
        }
        (_, Err(e)) => Err(e.to_string()),
        _ => Err("short, absent, or foreign row".into()),
    };
    drop(buf);
    status
}

#[cfg(any(not(target_os = "linux"), test))]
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

fn validate_map(reads: usize, bytes: usize, first: &[usize], outputs: &[usize]) -> Result<(), String> {
    let n = if outputs.is_empty() { reads } else { outputs.len() };
    if n == 0
        || n > MAX_RECORDS
        || bytes != n * WIDTH
        || reads == 0
        || reads > n
        || (outputs.is_empty() && !first.is_empty())
        || (!outputs.is_empty() && first.len() != reads)
        || first.windows(2).any(|v| v[0] >= v[1])
        || first.iter().enumerate().any(|(i, &slot)| outputs.get(slot) != Some(&i))
        || outputs
            .iter()
            .enumerate()
            .any(|(i, &r)| first.get(r).is_none_or(|&f| f > i))
    {
        return Err("invalid first-output map or loan length".into());
    }
    Ok(())
}

#[cfg(any(not(target_os = "linux"), test))]
/// Each physical read owns its first output slot. Only the last arrival can copy duplicates and return the loan.
/// An empty pair of maps is the identity plan. Otherwise verify the whole map before exposing a single pointer.
#[allow(
    clippy::expect_used,
    reason = "the issuer holds the last arrival until it installs the plan"
)]
pub(super) fn split<L: GatherLoan>(
    mut loan: L,
    places: Vec<(usize, u64)>,
    first: Vec<usize>,
    outputs: Vec<usize>,
    cancel: impl Into<ReadCancel>,
    mut issue: impl FnMut(usize, u64, Slot<L>, Continuation<IoDoneOwned<Slot<L>>>) -> Result<(), String>,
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
    let mut unissued = reads;
    for (index, (shard, offset)) in places.into_iter().enumerate() {
        if group.cancel.is_cancelled() || group.failure.get().is_some() || group.discarded.load(Ordering::Acquire) {
            break;
        }
        unissued -= 1;
        let output = first.get(index).copied().unwrap_or(index);
        let arrival = Arrival {
            group: Arc::clone(&group),
            output,
            settled: false,
        };
        let slot = Slot {
            owner: Arc::clone(&owner),
            // SAFETY: output is below the bounded record count. IoMemory preserves the allocation across moves.
            pointer: unsafe { base.add(output * WIDTH) },
            output,
        };
        let then: Continuation<IoDoneOwned<Slot<L>>> = Box::new(move |done| {
            let settle = complete(arrival, done);
            transition(Kind::NgramRead, output, (), |_| (), move |_, ran| settle(ran)).into_box()
        });
        if let Err(why) = issue(shard, offset, slot, then) {
            group.fail(output, why)
        }
    }
    // The starter hold covers synchronous callbacks and refused submissions.
    *group.finish.try_claim().expect("only the starter holds the plan") = Some(Finish {
        owner,
        first,
        outputs,
        publish,
    });
    group.retire(unissued + 1);
    Ok(())
}

#[cfg(test)]
#[path = "../../../tests/unit/flash/ple/direct.rs"]
mod tests;
