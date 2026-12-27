//! The cache's owner as a source of the lattice.
//!
//! Whatever changes the owner's bookkeeping is a [`Message`] posted to its [`Inbox`], from any thread: a lease dropped,
//! a read ended, a copy submitted or retired, a request. Posting offers the message to a lock-free queue and sets a
//! flag, and returns: nothing runs on the posting thread, so a lease dropped while a panic unwinds, or a driver
//! callback, only enqueues.
//!
//! The records are applied by a worker. The owner is a one-partition [`WorkPool`] attached to the lattice, whose
//! readiness check is the gate of its one kind of frame, the *turn frame*: a worker's request of the pool's source asks
//! the check, which emits a turn frame while a record waits and no turn frame is out, and a worker runs the frame like
//! any other. While one is out the check emits no second, so no two turns run at once. The frame applies the records in
//! the order they were posted, with the claim of the owner's state, then lets the claim go and tells the listeners of
//! the outcomes the records led to. The check applies nothing and tells nobody: applying records and running a listener
//! is a frame's work (a worker can only measure it when the frame runs through its executor). Once a close has ended
//! with nothing in flight, the owner is complete: its pool ends gracefully, and a fetch finds it complete and is refused
//! at once, on the calling thread.
//!
//! **Why no record is stranded.** A poster offers, then sets the flag; the turn clears the flag (one swap), then drains
//! the queue. A record whose offer finished before the clear is drained by the turn; one whose offer finishes after it
//! sets the flag after it, so the next request of the source finds the flag set and emits the next frame. Workers visit
//! a source on every cycle and park only for microseconds, so a record posted by a thread outside the lattice is applied
//! at the next visit.
//!
//! **A panic does not escape.** A record's application is caught by the owner (which poisons itself, see
//! [`Owner::turn`]); a listener's panic is caught and logged here, and the listeners after it are still told.

use std::fmt::{self, Formatter};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering, fence};
use std::sync::{Arc, OnceLock, Weak};
use std::time::Instant;

use euhedral_core::frames::{Frame, FrameBox, FrameError, FrameHeader, TypedFrame};
use euhedral_core::generics::SourceCell;
use euhedral_core::impls::FrameFactory;
use euhedral_data_structures::queues::{Multi, Producer};
use euhedral_graph::{Clock, Deferrable, Wait, WorkPool, WorkPoolSpec};

use super::owner::{Listener, Message, Owner, Reply};

/// Where messages for the owner are posted: the producing end of its record queue and the flag that says one waits.
pub(crate) struct Inbox {
    records: Producer<Message, Multi>,
    /// Set after every offer, cleared by a turn before it drains the queue.
    pending: AtomicBool,
}

impl Inbox {
    pub(super) fn new(records: Producer<Message, Multi>) -> Inbox {
        Inbox {
            records,
            pending: AtomicBool::new(false),
        }
    }

    /// Posts `message` for the owner and returns: it is applied by the next turn.
    pub(crate) fn post(&self, message: Message) {
        if !self.offer(message) {
            log::error!("the expert cache owner's inbox refused a record");
        }
    }

    fn offer(&self, message: Message) -> bool {
        if self.records.offer(message).is_err() {
            return false;
        }
        // The offer is published before the flag is set: see the module documentation.
        self.pending.store(true, Ordering::SeqCst);
        true
    }

    fn waits(&self) -> bool {
        self.pending.load(Ordering::SeqCst)
    }
}

/// The frame of the owner's pool: its `execute` is the owner's turn.
pub(crate) struct TurnFrame {
    source: Weak<OwnerSource>,
}

impl Frame for TurnFrame {
    fn execute(&mut self, _header: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(source) = self.source.upgrade() {
            source.run_turn();
        }
        Ok(())
    }
}

impl Deferrable for TurnFrame {
    fn wait(&self) -> Option<Wait> {
        None
    }

    fn is_ready(&self, _now: Instant) -> bool {
        true
    }
}

/// The spec of the owner's pool: the owner fills in its readiness check.
pub(crate) type TurnSpec = WorkPoolSpec<Weak<OwnerSource>, TurnFrame>;

/// The owner's pool.
pub(crate) type TurnPool = WorkPool<Weak<OwnerSource>, TurnFrame>;

/// The owner of the expert cache's bookkeeping, and the pool that runs its turns.
pub(crate) struct OwnerSource {
    inbox: Arc<Inbox>,
    /// The owner: only a turn frame enters it.
    state: SourceCell<Owner>,
    /// Set when the owner is told to close and nothing is in flight: it applies no more records than the ones posted
    /// before it was set.
    shut: AtomicBool,
    /// Set while a turn frame is out: emitted and not yet run to its end.
    scheduled: AtomicBool,
    pool: OnceLock<TurnPool>,
}

impl fmt::Debug for OwnerSource {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("OwnerSource").finish_non_exhaustive()
    }
}

impl OwnerSource {
    /// The owner over `owner`, served by the pool `build` makes of the spec it is given (a pool attached to the lattice,
    /// or one a test drives). Hands back what `build` refuses with.
    pub(super) fn new(
        inbox: Arc<Inbox>,
        owner: Owner,
        build: impl FnOnce(TurnSpec) -> Result<TurnPool, String>,
    ) -> Result<Arc<OwnerSource>, String> {
        let source = Arc::new(OwnerSource {
            inbox,
            state: SourceCell::new(owner),
            shut: AtomicBool::new(false),
            scheduled: AtomicBool::new(false),
            pool: OnceLock::new(),
        });
        let gate = Arc::downgrade(&source);
        let spec = WorkPoolSpec::new(1, 1, Clock::wall(), |_recycler| {
            FrameFactory::new(
                |id, source| {
                    // Unordered: the turn may run on any worker.
                    let mut header = FrameHeader::new(id);
                    header.randomize_hash(0);
                    TypedFrame::new(header, TurnFrame { source })
                },
                |source, frame| frame.source = source,
            )
        })
        .with_readiness(move |_partition, _limit, emit| {
            if let Some(source) = gate.upgrade() {
                source.emit_turn(&gate, emit);
            }
        });
        let pool = build(spec)?;
        if source.pool.set(pool).is_err() {
            return Err("the owner's pool was set twice".to_owned());
        }
        Ok(source)
    }

    /// Posts `message` for the owner.
    pub(crate) fn post(&self, message: Message) {
        self.inbox.post(message);
    }

    pub(super) fn offer_close(&self, message: Message) -> bool {
        self.inbox.offer(message)
    }

    /// A reply for `listener` that posts here if it is dropped untold.
    pub(super) fn reply(&self, listener: Listener) -> Reply {
        Reply::new(listener, Arc::downgrade(&self.inbox))
    }

    /// The readiness check: emits the turn frame when a record waits, the owner is open and no turn frame is out.
    fn emit_turn(&self, me: &Weak<OwnerSource>, emit: &mut dyn FnMut(FrameBox)) {
        if !self.inbox.waits() || self.shut.load(Ordering::SeqCst) {
            return;
        }
        let Some(pool) = self.pool.get() else {
            return;
        };
        if self.scheduled.swap(true, Ordering::SeqCst) {
            return;
        }
        emit(pool.take_frame(me.clone()).into_box());
    }

    /// The turn: applies the records posted, then tells the outcomes they led to. Runs in the turn frame.
    fn run_turn(&self) {
        let Some(mut owner) = self.state.try_enter() else {
            // Another turn holds the state (a caller driving by hand): it was posted for, and looks again.
            self.inbox.pending.store(true, Ordering::SeqCst);
            self.scheduled.store(false, Ordering::SeqCst);
            return;
        };
        // Cleared before the drain, so that a record offered after the drain's end sets it again.
        self.inbox.pending.swap(false, Ordering::SeqCst);
        let mut finished = owner.turn();
        let closed = owner.is_shut();
        if closed {
            // Closed with nothing in flight: the owner is complete. The records posted before the mark are drained once
            // more, under the claim; a poster that offers after the mark sees it (its own fence) and tells its listener
            // itself, and the shared slot tells it once.
            self.shut.store(true, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            finished.extend(owner.turn());
        }
        // The claim is free before anyone is told: a listener may post, and the next turn may enter.
        owner.release_seq_cst();
        self.scheduled.store(false, Ordering::SeqCst);
        if closed && let Some(pool) = self.pool.get() {
            pool.complete_gracefully();
        }
        for finished in finished {
            if catch_unwind(AssertUnwindSafe(|| finished.deliver())).is_err() {
                log::error!("a listener of the expert cache panicked: the outcomes after it were still told");
            }
        }
    }

    /// Whether the owner ended: a post after this finds no turn to apply it.
    pub(crate) fn is_complete(&self) -> bool {
        self.shut.load(Ordering::SeqCst) || self.pool.get().is_some_and(TurnPool::is_complete)
    }
}
