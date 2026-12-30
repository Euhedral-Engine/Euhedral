//! The mailbox of a sequence's owner: the owner is driven by the messages posted to it, on whichever thread posts.
//!
//! The owner's state is a [`ClaimCell`]: one thread at a time may hold the claim and run a turn of the owner. A frame
//! that has something to tell the owner (a quantum retired, a logits row arrived, a parked quantum's lane work ran)
//! [`post`](Mailbox::post)s a message and then [`drive`](Mailbox::drive)s: it takes the claim if it is free and runs
//! turns while messages keep arriving; if the claim is held it goes on, and the holder sees the message. Nothing polls
//! the owner, and nothing waits for it.
//!
//! **Why no message is stranded.** The mailbox keeps a `pending` flag besides the inbox: the inbox's emptiness counts
//! slots a poster has reserved and not yet published, so looking at it would send the holder through empty turns until
//! the poster is scheduled again. A poster writes first and tries second: it offers the message, stores `pending`
//! (`SeqCst`), fences (`SeqCst`), then compares-and-sets the claim. A holder swaps `pending` to false before its turn
//! (so the turn takes in every message offered before the swap), gives the claim back with
//! [`ClaimGuard::release_seq_cst`] (a `SeqCst` store, then a `SeqCst` fence) and only then loads `pending`. Both sides
//! are a write followed by a read of the other's location with a `SeqCst` fence between them, so at least one sees the
//! other: either the poster's compare-and-set finds the claim free and the poster holds it, or the holder's load finds
//! `pending` and the holder runs another turn. A message offered after the swap sets `pending` after it, so the load
//! finds it unless another thread already drove it. The claim goes back before the load, never after: loading while
//! holding it would leave a window in which a poster fails the compare-and-set after the load. A message whose
//! `pending` was swapped away by a turn that began before the message's offer completed is the one false positive: it
//! costs one extra turn, never a lost one.
//!
//! **Bounded work.** A frame runs at most [`TURNS_PER_DRIVE`] turns; if messages still wait it hands the rest to a
//! worker through the mailbox's [`Spawn`] (a task offered to the engine's pool), so no frame carries unbounded work and
//! a producer that keeps posting cannot hold one worker. The same hand-off serves a thread that is not a worker. A
//! hand-off no worker takes (the engine is shutting down) is run on the thread that made it, so no message waits for
//! a worker that will not come.
//!
//! **Operations from outside.** Whether a request is admitted, and what the sequence looks like, depend on the owner's
//! state and never on whether a turn happens to hold the claim. A thread that wants the owner and finds the claim held
//! therefore does not fail: it posts its operation (a closure over the owner) to a second queue and hands a frame to a
//! worker, and whoever holds or next takes the claim runs it, after its turn and before it gives the claim back, in the
//! order posted. A thread that takes the claim itself first runs the operations posted before it. [`tell`](Mailbox::tell)
//! posts and returns; [`ask`](Mailbox::ask) and [`close`](Mailbox::close) wait, at most [`OPERATION_BOUND`], on a
//! one-shot reply, and are for threads outside the lattice (a wait inside a hot scope panics in a debug build). An
//! operation that began a request leaves a turn to run; one that panics after it began a request on an idle owner ends
//! that request's work as a panicking turn does, so that its audience is told it failed. A thread that holds the claim (inside a turn or an
//! operation) gets `None` from `ask` and `close` at once: nobody else could run what it posted.
//!
//! Every thread that claims the owner and gives it back (`with`, `ask`, `close`) loads `pending` after
//! `release_seq_cst` and hands a waiting message to a worker, also when its work or a listener it told panicked: the
//! panic is caught, the hand-off made, and the panic resumed.

use std::any::Any;
use std::cell::RefCell;
use std::fmt::{self, Formatter};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};

use euhedral_data_structures::queues::{Consumer, MpscQueue, Multi, Producer, Single};
use euhedral_data_structures::sync::ClaimCell;

use euhedral_inference_runtime::Handoff;

/// Turns one drive runs before it hands the rest to a worker. A turn admits quanta and concludes retired ones: host
/// work of tens of microseconds. Four keep a burst of retirements on one worker without letting a producer that never
/// stops posting pin it.
pub(crate) const TURNS_PER_DRIVE: usize = 4;

/// How long a thread outside waits for an operation it posted. A turn that holds the claim lasts microseconds; the
/// bound only keeps a caller from waiting for ever when nothing will run the operation (the owner is gone).
pub(crate) const OPERATION_BOUND: Duration = Duration::from_secs(10);

/// Slots in a chunk of the operations queue. Operations are rare; the queue is unbounded.
const OPERATIONS_PER_CHUNK: usize = 4;

/// Runs a closure on a worker, later, unordered; `false` when no worker will (the engine is shutting down).
pub type Spawn = Box<dyn Fn(Box<dyn FnOnce() + Send>) -> bool + Send + Sync>;

/// What a mailbox drives: the state of an owner, and what it does in a turn.
pub(crate) trait Turn: Send + 'static {
    /// Applies pending owner operations before handling retirements.
    const OPERATIONS_BEFORE_TURN: bool = false;
    /// What is posted to the owner.
    type Message: Send;
    /// What a turn that ended the owner's work leaves to be told once the claim is released.
    type Finished;

    /// Captures the inputs eligible before queued operations are applied.
    fn capture_turn_inputs(&mut self) {}

    /// Takes in what arrived and does what follows from it.
    fn turn(&mut self);

    /// Whether the owner retained inbox work for the next turn.
    fn wants_turn(&self) -> bool {
        false
    }

    /// The outcomes waiting to be told: the last turn's, if it ended the owner's work, and the refusals of requests
    /// begun by operations posted while the claim was held.
    fn take_finished(&mut self) -> Vec<Self::Finished>;

    /// A turn panicked past the owner's own handling: ends the owner's work, so that its audience is told it failed
    /// (`why` says so) and the next request finds the owner free.
    fn abandon(&mut self, why: &str) -> Vec<Self::Finished>;

    /// Tells `finished`'s audience. The claim is free: a listener may start the next request from here.
    fn deliver(finished: Self::Finished);

    /// Ends what runs, as a cancel: the request's audience is told once, and `idle` is sent once nothing runs and every
    /// outcome was told (the sending is the last of the outcomes, so after the audience's last call). With nothing
    /// running, `idle` is sent at once. The owner's own turn ends it: this only asks.
    fn shut(&mut self, idle: Arc<Handoff<()>>);

    /// Whether `finished` is the marker `shut` leaves instead of an outcome: its hand-off is sent once no outcome is
    /// being told on any thread, and not before the outcomes that came before it were.
    fn into_barrier(finished: Self::Finished) -> Result<Arc<Handoff<()>>, Self::Finished>;

    /// Whether no request is in flight and nothing the owner queued on the device is still held: only then may a
    /// thread outside the frames look at the owner's state or end it.
    fn idle(&self) -> bool;
}

/// What a posted closure does: with the owner, or with `None` when the owner is closed by the time it runs (the closure
/// then answers its caller without the owner; what it returns is told to its audience, as an outcome is).
type Work<O> = Box<dyn FnOnce(Option<&mut O>) -> Vec<<O as Turn>::Finished> + Send>;

/// A closure over the owner, or the owner's end, posted by a thread that found the claim held.
enum Operation<O: Turn> {
    Run(Work<O>),
    /// Takes the owner out if it is idle and replies with it.
    Close(Reply<Option<O>>),
    /// Takes the owner only if the caller still accepts the hand-off.
    WithdrawableClose(Arc<Handoff<Result<O, OwnerCloseError>>>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnerCloseError {
    Active,
    Closed,
    Contended,
    Reentrant,
    Deadline,
}

/// The answering end of a one-shot reply. Dropped unanswered (the operation never ran: the owner is gone, or the
/// operation panicked), it tells the waiter so.
struct Reply<R> {
    cell: Arc<Handoff<Option<R>>>,
    answered: bool,
}

impl<R> Reply<R> {
    /// A reply, and the cell its waiter waits on.
    fn new() -> (Reply<R>, Arc<Handoff<Option<R>>>) {
        let cell = Handoff::new();
        (
            Reply {
                cell: Arc::clone(&cell),
                answered: false,
            },
            cell,
        )
    }

    fn answer(mut self, value: R) {
        self.answered = true;
        self.cell.send(Some(value));
    }
}

impl<R> Drop for Reply<R> {
    fn drop(&mut self) {
        if !self.answered {
            self.cell.send(None);
        }
    }
}

/// What the claim guards: the owner, until it is taken, and the consuming end of the operations posted to it.
struct State<O: Turn> {
    owner: Option<O>,
    operations: Consumer<Operation<O>, Single>,
}

impl<O: Turn> State<O> {
    fn take_idle_owner(&mut self) -> Result<O, OwnerCloseError> {
        if self.owner.as_ref().is_some_and(|owner| !owner.idle()) {
            return Err(OwnerCloseError::Active);
        }
        self.owner.take().ok_or(OwnerCloseError::Closed)
    }
}

/// A panic's payload.
type Payload = Box<dyn Any + Send>;

thread_local! {
    /// The mailboxes (by address) whose claim this thread holds now.
    static HELD: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Marks the thread as holding a mailbox's claim, until dropped: a thread that holds the claim must not wait for an
/// operation that only it could run.
struct Holding;

impl Holding {
    fn mark(mailbox: usize) -> Holding {
        HELD.with(|held| held.borrow_mut().push(mailbox));
        Holding
    }

    /// Whether this thread holds the claim on `mailbox`, so that waiting for another thread to run an operation on it
    /// would wait on itself.
    fn by_this_thread(mailbox: usize) -> bool {
        HELD.with(|held| held.borrow().contains(&mailbox))
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        HELD.with(|held| held.borrow_mut().pop());
    }
}

/// The inbox of an owner and the claim on its state.
pub(crate) struct Mailbox<O: Turn> {
    /// The owner, until [`close`](Self::close) takes it.
    owner: ClaimCell<State<O>>,
    /// The producing end of the owner's inbox; the consuming end lives inside the owner.
    inbox: Producer<O::Message, Multi>,
    /// The producing end of the operations posted by threads that found the claim held.
    operations: Producer<Operation<O>, Multi>,
    /// Set by every post after its offer, cleared by the holder before its turn.
    pending: AtomicBool,
    /// Outcomes taken under the claim and not yet told: counted before the claim is released, so that whoever takes the
    /// claim next sees the tellings that are still running.
    delivering: AtomicUsize,
    /// The hand-off a [`stop`](Self::stop) waits on, until nothing is being told. One stop at a time.
    barrier: Handoff<Arc<Handoff<()>>>,
    spawn: Spawn,
    /// Test hook: told whether the claim is held at the moment `pending` is loaded after a release.
    #[cfg(test)]
    looked: OnceLock<Box<dyn Fn(bool) + Send + Sync>>,
    /// Test hook: run by a drive that found the owner closed, after it drained the operations and before it released
    /// the claim.
    #[cfg(test)]
    closed_gap: OnceLock<Box<dyn Fn() + Send + Sync>>,
    #[cfg(test)]
    before_turn_gap: OnceLock<Box<dyn Fn() + Send + Sync>>,
}

impl<O: Turn> fmt::Debug for Mailbox<O> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Mailbox").finish_non_exhaustive()
    }
}

impl<O: Turn> Mailbox<O> {
    /// A mailbox over `owner`, whose inbox's producing end is `inbox`; `spawn` runs a frame on a worker.
    pub(crate) fn new(owner: O, inbox: Producer<O::Message, Multi>, spawn: Spawn) -> Mailbox<O> {
        let queue = MpscQueue::<Operation<O>>::new(OPERATIONS_PER_CHUNK);
        let operations = queue.producer();
        Mailbox {
            owner: ClaimCell::new(State {
                owner: Some(owner),
                operations: queue.consumer(),
            }),
            inbox,
            operations,
            pending: AtomicBool::new(false),
            delivering: AtomicUsize::new(0),
            barrier: Handoff::empty(),
            spawn,
            #[cfg(test)]
            looked: OnceLock::new(),
            #[cfg(test)]
            closed_gap: OnceLock::new(),
            #[cfg(test)]
            before_turn_gap: OnceLock::new(),
        }
    }

    /// Tells the owner and runs its pending turns if the claim is free.
    pub(crate) fn post(self: &Arc<Self>, message: O::Message) {
        if self.enqueue(message) {
            self.drive();
        }
    }

    /// Publishes an event from a completed frame and hands its turn to a worker.
    fn post_from_frame(self: &Arc<Self>, message: O::Message) {
        if self.enqueue(message) {
            self.hand_on();
        }
    }

    /// Hands on work a private owner inbox already accepted.
    pub(crate) fn notify_posted_from_frame(self: &Arc<Self>) {
        self.pending.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        self.hand_on();
    }

    fn enqueue(&self, message: O::Message) -> bool {
        if self.inbox.offer(message).is_err() {
            log::error!("the owner's inbox refused a message");
            return false;
        }
        // The message is written before the claim is tried: see the module documentation.
        self.pending.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        true
    }

    /// Hands a frame that drives the mailbox to a worker. `false` when no worker will take it.
    pub(crate) fn nudge(self: &Arc<Self>) -> bool {
        let mailbox = Arc::clone(self);
        (self.spawn)(Box::new(move || mailbox.drive()))
    }

    /// Runs up to [`TURNS_PER_DRIVE`] turns of the owner while the claim is free and messages wait; hands the rest to
    /// a worker. A caller that finds the claim held returns: the holder looks at `pending` after it releases the claim.
    pub(crate) fn drive(self: &Arc<Self>) {
        if self.drive_turns() {
            self.hand_on();
        }
    }

    /// Runs the turns of one drive. `true` when they are used and a message still waits.
    fn drive_turns(self: &Arc<Self>) -> bool {
        for _ in 0..TURNS_PER_DRIVE {
            let Some(mut claim) = self.owner.try_claim() else {
                return false;
            };
            let held = Holding::mark(Arc::as_ptr(self).addr());
            let state = &mut *claim;
            if state.owner.is_none() {
                // Closed: nothing will ever take a turn again. An operation posted now is answered without the owner.
                // As in a turn, `pending` is cleared before the operations are taken and loaded after the release: one
                // posted after the drain leaves it set, and the holder finds it.
                self.pending.swap(false, Ordering::SeqCst);
                let mut refused = Vec::new();
                Self::run_operations(state, &mut refused);
                #[cfg(test)]
                if let Some(gap) = self.closed_gap.get() {
                    gap();
                }
                self.delivering.fetch_add(refused.len(), Ordering::SeqCst);
                claim.release_seq_cst();
                drop(held);
                if let Some(payload) = self.deliver_all(refused) {
                    self.hand_on();
                    resume_unwind(payload);
                }
                if !self.waiting() {
                    return false;
                }
                continue;
            }
            self.pending.swap(false, Ordering::SeqCst);
            let mut before = Vec::new();
            let turned = catch_unwind(AssertUnwindSafe(|| {
                if O::OPERATIONS_BEFORE_TURN {
                    if let Some(owner) = state.owner.as_mut() {
                        owner.capture_turn_inputs();
                    }
                    Self::run_operations(state, &mut before);
                    #[cfg(test)]
                    if let Some(gap) = self.before_turn_gap.get() {
                        gap();
                    }
                }
                let Some(owner) = state.owner.as_mut() else {
                    return Vec::new();
                };
                owner.turn();
                if owner.wants_turn() {
                    self.pending.store(true, Ordering::SeqCst);
                }
                owner.take_finished()
            }));
            let (mut finished, failure) = match turned {
                Ok(finished) => (finished, None),
                Err(payload) => {
                    // The outcome the turn would have left is lost with it: the audience is told the request failed.
                    let abandoned = catch_unwind(AssertUnwindSafe(|| {
                        state
                            .owner
                            .as_mut()
                            .map_or_else(Vec::new, |owner| owner.abandon("the owner's turn panicked"))
                    }));
                    (abandoned.unwrap_or_default(), Some(payload))
                }
            };
            before.append(&mut finished);
            let mut finished = before;
            finished.extend(self.settle_operations(state));
            // The claim goes back before `pending` is loaded, and before anyone is told: a listener that starts the
            // next request from `finished` finds the owner free.
            self.delivering.fetch_add(finished.len(), Ordering::SeqCst);
            claim.release_seq_cst();
            drop(held);
            let delivered = self.deliver_all(finished);
            if let Some(payload) = failure.or(delivered) {
                self.hand_on();
                resume_unwind(payload);
            }
            if !self.waiting() {
                return false;
            }
        }
        // The turns of this frame are used and a message still waits.
        true
    }

    /// Whether a message waits, loaded after a release (see the module documentation).
    fn waiting(&self) -> bool {
        #[cfg(test)]
        if let Some(looked) = self.looked.get() {
            looked(self.owner.is_claimed());
        }
        self.pending.load(Ordering::SeqCst)
    }

    /// Gives a waiting message to a worker, for a thread that must not run the turn itself. When no worker will take
    /// it the thread runs it: nothing is left waiting for a worker that will not come.
    fn hand_on(self: &Arc<Self>) {
        // A loop, not a recursion: each round runs the turns of one drive and ends when nothing waits (or the claim is
        // held, or the owner is closed), however long the workers keep refusing.
        while self.waiting() && !self.nudge() {
            if !self.drive_turns() {
                return;
            }
        }
    }

    /// Runs the operations posted while the claim was held, in the order posted.
    fn run_operations(state: &mut State<O>, refused: &mut Vec<O::Finished>) -> bool {
        let mut ran = false;
        while let Some(operation) = state.operations.poll() {
            ran = true;
            match operation {
                Operation::Run(work) => {
                    let owner = state.owner.as_mut();
                    let was_idle = owner.as_deref().is_some_and(O::idle);
                    match catch_unwind(AssertUnwindSafe(|| work(owner))) {
                        Ok(told) => refused.extend(told),
                        Err(_) => {
                            log::error!("an operation posted to the owner panicked");
                            // A request it began is told it failed, once; the owner ends its work, as for a turn. A
                            // request that was running before is not its victim.
                            if let Some(owner) = state.owner.as_mut().filter(|owner| was_idle && !owner.idle()) {
                                let abandoned = catch_unwind(AssertUnwindSafe(|| {
                                    owner.abandon("an operation on the owner panicked")
                                }));
                                refused.extend(abandoned.unwrap_or_default());
                            }
                        }
                    }
                }
                Operation::Close(reply) => reply.answer(state.take_idle_owner().ok()),
                Operation::WithdrawableClose(reply) => {
                    reply.deliver(state.take_idle_owner(), |returned| {
                        if let Ok(owner) = returned {
                            state.owner = Some(owner);
                        }
                    });
                }
            }
        }
        ran
    }

    /// Runs the operations posted meanwhile, and returns the outcomes they left to tell. An operation may have begun a
    /// request, which needs a turn: `pending` says so, before the claim is released.
    fn settle_operations(&self, state: &mut State<O>) -> Vec<O::Finished> {
        let mut finished = Vec::new();
        if !Self::run_operations(state, &mut finished) {
            return finished;
        }
        let Some(owner) = state.owner.as_mut() else {
            return finished;
        };
        self.pending.store(true, Ordering::SeqCst);
        finished.extend(catch_unwind(AssertUnwindSafe(|| owner.take_finished())).unwrap_or_default());
        finished
    }

    /// Tells each outcome's audience; the first panic of a listener is returned once all were told. The outcomes were
    /// counted in `delivering` under the claim. A shutdown's marker is sent once the count is zero: no outcome is
    /// being told on any thread.
    fn deliver_all(&self, finished: Vec<O::Finished>) -> Option<Payload> {
        let count = finished.len();
        let mut first = None;
        let mut barriers = Vec::new();
        for finished in finished {
            match O::into_barrier(finished) {
                Ok(barrier) => barriers.push(barrier),
                Err(finished) => {
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| O::deliver(finished))) {
                        first.get_or_insert(payload);
                    }
                }
            }
        }
        self.delivering.fetch_sub(count, Ordering::SeqCst);
        for barrier in barriers {
            self.barrier.send(barrier);
        }
        // Parked before this load, or the thread that brings the count to zero finds it parked.
        if self.delivering.load(Ordering::SeqCst) == 0
            && let Some(barrier) = self.barrier.take()
        {
            barrier.send(());
        }
        first
    }

    /// Posts an operation and makes sure a frame will run it: to a worker, or to this thread when none will take it.
    fn post_operation(self: &Arc<Self>, operation: Operation<O>) {
        if self.operations.offer(operation).is_err() {
            log::error!("the owner's operations queue refused an operation");
            return;
        }
        // As a message: written before the claim is tried.
        self.pending.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        if !self.nudge() {
            self.drive();
        }
    }

    /// Claims the owner, runs `work` and gives it back; a message that arrived meanwhile goes to a worker. The
    /// operations posted before run first. `Err` gives `work` back when another holds the claim; `Ok(None)` when the
    /// owner is closed, or `idle_only` and a request is in flight.
    fn claimed<R, W: FnOnce(&mut O) -> R>(self: &Arc<Self>, idle_only: bool, work: W) -> Result<Option<R>, W> {
        let Some(mut claim) = self.owner.try_claim() else {
            return Err(work);
        };
        let held = Holding::mark(Arc::as_ptr(self).addr());
        let state = &mut *claim;
        let finished = self.settle_operations(state);
        let outcome = match state.owner.as_mut() {
            None => Ok(None),
            Some(owner) if idle_only && !owner.idle() => Ok(None),
            Some(owner) => catch_unwind(AssertUnwindSafe(|| work(owner))).map(Some),
        };
        self.delivering.fetch_add(finished.len(), Ordering::SeqCst);
        claim.release_seq_cst();
        drop(held);
        let delivered = self.deliver_all(finished);
        self.hand_on();
        match (outcome, delivered) {
            (Err(payload), _) | (Ok(_), Some(payload)) => resume_unwind(payload),
            (Ok(out), None) => Ok(out),
        }
    }

    /// Runs `work` on the owner if the claim is free, for a thread that must not wait. `None` when another holds the
    /// claim, or the owner is closed. A message that arrived while `work` held the claim goes to a worker here.
    #[cfg(test)]
    pub(crate) fn with<R>(self: &Arc<Self>, work: impl FnOnce(&mut O) -> R) -> Option<R> {
        self.claimed(false, work).ok().flatten()
    }

    /// Runs `work` on the owner now if the claim is free, and gives it back if not: the caller then answers for itself
    /// (see [`defer`](Self::defer)). `Ok(None)` when the owner is closed.
    pub(crate) fn try_with<R, W: FnOnce(&mut O) -> R>(self: &Arc<Self>, work: W) -> Result<Option<R>, W> {
        self.claimed(false, work)
    }

    /// Posts `work` to run on the owner, whoever holds the claim, and returns. A request it begins gets its first turn.
    /// When the owner is closed by the time it runs, `work` gets `None` and answers for itself; the outcomes it returns
    /// are told to their audience once the claim is released.
    pub(crate) fn defer(self: &Arc<Self>, work: impl FnOnce(Option<&mut O>) -> Vec<O::Finished> + Send + 'static) {
        self.post_operation(Operation::Run(Box::new(work)));
    }

    /// Runs `work` on the owner now if the claim is free, else posts it ([`defer`](Self::defer)). Never waits.
    pub(crate) fn tell(self: &Arc<Self>, work: impl FnOnce(&mut O) + Send + 'static) {
        if let Err(work) = self.claimed(false, work) {
            self.defer(move |owner| {
                if let Some(owner) = owner {
                    work(owner);
                }
                Vec::new()
            });
        }
    }

    /// Runs `work` on the owner (only while it is idle, if `idle_only`) and returns what it answered: now if the claim
    /// is free, else once the holder or the next to take the claim ran it. `None` when the owner is closed, a request
    /// is in flight and `idle_only`, `work` panicked, or [`OPERATION_BOUND`] passed. For threads outside the lattice:
    /// the wait is on a one-shot reply and no frame calls this.
    pub(crate) fn ask<R: Send + 'static>(
        self: &Arc<Self>,
        idle_only: bool,
        work: impl FnOnce(&mut O) -> R + Send + 'static,
    ) -> Option<R> {
        if Holding::by_this_thread(Arc::as_ptr(self).addr()) {
            // Called from inside a turn or an operation: the operation could only be run by this thread, after it.
            return None;
        }
        let work = match self.claimed(idle_only, work) {
            Ok(answer) => return answer,
            Err(work) => work,
        };
        let (reply, cell) = Reply::new();
        self.post_operation(Operation::Run(Box::new(move |owner| {
            // A closed owner drops the reply unanswered, which tells the waiter at once.
            if let Some(owner) = owner {
                reply.answer(if idle_only && !owner.idle() {
                    None
                } else {
                    Some(work(owner))
                });
            }
            Vec::new()
        })));
        cell.wait(OPERATION_BOUND).ok().flatten().flatten()
    }

    /// Cancels what runs and waits, at most `bound`, until it ended and its audience was told. `false` when the bound
    /// passed, or called from inside a turn or an operation (which could only be ended by the caller itself, after it:
    /// refused at once). The request ends on a worker; the caller waits on a one-shot hand-off of its own, never as a
    /// lattice worker, and must not be one. For threads outside the lattice.
    #[cfg(test)]
    pub(crate) fn stop(self: &Arc<Self>, bound: Duration) -> bool {
        self.stopping().is_some_and(|idle| idle.wait(bound).is_ok())
    }

    /// The first half of [`stop`](Mailbox::stop): the owner is told to cancel and to say when it is idle, and the
    /// hand-off that carries the answer is returned, to be waited on. `None` when this thread holds the claim.
    pub(crate) fn stopping(self: &Arc<Self>) -> Option<Arc<Handoff<()>>> {
        if Holding::by_this_thread(Arc::as_ptr(self).addr()) {
            return None;
        }
        let idle = Handoff::new();
        let told = Arc::clone(&idle);
        self.defer(move |owner| {
            match owner {
                Some(owner) => owner.shut(told),
                // Closed already: nothing runs.
                None => told.send(()),
            }
            Vec::new()
        });
        Some(idle)
    }

    /// Whether the owner is idle right now: the posted operations are run first, and the claim is not waited for. `false`
    /// when a request is in flight, another holds the claim, or the owner is taken. For threads outside the lattice;
    /// it works after the lattice closed, since nothing here needs a worker.
    pub(crate) fn idle_now(self: &Arc<Self>) -> bool {
        !Holding::by_this_thread(Arc::as_ptr(self).addr())
            && self.claimed(true, |_| ()).is_ok_and(|idle| idle.is_some())
    }

    /// [`close_within`](Mailbox::close_within) with [`OPERATION_BOUND`].
    pub(crate) fn close(self: &Arc<Self>) -> Option<O> {
        self.close_within(OPERATION_BOUND)
    }

    /// Takes the owner out, for its teardown, while it is idle: now if the claim is free, else once the holder or the
    /// next to take the claim ran the request. `None` when a request is in flight, it is taken already, or `bound`
    /// passed; the mailbox is closed from here on. For threads outside the lattice.
    pub(crate) fn close_within(self: &Arc<Self>, bound: Duration) -> Option<O> {
        match self.try_close_owner() {
            Err(OwnerCloseError::Contended) => {
                let (reply, cell) = Reply::new();
                self.post_operation(Operation::Close(reply));
                cell.wait(bound).ok().flatten().flatten()
            }
            result => result.ok(),
        }
    }

    /// Hands the idle owner to its closer, or keeps it in the mailbox when the caller's deadline expires.
    pub(crate) fn close_with_withdrawal(self: &Arc<Self>, bound: Duration) -> Result<O, OwnerCloseError> {
        let start = Instant::now();
        match self.try_close_owner() {
            Err(OwnerCloseError::Contended) => {}
            result => return result,
        }
        if bound.saturating_sub(start.elapsed()).is_zero() {
            return Err(OwnerCloseError::Deadline);
        }
        let reply = Handoff::new();
        self.post_operation(Operation::WithdrawableClose(Arc::clone(&reply)));
        match reply.wait(bound.saturating_sub(start.elapsed())) {
            Ok(result) => result,
            Err(_) => reply.abandon().unwrap_or(Err(OwnerCloseError::Deadline)),
        }
    }

    fn try_close_owner(self: &Arc<Self>) -> Result<O, OwnerCloseError> {
        if Holding::by_this_thread(Arc::as_ptr(self).addr()) {
            return Err(OwnerCloseError::Reentrant);
        }
        let Some(mut claim) = self.owner.try_claim() else {
            return Err(OwnerCloseError::Contended);
        };
        let held = Holding::mark(Arc::as_ptr(self).addr());
        let state = &mut *claim;
        let finished = self.settle_operations(state);
        let owner = state.take_idle_owner();
        self.delivering.fetch_add(finished.len(), Ordering::SeqCst);
        claim.release_seq_cst();
        drop(held);
        let delivered = self.deliver_all(finished);
        self.hand_on();
        if let Some(payload) = delivered {
            resume_unwind(payload);
        }
        owner
    }

    #[cfg(test)]
    pub(crate) fn on_before_turn_gap(&self, gap: impl Fn() + Send + Sync + 'static) {
        assert!(self.before_turn_gap.set(Box::new(gap)).is_ok(), "one hook");
    }

    /// Test hook: `gap` runs in a drive that found the owner closed, between draining the operations and releasing.
    #[cfg(test)]
    fn on_closed_gap(&self, gap: impl Fn() + Send + Sync + 'static) {
        assert!(self.closed_gap.set(Box::new(gap)).is_ok(), "one hook");
    }

    /// Test hook: `look` is told whether the claim is held each time `pending` is loaded after a release.
    #[cfg(test)]
    fn on_look(&self, look: impl Fn(bool) + Send + Sync + 'static) {
        assert!(self.looked.set(Box::new(look)).is_ok(), "one hook");
    }
}

/// Where a mailbox will be, for the parts the owner is built from: the executor's retire callback and the frames the
/// owner queues exist before the mailbox does. Holds the mailbox weakly, so a mailbox that is gone drops the message.
pub(crate) struct Address<O: Turn> {
    mailbox: OnceLock<Weak<Mailbox<O>>>,
}

impl<O: Turn> Address<O> {
    /// An address that leads nowhere until [`set`](Self::set).
    pub(crate) fn new() -> Arc<Address<O>> {
        Arc::new(Address {
            mailbox: OnceLock::new(),
        })
    }

    /// Makes the address lead to `mailbox`.
    pub(crate) fn set(&self, mailbox: &Arc<Mailbox<O>>) {
        if self.mailbox.set(Arc::downgrade(mailbox)).is_err() {
            log::error!("a mailbox's address was set twice");
        }
    }

    /// The mailbox, while it exists.
    pub(crate) fn mailbox(&self) -> Option<Arc<Mailbox<O>>> {
        self.mailbox.get().and_then(Weak::upgrade)
    }

    /// Posts `message` to the mailbox, on the calling thread. A mailbox that is gone drops it.
    pub(crate) fn post(&self, message: O::Message) {
        if let Some(mailbox) = self.mailbox() {
            mailbox.post(message);
        }
    }

    /// Offers the turn made eligible by a frame's finalizer.
    pub(crate) fn post_from_frame(&self, message: O::Message) {
        if let Some(mailbox) = self.mailbox() {
            mailbox.post_from_frame(message);
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the tests start threads to race posters and join them, and a round waits at a barrier for its posters"
)]
#[path = "../../tests/unit/generation/mailbox.rs"]
mod tests;
