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
use std::time::Duration;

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
    /// What is posted to the owner.
    type Message: Send;
    /// What a turn that ended the owner's work leaves to be told once the claim is released.
    type Finished;

    /// Takes in what arrived and does what follows from it.
    fn turn(&mut self);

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
        }
    }

    /// Tells the owner `message` and runs its turns if no one else is running them. Never waits.
    pub(crate) fn post(self: &Arc<Self>, message: O::Message) {
        if self.inbox.offer(message).is_err() {
            log::error!("the owner's inbox refused a message");
            return;
        }
        // The message is written before the claim is tried: see the module documentation.
        self.pending.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        self.drive();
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
            let Some(owner) = state.owner.as_mut() else {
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
            };
            self.pending.swap(false, Ordering::SeqCst);
            let turned = catch_unwind(AssertUnwindSafe(|| {
                owner.turn();
                owner.take_finished()
            }));
            let (mut finished, failure) = match turned {
                Ok(finished) => (finished, None),
                Err(payload) => {
                    // The outcome the turn would have left is lost with it: the audience is told the request failed.
                    let abandoned = catch_unwind(AssertUnwindSafe(|| owner.abandon("the owner's turn panicked")));
                    (abandoned.unwrap_or_default(), Some(payload))
                }
            };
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
                Operation::Close(reply) => {
                    let idle = state.owner.as_ref().is_some_and(O::idle);
                    reply.answer(if idle { state.owner.take() } else { None });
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
        if Holding::by_this_thread(Arc::as_ptr(self).addr()) {
            return None;
        }
        let Some(mut claim) = self.owner.try_claim() else {
            let (reply, cell) = Reply::new();
            self.post_operation(Operation::Close(reply));
            return cell.wait(bound).ok().flatten().flatten();
        };
        let held = Holding::mark(Arc::as_ptr(self).addr());
        let state = &mut *claim;
        let finished = self.settle_operations(state);
        let owner = if state.owner.as_ref().is_some_and(O::idle) {
            state.owner.take()
        } else {
            None
        };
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
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the tests start threads to race posters and join them, and a round waits at a barrier for its posters"
)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::mem;
    use std::panic;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::thread;
    use std::time::Instant;

    use euhedral_data_structures::queues::MpscQueue;

    use crate::state::Flight;
    use euhedral_inference_runtime::Handoff;

    use super::super::source::may_end;

    /// How long a posted message may wait for its turn before the test fails.
    const BOUND: Duration = Duration::from_secs(1);

    /// A hand-off that tells the test the delivery entered, and one that releases it.
    type Gate = (Arc<Handoff<()>>, Arc<Handoff<()>>);
    type Work = Box<dyn FnOnce() + Send>;
    type Queued = (Arc<Mailbox<Probe>>, Arc<Address<Probe>>, Consumer<Work, Single>);

    /// What a test owner does in a turn.
    struct Probe {
        inbox: Consumer<usize, Single>,
        /// Each message handled, by value.
        handled: Vec<u32>,
        /// Whether a turn is running now.
        inside: AtomicBool,
        /// Turns that found another running.
        overlaps: Arc<AtomicUsize>,
        /// The number of messages handled.
        total: Arc<AtomicUsize>,
        /// The number of turns.
        turns: Arc<AtomicUsize>,
        /// Sent once `total` reaches the number a round waits for.
        goals: Vec<(usize, Arc<Handoff<()>>)>,
        /// Burn this many iterations after the inbox is empty, so that a post can land late in the turn.
        linger: usize,
        /// Finish (ending the owner's work) when this message is handled.
        last: Option<usize>,
        done: Option<Arc<Done>>,
        /// The listener of a request in flight: told only when the owner abandons it.
        flying: Option<Arc<Done>>,
        address: Option<Arc<Address<Probe>>>,
        /// What a claim from inside the turn got.
        claimed_inside: Option<Arc<AtomicBool>>,
        /// Set to whether `ask` and `close` from inside the turn answered nothing, at once.
        asked_inside: Option<Arc<AtomicBool>>,
        /// A request is in flight.
        busy: bool,
        /// Turns that post a message to the owner from inside the turn, which they are the holder of.
        repost: usize,
        /// The turn panics, after it took in what arrived.
        panics: bool,
        /// `shut` ends the request in flight (its listener is told); else it ignores the cancel.
        obeys_shut: bool,
        /// The number of times `shut` was called.
        shuts: Arc<AtomicUsize>,
        /// The listener of the request `shut` ends.
        listener: Option<Arc<Done>>,
        /// The marker `shut` leaves after the outcomes.
        marker: Option<Arc<Done>>,
    }

    struct Done {
        address: Arc<Address<Probe>>,
        admitted: Arc<Handoff<bool>>,
        /// The delivery panics.
        panics: bool,
        /// The delivery tells that it entered, then waits to be released: a listener that blocks in `finished`.
        gate: Option<Gate>,
        /// The shutdown's marker, not an outcome.
        barrier: Option<Arc<Handoff<()>>>,
    }

    impl Probe {
        fn new(inbox: Consumer<usize, Single>) -> Probe {
            Probe {
                inbox,
                handled: Vec::new(),
                inside: AtomicBool::new(false),
                overlaps: Arc::new(AtomicUsize::new(0)),
                total: Arc::new(AtomicUsize::new(0)),
                turns: Arc::new(AtomicUsize::new(0)),
                goals: Vec::new(),
                linger: 0,
                last: None,
                done: None,
                flying: None,
                address: None,
                claimed_inside: None,
                asked_inside: None,
                busy: false,
                repost: 0,
                panics: false,
                obeys_shut: true,
                shuts: Arc::new(AtomicUsize::new(0)),
                listener: None,
                marker: None,
            }
        }
    }

    impl Turn for Probe {
        type Message = usize;
        type Finished = Arc<Done>;

        fn turn(&mut self) {
            if self.inside.swap(true, Ordering::SeqCst) {
                self.overlaps.fetch_add(1, Ordering::SeqCst);
            }
            self.turns.fetch_add(1, Ordering::SeqCst);
            let mut ended = false;
            while let Some(message) = self.inbox.poll() {
                self.handled.push(message as u32);
                ended |= self.last == Some(message);
                let total = self.total.fetch_add(1, Ordering::SeqCst) + 1;
                for (goal, handoff) in &self.goals {
                    if *goal == total {
                        handoff.send(());
                    }
                }
            }
            for step in 0..self.linger {
                black_box(step);
            }
            if let Some(address) = &self.address {
                if let Some(seen) = &self.claimed_inside
                    && let Some(mailbox) = address.mailbox()
                {
                    seen.store(mailbox.with(|_| ()).is_some(), Ordering::SeqCst);
                }
                if let Some(refused) = &self.asked_inside
                    && let Some(mailbox) = address.mailbox()
                {
                    let (asked, closed) = (mailbox.ask(false, |_| ()), mailbox.close());
                    refused.store(asked.is_none() && closed.is_none(), Ordering::SeqCst);
                }
                if self.repost > 0 {
                    self.repost -= 1;
                    address.post(1_000_000);
                }
            }
            assert!(!self.panics, "the turn panicked");
            if ended {
                self.last = None;
            } else {
                self.done = None;
            }
            self.inside.store(false, Ordering::SeqCst);
        }

        fn take_finished(&mut self) -> Vec<Arc<Done>> {
            self.done.take().into_iter().chain(self.marker.take()).collect()
        }

        fn into_barrier(finished: Arc<Done>) -> Result<Arc<Handoff<()>>, Arc<Done>> {
            match &finished.barrier {
                Some(barrier) => Ok(Arc::clone(barrier)),
                None => Err(finished),
            }
        }

        fn abandon(&mut self, _why: &str) -> Vec<Arc<Done>> {
            self.busy = false;
            self.done.take().into_iter().chain(self.flying.take()).collect()
        }

        fn deliver(finished: Arc<Done>) {
            assert!(!finished.panics, "the listener panicked");
            if let Some((entered, release)) = &finished.gate {
                entered.send(());
                release.wait(BOUND).expect("the test releases the listener");
            }
            // A listener that starts the next request from here: it needs the claim.
            let admitted = finished
                .address
                .mailbox()
                .is_some_and(|mailbox| mailbox.with(|_| ()).is_some());
            finished.admitted.send(admitted);
        }

        fn shut(&mut self, idle: Arc<Handoff<()>>) {
            self.shuts.fetch_add(1, Ordering::SeqCst);
            if self.busy && !self.obeys_shut {
                // A request that never acknowledges the cancel: the signal never comes.
                return;
            }
            if self.busy {
                self.busy = false;
                self.done = self.listener.take();
            }
            // As the owner does: the marker follows the outcomes, in the same list.
            self.marker = Some(Arc::new(Done {
                address: Address::new(),
                admitted: Handoff::new(),
                panics: false,
                gate: None,
                barrier: Some(idle),
            }));
        }

        fn idle(&self) -> bool {
            !self.busy
        }
    }

    /// A mailbox whose hand-offs to a worker run on a thread of their own.
    fn threaded(probe: impl FnOnce(Consumer<usize, Single>) -> Probe) -> (Arc<Mailbox<Probe>>, Arc<Address<Probe>>) {
        mailbox_of(
            probe,
            Box::new(|work: Work| {
                thread::spawn(work);
                true
            }),
        )
    }

    /// A mailbox whose hand-offs wait in a queue for the test to run.
    fn queued(probe: impl FnOnce(Consumer<usize, Single>) -> Probe) -> Queued {
        let handoffs = MpscQueue::<Work>::new(8);
        let producer = handoffs.producer();
        let (mailbox, address) = mailbox_of(probe, Box::new(move |work: Work| producer.offer(work).is_ok()));
        (mailbox, address, handoffs.consumer())
    }

    fn mailbox_of(
        probe: impl FnOnce(Consumer<usize, Single>) -> Probe,
        spawn: Spawn,
    ) -> (Arc<Mailbox<Probe>>, Arc<Address<Probe>>) {
        let queue = MpscQueue::<usize>::new(8);
        let producer = queue.producer();
        let owner = probe(queue.consumer());
        let mailbox = Arc::new(Mailbox::new(owner, producer, spawn));
        let address = Address::new();
        address.set(&mailbox);
        (mailbox, address)
    }

    #[test]
    fn messages_from_8_threads_are_each_handled_once_and_turns_never_overlap() {
        const POSTERS: usize = 8;
        const EACH: usize = 10_000;
        let all = Handoff::new();
        let (mailbox, _address) = threaded(|inbox| {
            let mut probe = Probe::new(inbox);
            probe.goals = vec![(POSTERS * EACH, Arc::clone(&all))];
            probe
        });
        let (overlaps, total) = mailbox
            .with(|probe| (Arc::clone(&probe.overlaps), Arc::clone(&probe.total)))
            .expect("free");
        for poster in 0..POSTERS {
            let mailbox = Arc::clone(&mailbox);
            thread::spawn(move || {
                for message in 0..EACH {
                    mailbox.post(poster * EACH + message);
                }
            });
        }
        // Detached posters: a lost message fails here at the bound instead of hanging a join.
        assert!(
            all.wait(Duration::from_secs(10)).is_ok(),
            "only {} of {} messages were handled",
            total.load(Ordering::SeqCst),
            POSTERS * EACH
        );
        assert_eq!(overlaps.load(Ordering::SeqCst), 0, "two turns overlapped");
        assert_eq!(total.load(Ordering::SeqCst), POSTERS * EACH);
        // The last handled message's turn may still be running on a poster: the claim is taken when it ends.
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut handled = loop {
            if let Some(handled) = mailbox.with(|probe| mem::take(&mut probe.handled)) {
                break handled;
            }
            assert!(
                Instant::now() < deadline,
                "the claim was never given back after the last turn"
            );
        };
        handled.sort_unstable();
        assert!(
            handled.iter().copied().eq(0..(POSTERS * EACH) as u32),
            "a message was lost or handled twice"
        );
    }

    #[test]
    fn a_post_that_races_the_end_of_a_turn_is_handled() {
        const ROUNDS: usize = 2_000;
        const POSTERS: usize = 3;
        let goals: Vec<Arc<Handoff<()>>> = (0..ROUNDS).map(|_| Handoff::new()).collect();
        let (mailbox, _address) = threaded(|inbox| {
            let mut probe = Probe::new(inbox);
            probe.linger = 300;
            probe.goals = goals
                .iter()
                .enumerate()
                .map(|(round, goal)| ((round + 1) * POSTERS, Arc::clone(goal)))
                .collect();
            probe
        });
        let start = Arc::new(Barrier::new(POSTERS + 1));
        for poster in 0..POSTERS {
            let (mailbox, start) = (Arc::clone(&mailbox), Arc::clone(&start));
            // Detached: a round that fails leaves the posters at the barrier, and the test must not wait for them.
            thread::spawn(move || {
                for round in 0..ROUNDS {
                    start.wait();
                    mailbox.post(round * POSTERS + poster);
                }
            });
        }
        for (round, goal) in goals.iter().enumerate() {
            start.wait();
            assert!(
                goal.wait(BOUND).is_ok(),
                "round {round}: a message was posted and no turn ran for it"
            );
        }
    }

    #[test]
    fn the_claim_is_free_when_pending_is_loaded_after_a_release() {
        let (mailbox, _address, _handoffs) = queued(Probe::new);
        let held = Arc::new(AtomicUsize::new(0));
        let looks = Arc::new(AtomicUsize::new(0));
        let (held_by_look, looks_by_look) = (Arc::clone(&held), Arc::clone(&looks));
        mailbox.on_look(move |claimed| {
            looks_by_look.fetch_add(1, Ordering::SeqCst);
            if claimed {
                held_by_look.fetch_add(1, Ordering::SeqCst);
            }
        });
        mailbox.post(1);
        assert!(looks.load(Ordering::SeqCst) > 0, "no look was made");
        assert_eq!(
            held.load(Ordering::SeqCst),
            0,
            "pending was loaded while the claim was held: a post that lost the claim after the load is stranded"
        );
    }

    #[test]
    fn a_claim_from_outside_while_a_turn_runs_is_refused() {
        let (mailbox, address, _handoffs) = queued(Probe::new);
        let seen = Arc::new(AtomicBool::new(true));
        mailbox
            .with(|probe| {
                probe.address = Some(Arc::clone(&address));
                probe.claimed_inside = Some(Arc::clone(&seen));
            })
            .expect("free");
        mailbox.post(1);
        assert!(!seen.load(Ordering::SeqCst), "a claim was granted during a turn");
        assert!(mailbox.with(|_| ()).is_some(), "the claim is free after the turn");
    }

    #[test]
    fn a_finished_outcome_is_delivered_after_the_claim_is_released() {
        let (mailbox, address, _handoffs) = queued(Probe::new);
        let admitted = Handoff::new();
        mailbox
            .with(|probe| {
                probe.last = Some(7);
                probe.done = Some(Arc::new(Done {
                    address: Arc::clone(&address),
                    admitted: Arc::clone(&admitted),
                    panics: false,
                    gate: None,
                    barrier: None,
                }));
            })
            .expect("free");
        mailbox.post(7);
        assert_eq!(
            admitted.wait(BOUND),
            Ok(true),
            "the listener could not start the next request from the outcome"
        );
    }

    #[test]
    fn a_message_that_arrives_while_a_thread_outside_holds_the_claim_goes_to_a_worker() {
        let (mailbox, _address, handoffs) = queued(Probe::new);
        let poster = Arc::clone(&mailbox);
        mailbox.with(move |_| poster.post(5)).expect("free");
        assert_eq!(
            mailbox.with(|probe| probe.handled.len()),
            Some(0),
            "the claimer ran the turn"
        );
        let mut handoffs = handoffs;
        let work = handoffs.poll().expect("the waiting message was handed to a worker");
        work();
        assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![5]));
    }

    #[test]
    fn a_drive_runs_a_bounded_number_of_turns_and_hands_the_rest_to_a_worker() {
        let (mailbox, address, mut handoffs) = queued(Probe::new);
        let turns = mailbox
            .with(|probe| {
                probe.address = Some(Arc::clone(&address));
                probe.repost = TURNS_PER_DRIVE + 1;
                Arc::clone(&probe.turns)
            })
            .expect("free");
        mailbox.post(1);
        assert_eq!(
            turns.load(Ordering::SeqCst),
            TURNS_PER_DRIVE,
            "the frame ran more than its turns"
        );
        handoffs.poll().expect("the rest was handed to a worker")();
        assert_eq!(
            turns.load(Ordering::SeqCst),
            TURNS_PER_DRIVE + 2,
            "the hand-off ran the rest"
        );
        assert!(handoffs.poll().is_none(), "nothing is left to hand on");
    }

    #[test]
    fn a_panic_in_a_claimers_work_hands_a_waiting_message_to_a_worker() {
        let (mailbox, _address, mut handoffs) = queued(Probe::new);
        let poster = Arc::clone(&mailbox);
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            mailbox.with(move |_| {
                poster.post(3);
                panic!("the inspecting closure panicked");
            })
        }));
        assert!(result.is_err(), "the panic was swallowed");
        handoffs.poll().expect("the waiting message was handed to a worker")();
        assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![3]));
    }

    #[test]
    fn a_panic_in_a_delivery_hands_a_waiting_message_to_a_worker() {
        let (mailbox, address, mut handoffs) = queued(Probe::new);
        mailbox
            .with(|probe| {
                probe.last = Some(7);
                probe.done = Some(Arc::new(Done {
                    address: Arc::clone(&address),
                    admitted: Handoff::new(),
                    panics: true,
                    gate: None,
                    barrier: None,
                }));
                // A turn that posts while it holds the claim leaves a message waiting after its release.
                probe.address = Some(Arc::clone(&address));
                probe.repost = 1;
            })
            .expect("free");
        let result = panic::catch_unwind(AssertUnwindSafe(|| mailbox.post(7)));
        assert!(result.is_err(), "the panic was swallowed");
        handoffs.poll().expect("the waiting message was handed to a worker")();
        assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![7, 1_000_000]));
    }

    #[test]
    fn a_thread_outside_is_refused_while_a_request_is_in_flight_and_admitted_when_idle() {
        let (mailbox, _address, _handoffs) = queued(Probe::new);
        mailbox.with(|probe| probe.busy = true).expect("free");
        assert!(mailbox.ask(true, |_| ()).is_none(), "looked at the owner mid-request");
        assert!(mailbox.close().is_none(), "ended the owner mid-request");
        mailbox
            .with(|probe| probe.busy = false)
            .expect("the refusals gave the claim back");
        assert!(mailbox.ask(true, |_| ()).is_some());
        assert!(mailbox.close().is_some());
    }

    #[test]
    fn idle_now_runs_the_cancel_a_worker_never_ran_and_answers_without_waiting() {
        // The hand-off to a worker waits in the queue for good: the lattice is closed.
        let (mailbox, _address, _handoffs) = queued(Probe::new);
        mailbox.with(|probe| probe.busy = true).expect("free");
        let shuts = mailbox.with(|probe| Arc::clone(&probe.shuts)).expect("free");
        let told = mailbox.stopping().expect("posted from outside a turn");
        assert_eq!(shuts.load(Ordering::SeqCst), 0, "the cancel ran without a worker");
        assert!(
            mailbox.idle_now(),
            "the cancel was not run, or the owner is not idle after it"
        );
        assert_eq!(shuts.load(Ordering::SeqCst), 1);
        assert!(told.wait(Duration::ZERO).is_ok(), "the owner's end was not reported");
    }

    #[test]
    fn idle_now_is_false_while_a_request_runs_and_when_called_from_inside_a_turn() {
        let (mailbox, _address, _handoffs) = queued(Probe::new);
        mailbox.with(|probe| probe.busy = true).expect("free");
        assert!(!mailbox.idle_now(), "a request in flight was called idle");
        mailbox.with(|probe| probe.busy = false).expect("free");
        let held = mailbox.with(|_| {
            let other = Arc::clone(&mailbox);
            other.idle_now()
        });
        assert_eq!(held, Some(false), "a call from inside a turn was called idle");
        assert!(mailbox.idle_now());
    }

    #[test]
    fn close_within_zero_does_not_wait_for_a_claim_another_holds() {
        let (mailbox, _address, _handoffs) = queued(Probe::new);
        let seen = mailbox.with(|_| {
            let other = Arc::clone(&mailbox);
            thread::spawn(move || other.close_within(Duration::ZERO))
                .join()
                .expect("the closer ended")
                .is_none()
        });
        assert_eq!(
            seen,
            Some(true),
            "a close with no time left took the owner from under the claim"
        );
    }

    #[test]
    fn a_stop_with_a_request_in_flight_cancels_it_and_returns_after_the_listener_was_told_once() {
        let (mailbox, address) = threaded(Probe::new);
        let admitted = Handoff::new();
        let shuts = mailbox
            .with(|probe| {
                probe.busy = true;
                probe.listener = Some(Arc::new(Done {
                    address: Arc::clone(&address),
                    admitted: Arc::clone(&admitted),
                    panics: false,
                    gate: None,
                    barrier: None,
                }));
                Arc::clone(&probe.shuts)
            })
            .expect("free");
        assert!(mailbox.stop(BOUND), "the request did not end");
        assert_eq!(shuts.load(Ordering::SeqCst), 1);
        assert!(admitted.is_set(), "stop returned before the listener was told");
        let owner = mailbox.close().expect("the owner is idle after the stop");
        assert!(!owner.busy);
        assert!(owner.listener.is_none() && owner.done.is_none(), "told more than once");
    }

    #[test]
    fn a_stop_waits_for_an_outcome_that_another_thread_is_telling() {
        // The poster's thread takes the turn and blocks in the listener; every hand-off to a worker waits for the
        // test, which runs it where it stands, so the stop's turn is over when this thread has run it.
        let (mailbox, address, mut handoffs) = queued(Probe::new);
        let (entered, release, told) = (Handoff::new(), Handoff::new(), Handoff::new());
        mailbox
            .with(|probe| {
                // The request ends in the turn the message starts; its listener blocks in `finished`.
                probe.last = Some(1);
                probe.done = Some(Arc::new(Done {
                    address: Arc::clone(&address),
                    admitted: Arc::clone(&told),
                    panics: false,
                    gate: Some((Arc::clone(&entered), Arc::clone(&release))),
                    barrier: None,
                }));
            })
            .expect("free");
        let poster = Arc::clone(&mailbox);
        thread::spawn(move || poster.post(1));
        entered.wait(BOUND).expect("the listener is being told");
        let idle = mailbox.stopping().expect("a thread outside the owner");
        run_frames(&mut handoffs);
        // The owner took the stop while the listener's call is still running: the stop waits for that call.
        assert!(
            !idle.is_set(),
            "the stop was told the owner idle while a listener was still in `finished`"
        );
        release.send(());
        assert_eq!(idle.wait(BOUND), Ok(()), "the stop was never told the owner idle");
        assert!(told.is_set(), "the listener's call had not ended");
    }

    #[test]
    fn a_stop_of_a_request_that_ignores_the_cancel_returns_at_the_bound_and_the_owner_stays() {
        let (mailbox, _address) = threaded(Probe::new);
        mailbox
            .with(|probe| {
                probe.busy = true;
                probe.obeys_shut = false;
            })
            .expect("free");
        let bound = Duration::from_millis(100);
        assert!(!mailbox.stop(bound));
        assert!(mailbox.close().is_none(), "the owner left while a request runs");
    }

    #[test]
    fn a_stop_from_inside_a_turn_is_refused_at_once() {
        let (mailbox, _address, _handoffs) = queued(Probe::new);
        let held = Arc::clone(&mailbox);
        // A stop that waited for itself would wait out an hour: the hand-off names it.
        let stopped = Handoff::new();
        let answer = Arc::clone(&stopped);
        thread::spawn(move || {
            answer.send(
                mailbox
                    .with(move |_| held.stop(Duration::from_secs(3600)))
                    .expect("free"),
            );
        });
        assert_eq!(stopped.wait(BOUND), Ok(false), "the stop waited for itself");
    }

    #[test]
    fn a_stop_with_nothing_running_returns_at_once() {
        let (mailbox, _address) = threaded(Probe::new);
        assert!(mailbox.stop(BOUND));
        assert!(mailbox.close().is_some());
        assert!(mailbox.stop(BOUND), "a closed mailbox has nothing running");
    }

    #[test]
    fn a_closed_mailbox_takes_no_turn_and_refuses_claims() {
        let (mailbox, _address, _handoffs) = queued(Probe::new);
        assert!(mailbox.close().is_some());
        assert!(mailbox.close().is_none());
        assert!(mailbox.with(|_| ()).is_none());
        // A message to a closed mailbox ends the call rather than looping on a message nobody takes.
        mailbox.post(1);
    }

    #[test]
    fn a_close_that_races_posts_ends_them_all() {
        const POSTERS: usize = 4;
        let ended = Handoff::new();
        let count = Arc::new(AtomicUsize::new(0));
        let (mailbox, _address) = threaded(Probe::new);
        for _ in 0..POSTERS {
            let (mailbox, ended, count) = (Arc::clone(&mailbox), Arc::clone(&ended), Arc::clone(&count));
            thread::spawn(move || {
                for message in 0..5_000 {
                    mailbox.post(message);
                }
                if count.fetch_add(1, Ordering::SeqCst) + 1 == POSTERS {
                    ended.send(());
                }
            });
        }
        // The claim may be held by a post's turn: the close is posted to the owner and answered after that turn.
        let owner = mailbox
            .close()
            .expect("the close was applied although a turn held the claim");
        assert!(owner.idle());
        assert!(
            ended.wait(Duration::from_secs(10)).is_ok(),
            "a post did not return after the close"
        );
    }

    /// The next frame handed to a worker, within the bound.
    fn next_frame(handoffs: &mut Consumer<Work, Single>) -> Work {
        let deadline = Instant::now() + BOUND;
        loop {
            if let Some(frame) = handoffs.poll() {
                return frame;
            }
            assert!(Instant::now() < deadline, "no frame was handed to a worker");
            thread::yield_now();
        }
    }

    /// Runs every frame handed to a worker, and those they hand on.
    fn run_frames(handoffs: &mut Consumer<Work, Single>) {
        while let Some(frame) = handoffs.poll() {
            frame();
        }
    }

    /// A thread outside makes `call` while a stray turn holds the claim (the claim is held by this thread, which stands
    /// for the turn), the turn ends, and a worker runs what the caller posted. Returns what `call` returned.
    fn while_held<T: Send + 'static>(
        mailbox: &Arc<Mailbox<Probe>>,
        handoffs: &mut Consumer<Work, Single>,
        call: impl FnOnce(Arc<Mailbox<Probe>>) -> T + Send + 'static,
    ) -> T {
        let mut caller = None;
        let mut frame = None;
        let held = Arc::clone(mailbox);
        mailbox
            .with(|_| {
                assert!(held.with(|_| ()).is_none(), "the claim is held");
                let mailbox = Arc::clone(&held);
                caller = Some(thread::spawn(move || call(mailbox)));
                // The caller's frame arrives while the claim is held: it found it held and posted.
                frame = Some(next_frame(handoffs));
            })
            .expect("free");
        frame.expect("a frame")();
        run_frames(handoffs);
        caller.expect("a caller").join().expect("the caller returned")
    }

    #[test]
    fn a_request_begun_while_a_stray_turn_holds_the_claim_is_admitted() {
        let (mailbox, _address, mut handoffs) = queued(Probe::new);
        let admitted = Handoff::<bool>::new();
        let answer = Arc::clone(&admitted);
        // The listener of a request that just ended starts the next one while a stray turn holds the claim.
        let begin = |probe: &mut Probe| {
            let free = !probe.busy;
            probe.busy = true;
            free
        };
        let held = Arc::clone(&mailbox);
        mailbox
            .with(move |_| match held.try_with(begin) {
                Ok(_) => panic!("the claim was not held"),
                Err(begin) => held.defer(move |probe| {
                    if let Some(probe) = probe {
                        answer.send(begin(probe));
                    }
                    Vec::new()
                }),
            })
            .expect("free");
        run_frames(&mut handoffs);
        assert_eq!(
            admitted.wait(BOUND),
            Ok(true),
            "the request was refused for a held claim"
        );
        assert_eq!(mailbox.with(|probe| probe.busy), Some(true));
        // A request that finds one running is refused: by the owner's state.
        let refused = Handoff::<bool>::new();
        let answer = Arc::clone(&refused);
        mailbox.defer(move |probe| {
            if let Some(probe) = probe {
                answer.send(begin(probe));
            }
            Vec::new()
        });
        run_frames(&mut handoffs);
        assert_eq!(refused.wait(BOUND), Ok(false));
    }

    #[test]
    fn an_inspection_while_a_stray_turn_holds_the_claim_sees_the_state() {
        let (mailbox, _address, mut handoffs) = queued(Probe::new);
        mailbox.with(|probe| probe.handled.push(42)).expect("free");
        let idle = while_held(&mailbox, &mut handoffs, |mailbox| {
            mailbox.ask(true, |probe| probe.handled.clone())
        });
        assert_eq!(idle, Some(vec![42]), "an idle owner was not looked at");
        mailbox.with(|probe| probe.busy = true).expect("free");
        let busy = while_held(&mailbox, &mut handoffs, |mailbox| {
            mailbox.ask(true, |probe| probe.handled.clone())
        });
        assert_eq!(busy, None, "a running request was looked at");
    }

    #[test]
    fn a_close_while_a_stray_turn_holds_the_claim_takes_the_owner() {
        let (mailbox, _address, mut handoffs) = queued(Probe::new);
        let owner = while_held(&mailbox, &mut handoffs, |mailbox| mailbox.close());
        assert!(owner.is_some(), "the close was dropped");
        assert!(mailbox.with(|_| ()).is_none(), "the mailbox is closed");
    }

    #[test]
    fn a_withdrawal_while_the_claim_is_held_is_applied() {
        let (mailbox, _address, mut handoffs) = queued(Probe::new);
        mailbox.with(|probe| probe.busy = true).expect("free");
        let held = Arc::clone(&mailbox);
        let applied = Handoff::new();
        let applying = Arc::clone(&applied);
        mailbox
            .with(move |_| {
                held.tell(move |probe| {
                    probe.busy = false;
                    applying.send(());
                });
            })
            .expect("free");
        run_frames(&mut handoffs);
        // Observed before any claim of the test's own could run the operation.
        assert!(
            applied.wait(BOUND).is_ok(),
            "the worker's drive did not run the withdrawal"
        );
        assert_eq!(
            mailbox.with(|probe| probe.busy),
            Some(false),
            "the withdrawal was dropped"
        );
    }

    #[test]
    fn a_hand_off_no_worker_takes_strands_nothing() {
        let (mailbox, _address) = mailbox_of(Probe::new, Box::new(|_| false));
        mailbox.with(|probe| probe.busy = true).expect("free");
        let held = Arc::clone(&mailbox);
        // An operation and a message arrive while the claim is held: the release finds no worker and runs them itself.
        let applied = Handoff::new();
        let applying = Arc::clone(&applied);
        mailbox
            .with(move |_| {
                held.tell(move |probe| {
                    probe.busy = false;
                    applying.send(());
                });
                held.post(5);
            })
            .expect("free");
        // Observed before any claim of the test's own could run the operation.
        assert!(
            applied.wait(BOUND).is_ok(),
            "the release did not run the operation itself"
        );
        assert_eq!(
            mailbox.with(|probe| (probe.busy, probe.handled.clone())),
            Some((false, vec![5]))
        );
        // A post that finds the claim free and no worker is run by the poster.
        let applied = Handoff::new();
        let applying = Arc::clone(&applied);
        mailbox.defer(move |probe| {
            if let Some(probe) = probe {
                probe.busy = true;
            }
            applying.send(());
            Vec::new()
        });
        assert!(
            applied.wait(BOUND).is_ok(),
            "the poster did not run the operation itself"
        );
        assert_eq!(mailbox.with(|probe| probe.busy), Some(true));
    }

    #[test]
    fn a_panic_past_the_owners_handling_tells_the_listener_and_frees_the_claim() {
        let (mailbox, address, _handoffs) = queued(Probe::new);
        let admitted = Handoff::new();
        mailbox
            .with(|probe| {
                probe.panics = true;
                probe.done = Some(Arc::new(Done {
                    address: Arc::clone(&address),
                    admitted: Arc::clone(&admitted),
                    panics: false,
                    gate: None,
                    barrier: None,
                }));
            })
            .expect("free");
        let result = panic::catch_unwind(AssertUnwindSafe(|| mailbox.post(1)));
        assert!(result.is_err(), "the panic was swallowed");
        assert_eq!(
            admitted.wait(BOUND),
            Ok(true),
            "the listener was not told, or the claim was still held when it was"
        );
    }

    #[test]
    fn a_request_posted_to_a_closed_mailbox_tells_its_listener_once() {
        let (mailbox, address, mut handoffs) = queued(Probe::new);
        assert!(mailbox.close().is_some());
        let admitted = Handoff::new();
        let told = Arc::new(Done {
            address: Arc::clone(&address),
            admitted: Arc::clone(&admitted),
            panics: false,
            gate: None,
            barrier: None,
        });
        // The claim is held (by a turn) when the request is posted, and the owner is closed when it is run.
        let claim = mailbox.owner.try_claim().expect("free");
        mailbox.defer(move |owner| {
            assert!(owner.is_none(), "the owner was not closed");
            vec![told]
        });
        drop(claim);
        run_frames(&mut handoffs);
        assert!(
            admitted.wait(BOUND).is_ok(),
            "the listener of a refused request was not told"
        );
        assert!(admitted.take().is_none(), "the listener was told twice");
        run_frames(&mut handoffs);
        assert!(admitted.take().is_none(), "the listener was told twice");
    }

    #[test]
    fn an_ask_after_a_close_answers_at_once() {
        let (mailbox, _address, mut handoffs) = queued(Probe::new);
        assert!(mailbox.close().is_some());
        assert_eq!(mailbox.ask(true, |probe| probe.busy), None);
        // The owner is closed while the claim is held: the posted operation is dropped by the next drive, which answers.
        let claim = mailbox.owner.try_claim().expect("free");
        let asked = Arc::clone(&mailbox);
        let asker = thread::spawn(move || {
            let start = Instant::now();
            (asked.ask(true, |probe| probe.busy), start.elapsed())
        });
        let frame = next_frame(&mut handoffs);
        drop(claim);
        frame();
        let (answer, waited) = asker.join().expect("the asker returned");
        assert_eq!(answer, None);
        assert!(waited < BOUND, "the asker waited for the bound");
        assert!(mailbox.close().is_none());
    }

    #[test]
    fn an_operation_posted_while_a_drive_ends_a_closed_owner_is_run() {
        let (mailbox, _address) = mailbox_of(
            Probe::new,
            Box::new(|work: Work| {
                work();
                true
            }),
        );
        assert!(mailbox.close().is_some());
        let told = Handoff::new();
        let (poster, answer) = (Arc::clone(&mailbox), Arc::clone(&told));
        // The poster finds the claim held by the drive, after the drive drained the operations.
        let posted = AtomicBool::new(false);
        mailbox.on_closed_gap(move || {
            if posted.swap(true, Ordering::SeqCst) {
                return;
            }
            let answer = Arc::clone(&answer);
            poster.defer(move |owner| {
                assert!(owner.is_none(), "the owner was not closed");
                answer.send(());
                Vec::new()
            });
        });
        mailbox.drive();
        assert!(
            told.wait(BOUND).is_ok(),
            "an operation posted between the drain and the release of a closed owner was stranded"
        );
    }

    #[test]
    fn an_ask_or_close_from_inside_a_turn_answers_nothing_at_once() {
        let (mailbox, address, _handoffs) = queued(Probe::new);
        let refused = Arc::new(AtomicBool::new(false));
        mailbox
            .with(|probe| {
                probe.address = Some(Arc::clone(&address));
                probe.asked_inside = Some(Arc::clone(&refused));
            })
            .expect("free");
        mailbox.post(1);
        assert!(
            refused.load(Ordering::SeqCst),
            "a thread holding the claim was answered"
        );
        // From inside an operation, too; and the mark is gone once the claim is released.
        let held = Arc::clone(&mailbox);
        let inside = mailbox
            .with(move |_| (held.ask(false, |_| ()), held.close()))
            .expect("free");
        assert!(inside.0.is_none() && inside.1.is_none());
        assert_eq!(mailbox.ask(false, |_| 7), Some(7));
    }

    #[test]
    fn an_operation_that_panics_after_it_began_a_request_tells_the_listener_it_failed_once() {
        let (mailbox, address, mut handoffs) = queued(Probe::new);
        let admitted = Handoff::new();
        let done = Arc::new(Done {
            address: Arc::clone(&address),
            admitted: Arc::clone(&admitted),
            panics: false,
            gate: None,
            barrier: None,
        });
        // The claim is held when the operation is posted, as for a request begun from a listener.
        let claim = mailbox.owner.try_claim().expect("free");
        mailbox.defer(move |owner| {
            // A begin that took in its request and then panicked.
            let owner = owner.expect("open");
            owner.busy = true;
            owner.flying = Some(done);
            panic!("the begin panicked");
        });
        drop(claim);
        run_frames(&mut handoffs);
        assert!(admitted.wait(BOUND).is_ok(), "the listener was not told");
        assert!(admitted.take().is_none(), "the listener was told twice");
        run_frames(&mut handoffs);
        assert!(admitted.take().is_none(), "the listener was told twice");
    }

    #[test]
    fn an_operation_that_panics_does_not_abandon_the_request_in_flight() {
        let (mailbox, address, mut handoffs) = queued(Probe::new);
        let admitted = Handoff::new();
        mailbox
            .with(|probe| {
                probe.busy = true;
                probe.flying = Some(Arc::new(Done {
                    address: Arc::clone(&address),
                    admitted: Arc::clone(&admitted),
                    panics: false,
                    gate: None,
                    barrier: None,
                }));
            })
            .expect("free");
        let claim = mailbox.owner.try_claim().expect("free");
        mailbox.defer(|_| panic!("a begin that was refused panicked"));
        drop(claim);
        run_frames(&mut handoffs);
        assert!(admitted.take().is_none(), "the request in flight was told it failed");
        assert_eq!(
            mailbox.with(|probe| (probe.busy, probe.flying.is_some())),
            Some((true, true)),
            "the request in flight was abandoned"
        );
    }

    #[test]
    fn a_claim_on_one_mailbox_does_not_refuse_an_ask_on_another() {
        let (first, _first_address, _first_handoffs) = queued(Probe::new);
        let (second, _second_address, _second_handoffs) = queued(Probe::new);
        let other = Arc::clone(&second);
        let answers = first
            .with(move |_| (other.ask(false, |_| 7), other.close().is_some()))
            .expect("free");
        assert_eq!(answers, (Some(7), true));
    }

    #[test]
    fn a_hand_off_no_worker_takes_runs_every_waiting_turn_without_recursing() {
        let (mailbox, address) = mailbox_of(Probe::new, Box::new(|_| false));
        let turns = mailbox
            .with(|probe| {
                probe.address = Some(Arc::clone(&address));
                probe.repost = 100;
                Arc::clone(&probe.turns)
            })
            .expect("free");
        mailbox.post(1);
        assert_eq!(turns.load(Ordering::SeqCst), 101, "a waiting turn was left");
        // With the claim held, several messages wait for the release to find no worker.
        let held = Arc::clone(&mailbox);
        mailbox
            .with(move |_| (2..7).for_each(|message| held.post(message)))
            .expect("free");
        assert_eq!(mailbox.with(|probe| probe.handled.len()), Some(101 + 5));
        // Nothing waits: a hand-off finds nothing to do and returns.
        mailbox.hand_on();
    }

    /// An owner that ends its request when told to stop, but, like the engine's, only once the sequence has nothing in
    /// flight: the outcome is told, and the sequence is given back, then.
    struct Ending {
        inbox: Consumer<bool, Single>,
        flight: Arc<Flight>,
        stopped: bool,
        running: bool,
        /// Whether the sequence is back in the pool.
        free: Arc<AtomicBool>,
        outcomes: Vec<Arc<AtomicUsize>>,
        told: Arc<AtomicUsize>,
    }

    impl Turn for Ending {
        type Message = bool;
        type Finished = Arc<AtomicUsize>;

        fn turn(&mut self) {
            while let Some(stop) = self.inbox.poll() {
                self.stopped |= stop;
            }
            if self.running && self.stopped && may_end(0, &self.flight) {
                self.running = false;
                self.free.store(true, Ordering::SeqCst);
                self.outcomes.push(Arc::clone(&self.told));
            }
        }

        fn take_finished(&mut self) -> Vec<Self::Finished> {
            mem::take(&mut self.outcomes)
        }

        fn abandon(&mut self, _why: &str) -> Vec<Self::Finished> {
            Vec::new()
        }

        fn deliver(finished: Self::Finished) {
            finished.fetch_add(1, Ordering::SeqCst);
        }

        fn shut(&mut self, _idle: Arc<Handoff<()>>) {}

        fn into_barrier(finished: Self::Finished) -> Result<Arc<Handoff<()>>, Self::Finished> {
            Err(finished)
        }

        fn idle(&self) -> bool {
            !self.running
        }
    }

    #[test]
    fn a_cancelled_request_is_told_and_its_sequence_freed_only_once_its_last_quantum_is_dropped() {
        let queue = MpscQueue::<bool>::new(8);
        let producer = queue.producer();
        let flight = Arc::new(Flight::default());
        let (free, told) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let owner = Ending {
            inbox: queue.consumer(),
            flight: Arc::clone(&flight),
            stopped: false,
            running: true,
            free: Arc::clone(&free),
            outcomes: Vec::new(),
            told: Arc::clone(&told),
        };
        let mailbox = Arc::new(Mailbox::new(owner, producer, Box::new(|_| false)));
        let address = Address::new();
        address.set(&mailbox);
        let wake = Arc::clone(&address);
        flight.on_settled(move || wake.post(false));
        // A quantum of the request is in flight (a restore's references count as one).
        let quantum = flight.begin();
        let second = flight.begin();
        address.post(true);
        assert!(
            !free.load(Ordering::SeqCst),
            "the cancelled request's sequence is not offered again"
        );
        assert_eq!(told.load(Ordering::SeqCst), 0, "its outcome is not told");
        drop(second);
        assert_eq!(told.load(Ordering::SeqCst), 0, "one quantum still flies");
        drop(quantum);
        assert!(free.load(Ordering::SeqCst), "the last drop freed the sequence");
        assert_eq!(told.load(Ordering::SeqCst), 1, "and told the outcome, once");
    }
}
