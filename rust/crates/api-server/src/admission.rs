//! Admission of generations: how many run at once, how many wait, and for how long.
//!
//! The backend holds a number of sequences ([`Backend::max_active_generations`]); a request that finds them all busy
//! waits in order, up to [`Limits::max_queued`], and is refused when the queue is full. A request is refused with the
//! timeout error when it has waited longer than [`Limits::queue_limit`] or has been in the server longer than
//! [`Limits::request_limit`] (a running one is interrupted instead); it leaves the queue when its owner cancels it.
//! [`Admission::drain`] reports when the requests in flight (the waiting ones included) have finished, and refuses
//! nothing itself: a request the transport accepted before the stop may still be planned and offered; [`Admission::force`] also refuses the waiting ones and interrupts the running ones, and reports when
//! every slot is free. Neither has a timeout: the owner that wants one calls `force` when it passes.
//!
//! **Who owns what.** The state (the waiting queue, the running entries, the stop) has one owner at a time: a
//! [`ClaimCell`]. Every operation from outside (an offer, a release, a cancel, a stop, a timer that fired) is a command
//! posted to an MPSC inbox, and the poster then publishes a frame through the lattice's sink that drives the owner. The
//! frame takes the claim if it is free and runs turns while commands keep arriving; if the claim is held it returns,
//! and the holder sees the command (the protocol is the engine's mailbox: write, then try; release, then look). Nothing
//! waits for the owner and there is no lock.
//!
//! **What leaves the owner.** A turn only decides. What it decides (start an entry, refuse one, interrupt one, report
//! the stop, arm a timer) is carried out after the claim is given back, and each of those is a frame of its own, so
//! that any worker takes it and an entry's work never runs inside a turn. A frame the lattice refuses (it is closing)
//! still runs its work, on the thread that dropped it: no entry is left without its start or its refusal, and no
//! continuation is dropped.
//!
//! **Time.** The limits are timers of the lattice ([`Timers`]), never sleeps. At most the earliest deadline
//! is armed; a timer that fires posts a sweep command, and the turn that handles it expires what is due and arms the
//! next deadline. A timer cannot be cancelled, so one armed for an entry that finished early fires, finds nothing due
//! and arms the next.

use std::collections::VecDeque;
use std::fmt::{self, Debug, Formatter};
use std::mem::take;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
#[cfg(any(test, feature = "test-support"))]
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use euhedral_core::frames::FrameBox;
use euhedral_core::ingest::QueueIngestSink;
use euhedral_data_structures::queues::{Consumer, MpscQueue, Multi, Producer, Single};
use euhedral_data_structures::sync::ClaimCell;
use euhedral_inference_api_protocol::ApiError;

use crate::backend::Backend;
use crate::frames::{delivery, once_or_refused, transition};
use crate::limits::Limits;
#[cfg(any(test, feature = "test-support"))]
use crate::signal::Signal;
use crate::timers::Timers;

/// Turns run in place before a refused drive offers another frame.
const TURNS_PER_DRIVE: usize = 4;

/// Slots in a chunk of the inbox.
const COMMANDS_PER_CHUNK: usize = 64;

/// Why a started entry is told to stop. The entry ends its work as soon as it can and then releases its [`Slot`]; it
/// answers its own request with the error that fits ([`ApiError::timeout`], [`ApiError::interrupted_by_shutdown`]; a
/// cancelled entry's owner knows why).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interruption {
    /// The owner of the entry cancelled it through its [`Handle`] (the client went away).
    Cancelled,
    /// The request limit passed.
    TimedOut,
    /// The server is being forced to stop.
    Shutdown,
}

/// One request's claim on admission. Each entry receives exactly one of [`start`](Entry::start) and
/// [`refuse`](Entry::refuse), each on a worker and none of them waiting. A started entry is [interrupted](Entry::interrupt)
/// at most once, for a cause ([`Cancelled`](Interruption::Cancelled), [`TimedOut`](Interruption::TimedOut) or
/// [`Shutdown`](Interruption::Shutdown); the first that happens). An interruption is decided while the entry runs but delivered by a frame, so it may arrive before `start` has finished and after the
/// entry released its slot: an entry tolerates one late interruption.
pub trait Entry: Send + Sync + 'static {
    /// A slot is free: run. The entry releases `slot` when its generation has ended on every path (dropping the slot
    /// releases it too). May be preceded by an interruption that arrived while the start was in flight: the entry
    /// remembers it and stops at once.
    fn start(&self, slot: Slot);

    /// The entry never ran and never will: the queue was full, it waited or lived too long, its owner cancelled it, or
    /// the server is stopping.
    fn refuse(&self, error: ApiError);

    /// A started entry must stop: see [`Interruption`]. Called from a worker; must not wait.
    fn interrupt(&self, why: Interruption);

    /// Whether the request limit of a running entry counts from its start instead of its arrival (a stream: the reply
    /// is under way from then on). Waiting always counts from the arrival.
    fn limit_from_start(&self) -> bool {
        false
    }
}

/// Names an offered entry, to cancel it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handle(u64);

/// A held generation slot. Releasing it (or dropping it) frees the slot and starts the next waiting entry.
pub struct Slot {
    shared: Option<Arc<Shared>>,
    id: u64,
}

impl Debug for Slot {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("Slot").field("id", &self.id).finish_non_exhaustive()
    }
}

impl Slot {
    /// Frees the slot. Returns at once.
    pub fn release(mut self) {
        self.give_back();
    }

    fn give_back(&mut self) {
        if let Some(shared) = self.shared.take() {
            shared.post(Command::Release(self.id));
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.give_back();
    }
}

/// How many entries run and how many wait, as the last turn left them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub active: usize,
    pub waiting: usize,
}

/// What runs once the drain or the forced stop is done.
type Continuation = Box<dyn FnOnce() + Send>;

enum Command {
    Offer {
        id: u64,
        entry: Arc<dyn Entry>,
        arrived: Instant,
    },
    Release(u64),
    Cancel(u64),
    Drain(Continuation),
    Force(Continuation),
    ForceDelivered(Continuation),
    DeliveryDone,
    /// A timer fired.
    Sweep,
}

/// What a turn decided, carried out once the claim is given back.
enum Effect {
    Start(Arc<dyn Entry>, u64),
    Refuse(Arc<dyn Entry>, ApiError),
    Interrupt(Arc<dyn Entry>, Interruption),
    Arm(Instant),
    Stopped(Vec<Continuation>),
    StopRefusal(Arc<dyn Entry>),
}

struct Queued {
    id: u64,
    entry: Arc<dyn Entry>,
    arrived: Instant,
}

struct Running {
    id: u64,
    entry: Arc<dyn Entry>,
    arrived: Instant,
    /// An interruption for a cause was sent; one is enough.
    interrupted: bool,
}

/// How far the stop has gone.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Nothing is refused for the stop's sake.
    Open,
    /// The requests in flight finish; an offer is still admitted (the transport refuses new requests).
    Draining,
    /// New offers and the waiting entries are refused; the running ones are interrupted.
    Forced,
}

struct Stopping {
    mode: Mode,
    /// Kept until every request in flight has ended, then sent.
    continuations: Vec<Continuation>,
    deliveries: usize,
    delivered: Vec<Continuation>,
}

/// The state the claim guards.
struct Owner {
    inbox: Consumer<Command, Single>,
    waiting: VecDeque<Queued>,
    running: Vec<Running>,
    stopping: Stopping,
    /// The earliest timer armed that has not fired.
    armed: Option<Instant>,
}

/// The limits admission uses, copied out of [`Limits`].
#[derive(Clone, Copy)]
struct Rules {
    max_queued: usize,
    queue_limit: Option<Duration>,
    request_limit: Duration,
}

impl Owner {
    fn turn(&mut self, rules: Rules, now: Instant, max_active: usize, effects: &mut Vec<Effect>) {
        while let Some(command) = self.inbox.poll() {
            match command {
                Command::Offer { id, entry, arrived } => {
                    self.offer(rules, now, max_active, Queued { id, entry, arrived }, effects)
                }
                Command::Release(id) => self.running.retain(|running| running.id != id),
                Command::Cancel(id) => self.cancel(id, effects),
                Command::Drain(continuation) => self.stop(Mode::Draining, continuation, effects),
                Command::Force(continuation) => self.stop(Mode::Forced, continuation, effects),
                Command::ForceDelivered(continuation) => {
                    self.stopping.delivered.push(continuation);
                    self.force_stop(effects);
                }
                Command::DeliveryDone => self.stopping.deliveries -= 1,
                Command::Sweep => self.armed = None,
            }
        }
        self.expire(rules, now, effects);
        self.promote(now, max_active, effects);
        self.stopping.deliveries += effects
            .iter()
            .filter(|effect| matches!(effect, Effect::Interrupt(..) | Effect::StopRefusal(_)))
            .count();
        if self.stopping.deliveries == 0 && !self.stopping.delivered.is_empty() {
            effects.push(Effect::Stopped(take(&mut self.stopping.delivered)));
        }
        self.finish_stop(effects);
        self.arm(rules, effects);
    }

    fn offer(
        &mut self,
        rules: Rules,
        now: Instant,
        max_active: usize,
        Queued { id, entry, arrived }: Queued,
        effects: &mut Vec<Effect>,
    ) {
        let admitted = match self.stopping.mode {
            Mode::Open | Mode::Draining => true,
            Mode::Forced => false,
        };
        if !admitted {
            return effects.push(Effect::Refuse(entry, ApiError::shutting_down()));
        }
        if self.running.len() < max_active && self.waiting.is_empty() {
            return self.run(now, id, entry, arrived, effects);
        }
        if self.waiting.len() < rules.max_queued {
            self.waiting.push_back(Queued { id, entry, arrived });
        } else {
            effects.push(Effect::Refuse(entry, ApiError::at_capacity()));
        }
    }

    fn run(&mut self, now: Instant, id: u64, entry: Arc<dyn Entry>, arrived: Instant, effects: &mut Vec<Effect>) {
        self.running.push(Running {
            id,
            entry: entry.clone(),
            arrived: if entry.limit_from_start() { now } else { arrived },
            interrupted: false,
        });
        effects.push(Effect::Start(entry, id));
    }

    fn cancel(&mut self, id: u64, effects: &mut Vec<Effect>) {
        if let Some(position) = self.waiting.iter().position(|queued| queued.id == id)
            && let Some(queued) = self.waiting.remove(position)
        {
            return effects.push(Effect::Refuse(queued.entry, ApiError::client_closed()));
        }
        if let Some(running) = self.running.iter_mut().find(|running| running.id == id)
            && !running.interrupted
        {
            running.interrupted = true;
            effects.push(Effect::Interrupt(running.entry.clone(), Interruption::Cancelled));
        }
    }

    /// Moves the stop to `mode` (never back), and keeps `continuation` for the moment every request in flight has ended.
    /// A forced stop interrupts what runs whatever the stop's state: also a request admitted after an earlier drain
    /// reported.
    fn stop(&mut self, mode: Mode, continuation: Continuation, effects: &mut Vec<Effect>) {
        self.stopping.continuations.push(continuation);
        if self.stopping.mode == Mode::Open {
            self.stopping.mode = Mode::Draining;
        }
        if mode == Mode::Forced {
            self.force_stop(effects);
        }
    }

    fn force_stop(&mut self, effects: &mut Vec<Effect>) {
        if self.stopping.mode == Mode::Forced {
            return;
        }
        self.stopping.mode = Mode::Forced;
        for queued in self.waiting.drain(..) {
            effects.push(Effect::StopRefusal(queued.entry));
        }
        for running in &mut self.running {
            if !running.interrupted {
                running.interrupted = true;
                effects.push(Effect::Interrupt(running.entry.clone(), Interruption::Shutdown));
            }
        }
    }

    /// Refuses the waiting entries whose limit passed and interrupts the running ones that outlived the request limit.
    fn expire(&mut self, rules: Rules, now: Instant, effects: &mut Vec<Effect>) {
        let due = |since: Instant, limit: Duration| since.checked_add(limit).is_some_and(|deadline| deadline <= now);
        let mut index = 0;
        while index < self.waiting.len() {
            let queued = &self.waiting[index];
            let late =
                due(queued.arrived, rules.request_limit) || rules.queue_limit.is_some_and(|l| due(queued.arrived, l));
            if late && let Some(queued) = self.waiting.remove(index) {
                effects.push(Effect::Refuse(queued.entry, ApiError::timeout()));
            } else {
                index += 1;
            }
        }
        for running in &mut self.running {
            if !running.interrupted && due(running.arrived, rules.request_limit) {
                running.interrupted = true;
                effects.push(Effect::Interrupt(running.entry.clone(), Interruption::TimedOut));
            }
        }
    }

    /// Starts waiting entries, in order, while slots are free.
    fn promote(&mut self, now: Instant, max_active: usize, effects: &mut Vec<Effect>) {
        while self.running.len() < max_active {
            let Some(queued) = self.waiting.pop_front() else {
                return;
            };
            self.run(now, queued.id, queued.entry, queued.arrived, effects);
        }
    }

    /// Reports the stop once every request in flight has ended: nothing runs and nothing waits.
    fn finish_stop(&mut self, effects: &mut Vec<Effect>) {
        let stopping = &mut self.stopping;
        if stopping.mode == Mode::Open
            || stopping.continuations.is_empty()
            || !self.running.is_empty()
            || !self.waiting.is_empty()
        {
            return;
        }
        effects.push(Effect::Stopped(take(&mut stopping.continuations)));
    }

    /// Arms a timer for the earliest deadline, unless one at least as early is armed.
    fn arm(&mut self, rules: Rules, effects: &mut Vec<Effect>) {
        let mut next: Option<Instant> = None;
        let mut consider = |since: Instant, limit: Duration| {
            if let Some(deadline) = since.checked_add(limit) {
                next = Some(next.map_or(deadline, |earliest| earliest.min(deadline)));
            }
        };
        for queued in &self.waiting {
            consider(queued.arrived, rules.request_limit);
            if let Some(limit) = rules.queue_limit {
                consider(queued.arrived, limit);
            }
        }
        for running in self.running.iter().filter(|running| !running.interrupted) {
            consider(running.arrived, rules.request_limit);
        }
        if let Some(deadline) = next
            && self.armed.is_none_or(|armed| deadline < armed)
        {
            self.armed = Some(deadline);
            effects.push(Effect::Arm(deadline));
        }
    }
}

struct Shared {
    backend: Arc<dyn Backend>,
    rules: Rules,
    /// Weak: a frame queued in the sink holds this state, so a strong reference would be a cycle if the sink is
    /// detached with frames queued.
    sink: Weak<QueueIngestSink>,
    timers: Arc<Timers>,
    inbox: Producer<Command, Multi>,
    owner: ClaimCell<Owner>,
    /// A command was posted that no turn has taken yet.
    pending: AtomicBool,
    next_id: AtomicU64,
    active: AtomicUsize,
    waiting: AtomicUsize,
    me: Weak<Shared>,
    /// Told when a turn left new counts.
    #[cfg(any(test, feature = "test-support"))]
    signal: OnceLock<Arc<Signal>>,
}

impl Shared {
    /// Tells the owner `command` and publishes the frame that runs its turns. Never waits.
    fn post(&self, command: Command) {
        if let Err(Command::Offer { entry, .. }) = self.inbox.offer(command) {
            return entry.refuse(ApiError::unavailable("The admission queue refused the request."));
        }
        // The command is written before the claim is tried: see the module documentation.
        self.pending.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        self.schedule();
    }

    /// Publishes a frame that drives the owner. A frame the lattice refuses drives it on the dropping thread, so no
    /// command waits for a worker that will not come.
    fn schedule(&self) {
        let Some(shared) = self.me.upgrade() else {
            return;
        };
        self.offer_frame(transition(
            move |ran| {
                if ran {
                    let turn = shared.take_turn()?;
                    Some((shared, turn))
                } else {
                    shared.drive_refused();
                    None
                }
            },
            |(next, effects)| {
                next.deliver_effects(effects);
                if next.pending.load(Ordering::SeqCst) {
                    next.schedule();
                }
            },
        ));
    }

    /// Publishes a frame of work that runs exactly once, on a worker or, if the lattice refuses it, on the thread that
    /// drops it.
    fn publish(&self, work: impl FnOnce() + Send + 'static) {
        self.offer_frame(once_or_refused(move |_| work()));
    }

    /// Offers a frame to the sink; with the sink gone the frame is dropped, which runs its work in place.
    fn offer_frame(&self, frame: FrameBox) {
        if let Some(sink) = self.sink.upgrade() {
            drop(sink.offer(frame));
        }
    }

    fn take_turn(&self) -> Option<Vec<Effect>> {
        let mut claim = self.owner.try_claim()?;
        self.pending.swap(false, Ordering::SeqCst);
        let mut effects = Vec::new();
        claim.turn(
            self.rules,
            self.timers.now(),
            self.backend.max_active_generations().max(1),
            &mut effects,
        );
        self.active.store(claim.running.len(), Ordering::Release);
        self.waiting.store(claim.waiting.len(), Ordering::Release);
        #[cfg(any(test, feature = "test-support"))]
        if let Some(signal) = self.signal.get() {
            signal.record_queue(claim.running.len(), claim.waiting.len());
        }
        claim.release_seq_cst();
        Some(effects)
    }

    fn deliver_effects(self: &Arc<Self>, effects: Vec<Effect>) {
        let mut panic = None;
        for effect in effects {
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.carry_out(effect))) {
                panic.get_or_insert(payload);
            }
        }
        if let Some(payload) = panic {
            self.schedule();
            resume_unwind(payload);
        }
    }

    fn drive_refused(self: &Arc<Self>) {
        for _ in 0..TURNS_PER_DRIVE {
            let Some(effects) = self.take_turn() else {
                return;
            };
            self.deliver_effects(effects);
            if !self.pending.load(Ordering::SeqCst) {
                return;
            }
        }
        self.schedule();
    }

    fn deliver(self: &Arc<Self>, work: impl FnOnce() + Send + 'static) {
        let shared = Arc::clone(self);
        self.offer_frame(delivery(work, move || shared.post(Command::DeliveryDone)));
    }

    fn carry_out(self: &Arc<Self>, effect: Effect) {
        match effect {
            Effect::Start(entry, id) => {
                let slot = Slot {
                    shared: Some(self.clone()),
                    id,
                };
                self.offer_frame(once_or_refused(move |ran| {
                    if ran {
                        entry.start(slot);
                    } else {
                        entry.refuse(ApiError::unavailable("The server's work queue is closed."));
                        drop(slot);
                    }
                }));
            }
            Effect::Refuse(entry, error) => self.publish(move || entry.refuse(error)),
            Effect::Interrupt(entry, why) => self.deliver(move || entry.interrupt(why)),
            Effect::StopRefusal(entry) => self.deliver(move || entry.refuse(ApiError::shutting_down())),
            Effect::Stopped(continuations) => self.publish(move || {
                for continuation in continuations {
                    continuation();
                }
            }),
            Effect::Arm(deadline) => {
                let me = self.me.clone();
                self.timers.at(deadline, move |ran| {
                    if ran && let Some(shared) = me.upgrade() {
                        shared.post(Command::Sweep);
                    }
                });
            }
        }
    }
}

impl Drop for Shared {
    /// Nothing can drive the owner any more: the entries still waiting are refused, so none is dropped silently.
    fn drop(&mut self) {
        let owner = self.owner.get_mut();
        while let Some(command) = owner.inbox.poll() {
            if let Command::Offer { entry, .. } = command {
                owner.waiting.push_back(Queued {
                    id: 0,
                    entry,
                    arrived: self.timers.now(),
                });
            }
        }
        for queued in owner.waiting.drain(..) {
            queued.entry.refuse(ApiError::shutting_down());
        }
        for continuation in take(&mut owner.stopping.continuations) {
            continuation();
        }
    }
}

/// The admission of generations. Cheap to clone; every clone is the same admission.
#[derive(Clone)]
pub struct Admission {
    shared: Arc<Shared>,
}

impl Debug for Admission {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("Admission")
            .field("counts", &self.counts())
            .finish_non_exhaustive()
    }
}

impl Admission {
    /// An admission over `backend`'s slots with the limits of `limits`. Its frames go through `sink` and its timers
    /// through `timers`; both must be attached to the lattice and outlive the admission's work. The moments it reads,
    /// and the arrival it is told, are the timers' clock's.
    pub fn new(
        backend: Arc<dyn Backend>,
        limits: &Limits,
        sink: Arc<QueueIngestSink>,
        timers: Arc<Timers>,
    ) -> Admission {
        let queue = MpscQueue::<Command>::new(COMMANDS_PER_CHUNK);
        let inbox = queue.producer();
        let owner = Owner {
            inbox: queue.consumer(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            stopping: Stopping {
                mode: Mode::Open,
                continuations: Vec::new(),
                deliveries: 0,
                delivered: Vec::new(),
            },
            armed: None,
        };
        let shared = Arc::new_cyclic(|me| Shared {
            backend,
            rules: Rules {
                max_queued: limits.max_queued,
                queue_limit: limits.queue_limit,
                request_limit: limits.request_limit,
            },
            sink: Arc::downgrade(&sink),
            timers,
            inbox,
            owner: ClaimCell::new(owner),
            pending: AtomicBool::new(false),
            next_id: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            me: me.clone(),
            #[cfg(any(test, feature = "test-support"))]
            signal: OnceLock::new(),
        });
        Admission { shared }
    }

    /// The moment now, on the clock admission reads: the arrival of a request is told in it.
    pub fn now(&self) -> Instant {
        self.shared.timers.now()
    }

    /// Offers `entry`: it starts when a slot is free (first come, first served), or is refused with the error that
    /// says why. Returns at once; the request limit counts from this call.
    pub fn offer(&self, entry: Arc<dyn Entry>) -> Handle {
        self.offer_at(entry, self.shared.timers.now())
    }

    /// Offers `entry` as [`offer`](Admission::offer) does, for a request that arrived at `arrived`: the request limit
    /// and the queue limit count from then.
    pub fn offer_at(&self, entry: Arc<dyn Entry>, arrived: Instant) -> Handle {
        let id = self.shared.next_id.fetch_add(1, Ordering::Relaxed);
        self.shared.post(Command::Offer { id, entry, arrived });
        Handle(id)
    }

    /// Cancels an entry: a waiting one leaves the queue and is refused with [`ApiError::client_closed`] (it never
    /// starts and takes no slot); a running one is interrupted with [`Interruption::Cancelled`] and releases its slot
    /// when it ends. An entry that already ended is left alone.
    pub fn cancel(&self, handle: Handle) {
        self.shared.post(Command::Cancel(handle.0));
    }

    /// Drains admission: the requests in flight, the waiting ones included, finish. An offer is still admitted: the
    /// transport that stopped accepting requests is what refuses new ones, and a request it accepted before the stop
    /// may still be planned and offered. `then` runs, on a worker, once none is left (at once when none is). Nothing
    /// interrupts a request: the caller forces the stop with [`force`](Admission::force) when it wants the requests cut.
    pub fn drain(&self, then: impl FnOnce() + Send + 'static) {
        self.shared.post(Command::Drain(Box::new(then)));
    }

    /// Forces admission to stop: every offer is refused with [`ApiError::shutting_down`], the waiting entries are
    /// refused the same way and the running ones are interrupted with [`Interruption::Shutdown`]. `then` runs, on a
    /// worker, once every slot is free (at once when none is held). Also after a stop that finished: a request admitted
    /// since is interrupted.
    pub fn force(&self, then: impl FnOnce() + Send + 'static) {
        self.shared.post(Command::Force(Box::new(then)));
    }

    /// Forces admission and reports once the interruption and waiting refusals have been delivered.
    /// Running entries may still hold their slots.
    pub(crate) fn force_delivered(&self, then: impl FnOnce() + Send + 'static) {
        self.shared.post(Command::ForceDelivered(Box::new(then)));
    }

    /// Records the counts in `signal` and notifies it each time a turn left new [`counts`](Admission::counts); the first signal given is kept.
    #[cfg(any(test, feature = "test-support"))]
    pub fn notify_on(&self, signal: Arc<Signal>) {
        drop(self.shared.signal.set(signal));
    }

    /// How many entries run and wait, as the last turn left them.
    pub fn counts(&self) -> Counts {
        Counts {
            active: self.shared.active.load(Ordering::Acquire),
            waiting: self.shared.waiting.load(Ordering::Acquire),
        }
    }
}
