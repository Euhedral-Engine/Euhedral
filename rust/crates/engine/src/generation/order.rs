//! The workspace's owner: the one place that decides what a quantum starts behind.
//!
//! A workspace's buffers are reused layer after layer inside a quantum, so the quanta that use one run one at a time.
//! Each sequence uses one workspace slot, fixed when the owner is made, and everything below holds for each slot on its
//! own: the sequences of different slots never wait for one another, and the passes form among the sequences of one
//! slot. A quantum therefore starts behind two quanta (two [`ExternalEdge`]s of the executor):
//!
//! - **the last on the slot's workspace**, whatever sequence it belongs to, so that no two quanta use the buffers at
//!   once;
//! - **its own sequence's last**, the quantum before it in its chain, whose selection it takes as its token.
//!
//! With one sequence they are the same quantum and the edge set is the chain's: one edge, to the quantum before it.
//! Work that touches only a sequence's state (`on_workspace` false) takes only the second edge.
//!
//! **Who runs it.** The owner sits in a [`Mailbox`], like a sequence's owner: a sequence's owner posts an admission and
//! drives. With the claim free (always, with one active sequence) the start runs inline in the same turn; otherwise it
//! is a deferred operation, which whoever next takes the claim runs, after the operations posted before it. Nothing
//! waits. Admissions of one sequence are posted by one owner, serially, so they start in post order. No frame of this
//! path is ordered in the pool: the frames that drive the mailbox are unordered (random routing hash), and the order
//! that matters is carried by the mailbox's operations queue and the owners' inboxes, which keep each poster's order.
//! A hash shared by two sequences' frames would let one sequence's stalled head hold the other back.
//!
//! **What holds what.** A [`Launch::Started`] pins its quantum: the quantum retires only once every clone of it is
//! dropped. The owner keeps the clones of the quanta that something may still start behind, and nothing else:
//!
//! - an admission with `more` set says the sequence admits another behind it; the owner keeps it as the sequence's last
//!   (and, on the workspace, as the workspace's last);
//! - an admission without it, or [`release`](WorkspaceOwner::release) of a sequence, says the chain ends: the pins are
//!   dropped so that the quantum can retire. A quantum that is the workspace's last then has nothing to be started
//!   behind, so the owner **gates** the workspace on it: admissions that use the workspace wait in the owner, in order,
//!   until [`Order::retired`] tells it that quantum retired, and then start with no edge to it (a retired quantum has
//!   finished on the device). Admissions that touch only another sequence's state do not wait for it.
//!
//! **A job never starts ahead of its own sequence's last device work.** A sequence's last job whose chain ended is no
//! longer pinned, and may still be running: whatever is admitted for the sequence next (a quantum, or work that touches
//! only its state, such as a prefix-cache copy) waits in the owner until that job retired ([`Order::retired`]), and then
//! starts with no edge to it. This holds whether or not the job was on the workspace, and whichever sequence's work
//! the workspace is gated on.
//!
//! The gate costs nothing on the path of one sequence: its next admission follows the retirement of the last quantum.

use std::collections::VecDeque;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use euhedral_data_structures::queues::{Consumer, MpscQueue, Single};

use super::mailbox::{Mailbox, Spawn, Turn};
use crate::pass_assembler::{PassAssembler, PassOffer, PassStatistics};
use crate::prefix::CopyJob;
use crate::quantum::{Executor, StartError, Started};
use crate::stages::DenseQuantum;
use euhedral_inference_model::state::SequenceId;
use euhedral_inference_runtime::Handoff;

/// What stands for "no quantum is gated on".
const NONE: u64 = u64::MAX;

/// Messages of the workspace's owner posted to its inbox.
const INBOX_CHUNK: usize = 4;

/// What the owner starts quanta with.
pub(crate) trait Launch: Send + Sync + 'static {
    /// What is started.
    type Job: Send + 'static;
    /// A started job, which pins it until dropped.
    type Started: Clone + Send + 'static;

    /// The job's own number, distinct for every job.
    fn serial(job: &Self::Job) -> u64;

    /// `kill`, a flag passed to `start`, was set: what waits for something of its own can give up.
    fn killed(&self, _kill: &Arc<AtomicBool>) {}

    /// The number of the job `started` started.
    fn serial_of(started: &Self::Started) -> u64;

    /// Starts `job` behind each of `after` (a job refused, or one that does not start, is dropped).
    fn start(
        &self,
        job: Self::Job,
        kill: Arc<AtomicBool>,
        after: &[&Self::Started],
    ) -> Result<Self::Started, StartError>;

    /// The rows `job` takes in a pass.
    fn rows(job: &Self::Job) -> usize;

    /// The class of passes `job` can join: jobs of different classes never share a pass.
    fn class(job: &Self::Job) -> u64;

    /// Whether `members` (a sequence and the job it offered each) can run as one pass: what the pass would refuse,
    /// found without consuming them.
    fn batchable(&self, members: &[(SequenceId, &Self::Job)]) -> bool;

    /// Starts `members` (a sequence, the job it offered and the flag its request is cancelled by, each) as one job
    /// behind each of `after`. `kill` cancels the whole job's reads of the disk window that have not begun: the pass sets it once every member is
    /// cancelled, never for one. A started job runs to its end and is discarded.
    fn start_pass(
        &self,
        members: Vec<(SequenceId, Self::Job, Arc<AtomicBool>)>,
        kill: Arc<AtomicBool>,
        after: &[&Self::Started],
    ) -> Result<Self::Started, StartError>;
}

/// What an [`Executor`] starts: a quantum, or one of the prefix cache's copy jobs.
pub(crate) enum Job {
    DenseQuantum(Box<DenseQuantum>),
    Copy(CopyJob),
}

impl From<DenseQuantum> for Job {
    fn from(quantum: DenseQuantum) -> Job {
        Job::DenseQuantum(Box::new(quantum))
    }
}

impl From<CopyJob> for Job {
    fn from(job: CopyJob) -> Job {
        Job::Copy(job)
    }
}

impl Launch for Executor {
    type Job = Job;
    type Started = Started;

    fn serial(job: &Job) -> u64 {
        match job {
            Job::DenseQuantum(quantum) => quantum.id(),
            Job::Copy(copy) => copy.serial(),
        }
    }

    fn serial_of(started: &Started) -> u64 {
        started.serial
    }

    fn killed(&self, kill: &Arc<AtomicBool>) {
        Executor::killed(self, kill);
    }

    fn start(&self, job: Job, kill: Arc<AtomicBool>, after: &[&Started]) -> Result<Started, StartError> {
        match job {
            Job::DenseQuantum(quantum) => {
                if let Some(segment) = quantum.unplaced() {
                    return Err(StartError::NoPlace {
                        serial: quantum.id(),
                        segment,
                    });
                }
                Executor::start(self, *quantum, kill, after)
            }
            Job::Copy(copy) => {
                if !copy.has_place() {
                    return Err(StartError::NoPlace {
                        serial: copy.serial(),
                        segment: 0,
                    });
                }
                self.start_copy(copy, after)
            }
        }
    }

    fn rows(job: &Job) -> usize {
        match job {
            Job::DenseQuantum(quantum) => quantum.rows(),
            Job::Copy(_) => 0,
        }
    }

    fn class(job: &Job) -> u64 {
        match job {
            Job::DenseQuantum(quantum) => quantum.pass_class(),
            Job::Copy(_) => 0,
        }
    }

    fn batchable(&self, members: &[(SequenceId, &Job)]) -> bool {
        let quanta: Option<Vec<(&DenseQuantum, SequenceId)>> = members
            .iter()
            .map(|(sequence, job)| match job {
                Job::DenseQuantum(quantum) => Some((&**quantum, *sequence)),
                Job::Copy(_) => None,
            })
            .collect();
        quanta.is_some_and(|quanta| DenseQuantum::check_batch(&quanta).is_ok())
    }

    fn start_pass(
        &self,
        members: Vec<(SequenceId, Job, Arc<AtomicBool>)>,
        kill: Arc<AtomicBool>,
        after: &[&Started],
    ) -> Result<Started, StartError> {
        let mut quanta = Vec::with_capacity(members.len());
        for (sequence, job, cancel) in members {
            match job {
                Job::DenseQuantum(quantum) => quanta.push((sequence, *quantum, cancel)),
                Job::Copy(_) => return Err(StartError::Batch("a copy job is not part of a pass".to_string())),
            }
        }
        Executor::start_batch(self, quanta, kill, after)
    }
}

/// Tells a sequence's owner that the quantum numbered `.0` did not start, and why.
pub(crate) type Reply = Box<dyn Fn(u64, StartError) + Send + Sync>;

/// What the workspace's owner is told besides admissions.
pub(crate) enum Message {
    /// The quantum with this number retired.
    Retired(u64),
}

/// An admission that waits for the workspace.
enum Item<L: Launch> {
    Start(Start<L>),
    Release(SequenceId),
}

struct Start<L: Launch> {
    sequence: SequenceId,
    launcher: Arc<L>,
    job: L::Job,
    kill: Arc<AtomicBool>,
    on_workspace: bool,
    more: bool,
    /// The job is a pass of one, whose retirement the assembler awaits.
    pass: bool,
}

/// A step a sequence's owner offered for a pass: it runs when the assembler forms a pass of it, alone or with others.
struct Offer<L: Launch> {
    sequence: SequenceId,
    launcher: Arc<L>,
    job: L::Job,
    /// The flag the sequence's request is cancelled by.
    kill: Arc<AtomicBool>,
    rows: usize,
    /// The class of passes the step can join.
    class: u64,
}

impl<L: Launch> PassOffer for Offer<L> {
    fn sequence(&self) -> SequenceId {
        self.sequence
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn class(&self) -> u64 {
        self.class
    }
}

/// How many rows and sequences a pass holds at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassCaps {
    pub(crate) rows: usize,
    pub(crate) parts: usize,
}

impl PassCaps {
    /// The caps of a pass, refused when either is zero (the assembler cannot form a pass of nothing).
    pub(crate) fn new(rows: usize, parts: usize) -> Result<PassCaps, String> {
        if rows == 0 || parts == 0 {
            return Err(format!("a pass of {rows} rows and {parts} sequences holds nothing"));
        }
        Ok(PassCaps { rows, parts })
    }
}

#[derive(Debug, Default)]
struct Counters {
    passes: AtomicU64,
    rows: AtomicU64,
    segments: AtomicU64,
    batched: AtomicU64,
}

impl Counters {
    fn count(&self, rows: usize, segments: usize) {
        self.passes.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(rows as u64, Ordering::Relaxed);
        self.segments.fetch_add(segments as u64, Ordering::Relaxed);
        if segments > 1 {
            self.batched.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn read(&self) -> PassStatistics {
        PassStatistics {
            passes: self.passes.load(Ordering::Relaxed),
            rows: self.rows.load(Ordering::Relaxed),
            segments: self.segments.load(Ordering::Relaxed),
            batched: self.batched.load(Ordering::Relaxed),
        }
    }
}

/// A pass in flight: its members and the flag each is cancelled by, and the flag that stops the whole job when it is
/// one job of several members.
struct Flight<L: Launch> {
    members: Vec<(SequenceId, Arc<AtomicBool>)>,
    kill: Option<Arc<AtomicBool>>,
    /// Told when `kill` is set, so work that waits on the flag can give up.
    launcher: Arc<L>,
}

impl<L: Launch> Flight<L> {
    /// Stops the job once every member is cancelled, never for one.
    fn reevaluate(&self) {
        if let Some(kill) = &self.kill
            && self.members.iter().all(|(_, cancel)| cancel.load(Ordering::Acquire))
            && !kill.swap(true, Ordering::AcqRel)
        {
            self.launcher.killed(kill);
        }
    }
}

impl<L: Launch> Item<L> {
    fn sequence(&self) -> SequenceId {
        match self {
            Item::Start(start) => start.sequence,
            Item::Release(sequence) => *sequence,
        }
    }

    fn on_workspace(&self) -> bool {
        matches!(self, Item::Start(start) if start.on_workspace)
    }

    fn is_pass(&self) -> bool {
        matches!(self, Item::Start(start) if start.pass)
    }

    /// The number of the job a start admits.
    fn serial(&self) -> Option<u64> {
        match self {
            Item::Start(start) => Some(L::serial(&start.job)),
            Item::Release(_) => None,
        }
    }
}

/// A pinned quantum and the sequence it belongs to.
struct Held<S> {
    sequence: SequenceId,
    started: S,
}

/// The workspace's owner. See the module documentation.
pub(crate) struct WorkspaceOwner<L: Launch> {
    inbox: Consumer<Message, Single>,
    replies: Arc<[Reply]>,
    /// The workspaces' order, by slot.
    slots: Vec<Slot<L>>,
    /// The `draining` of each slot, for the owners that tell a quantum retired.
    gates: Arc<[AtomicU64]>,
    /// The slot each sequence's quanta use.
    slot_of: Arc<[usize]>,
    /// Each sequence's last quantum, while the sequence may admit another behind it.
    last_of: Vec<Option<L::Started>>,
    /// Each sequence's last job whose chain ended and whose retirement is not told yet: nothing of the sequence starts
    /// before it.
    ended: Vec<Option<u64>>,
    /// `ended`, for the owners that tell a job retired.
    ended_gate: Arc<[AtomicU64]>,
    counters: Arc<Counters>,
}

/// The order of one workspace: what starts behind what on its buffers. The slots are independent of one another.
struct Slot<L: Launch> {
    /// The last quantum on the workspace, while something may still start behind it.
    last: Option<Held<L::Started>>,
    /// The quantum whose retirement the workspace waits for (see the module documentation).
    draining: Option<u64>,
    /// Admissions that wait for the gate, in post order.
    waiting: VecDeque<Item<L>>,
    /// The verifications offered for a pass, and the rule that forms passes of them.
    assembler: PassAssembler<Offer<L>>,
    /// The passes in flight, by the number of the job each started.
    flights: Vec<(u64, Flight<L>)>,
}

impl<L: Launch> Slot<L> {
    fn new(caps: &PassCaps) -> Slot<L> {
        Slot {
            last: None,
            draining: None,
            waiting: VecDeque::new(),
            assembler: PassAssembler::new(caps.rows, caps.parts),
            flights: Vec::new(),
        }
    }
}

impl<L: Launch> WorkspaceOwner<L> {
    fn new(
        inbox: Consumer<Message, Single>,
        replies: Arc<[Reply]>,
        gates: Arc<[AtomicU64]>,
        slot_of: Arc<[usize]>,
        ended_gate: Arc<[AtomicU64]>,
        caps: &PassCaps,
        counters: Arc<Counters>,
    ) -> WorkspaceOwner<L> {
        WorkspaceOwner {
            slots: gates.iter().map(|_| Slot::new(caps)).collect(),
            gates,
            slot_of,
            counters,
            inbox,
            ended: vec![None; replies.len()],
            ended_gate,
            last_of: (0..replies.len()).map(|_| None).collect(),
            replies,
        }
    }

    /// The slot `sequence`'s quanta use: below the slot count, which [`Order::new`] checked, for each sequence it was
    /// given.
    fn slot(&self, sequence: SequenceId) -> usize {
        self.slot_of[sequence.0]
    }

    /// Starts `job` of `sequence` behind the sequence's last quantum and, with `on_workspace`, the workspace's. `more`
    /// says the sequence admits another quantum behind this one before it may retire; without it nothing is kept.
    /// A job that cannot start now is the error returned; one that waits and then cannot start is told to the sequence's
    /// owner, with its number. Either way the sequence's pins are let go when `more` is not set.
    pub(crate) fn admit(
        &mut self,
        sequence: SequenceId,
        launcher: Arc<L>,
        job: L::Job,
        kill: Arc<AtomicBool>,
        on_workspace: bool,
        more: bool,
    ) -> Result<(), StartError> {
        self.take_in();
        let item = Item::Start(Start {
            sequence,
            launcher,
            job,
            kill,
            on_workspace,
            more,
            pass: false,
        });
        let slot = self.slot(sequence);
        let started = if self.blocked(&item, &self.slots[slot].waiting) {
            self.slots[slot].waiting.push_back(item);
            Ok(())
        } else {
            self.run(item)
        };
        self.advance();
        started
    }

    /// Offers a verification of `sequence` for a pass. It starts, alone or in a pass with the offers of other sequences,
    /// when the assembler forms the pass and the workspace is free for it; one that cannot start then is told to the
    /// sequence's owner, with its number, as a deferred admission is. An offer the assembler refuses (the sequence has
    /// one pending, or the job has no rows) is the error returned, and nothing of it remains.
    pub(crate) fn offer(
        &mut self,
        sequence: SequenceId,
        launcher: Arc<L>,
        job: L::Job,
        kill: Arc<AtomicBool>,
    ) -> Result<(), StartError> {
        self.settle();
        let rows = L::rows(&job);
        let class = L::class(&job);
        let offer = Offer {
            sequence,
            launcher,
            job,
            kill,
            rows,
            class,
        };
        let slot = self.slot(sequence);
        let offered = self.slots[slot].assembler.offer(offer).map_err(|refusal| {
            // The offer is gone, and so is the chain it ended: nothing starts behind the sequence's last job.
            self.release_now(sequence);
            StartError::Batch(refusal.to_string())
        });
        self.advance();
        offered
    }

    /// `sequence` offers no more steps (its request ended or its next step is not offered): the passes stop waiting for
    /// it. A step it has pending is returned to its owner as not started, and a pass in flight whose members are all
    /// cancelled is stopped.
    pub(crate) fn leave(&mut self, sequence: SequenceId) {
        self.settle();
        let slot = self.slot(sequence);
        if let Some(offer) = self.slots[slot].assembler.leave(sequence) {
            let serial = L::serial(&offer.job);
            self.release_now(sequence);
            self.refuse(sequence, serial, StartError::Withdrawn);
        }
        for (_, flight) in &self.slots[slot].flights {
            flight.reevaluate();
        }
        self.advance();
    }

    /// Takes in what retired, starts what waited for it, and forms the next pass.
    fn settle(&mut self) {
        self.take_in();
        self.flush();
        self.advance();
    }

    /// Whether a pass may start in `slot` now: the workspace is not gated, nothing that starts behind the workspace
    /// waits, and nothing of an offering sequence waits for its own earlier work.
    fn pass_startable(&self, slot: usize) -> bool {
        let slot = &self.slots[slot];
        slot.assembler.pending() > 0
            && slot.draining.is_none()
            && !slot.waiting.iter().any(Item::on_workspace)
            && !slot
                .waiting
                .iter()
                .any(|item| slot.assembler.has_pending(item.sequence()))
            && !self
                .ended
                .iter()
                .enumerate()
                .any(|(sequence, ended)| ended.is_some() && slot.assembler.has_pending(SequenceId(sequence)))
    }

    /// Forms and starts passes in every slot while the rule and the workspace allow one.
    fn advance(&mut self) {
        for slot in 0..self.slots.len() {
            self.advance_slot(slot);
        }
    }

    /// Forms and starts passes of `slot`. A pass that did not start owes no retirement, and the next is asked for at
    /// once.
    fn advance_slot(&mut self, slot: usize) {
        while self.pass_startable(slot) {
            let Some(pass) = self.slots[slot].assembler.next_pass() else {
                return;
            };
            let owed = self.start_pass(slot, pass);
            // The count is always told: a pass that failed to start owes none, and `next_pass` would give nothing again.
            let _ = self.slots[slot].assembler.admitted(owed);
            if owed > 0 {
                return;
            }
        }
    }

    /// Starts a pass and returns the retirements it owes: one for a pass that runs as one job, one for each of the
    /// members that run alone.
    fn start_pass(&mut self, slot: usize, pass: Vec<Offer<L>>) -> usize {
        let batched = pass.len() > 1 && {
            let members: Vec<(SequenceId, &L::Job)> = pass.iter().map(|offer| (offer.sequence, &offer.job)).collect();
            // A launcher that panics when asked cannot batch: the members run alone, each as it would without a pass.
            catch_unwind(AssertUnwindSafe(|| pass[0].launcher.batchable(&members))).unwrap_or(false)
        };
        if !batched {
            return self.start_alone(slot, pass);
        }
        let rows = pass.iter().map(|offer| offer.rows).sum();
        let serials: Vec<(SequenceId, u64)> = pass
            .iter()
            .map(|offer| (offer.sequence, L::serial(&offer.job)))
            .collect();
        let launcher = Arc::clone(&pass[0].launcher);
        let members: Vec<(SequenceId, Arc<AtomicBool>)> = pass
            .iter()
            .map(|offer| (offer.sequence, Arc::clone(&offer.kill)))
            .collect();
        let jobs: Vec<(SequenceId, L::Job, Arc<AtomicBool>)> = pass
            .into_iter()
            .map(|offer| (offer.sequence, offer.job, offer.kill))
            .collect();
        let kill = Arc::new(AtomicBool::new(false));
        let mut after: Vec<&L::Started> = Vec::new();
        let mut seen: Vec<u64> = Vec::new();
        let edges = members
            .iter()
            .filter_map(|(sequence, _)| self.last_of.get(sequence.0).and_then(Option::as_ref))
            .chain(self.slots[slot].last.as_ref().map(|held| &held.started));
        for started in edges {
            let serial = L::serial_of(started);
            if !seen.contains(&serial) {
                seen.push(serial);
                after.push(started);
            }
        }
        let launched = catch_unwind(AssertUnwindSafe(|| {
            launcher.start_pass(jobs, Arc::clone(&kill), &after)
        }));
        drop(after);
        match launched.unwrap_or(Err(StartError::Panicked)) {
            Ok(started) => {
                let serial = L::serial_of(&started);
                for (sequence, _) in &members {
                    self.mark_ended(*sequence, serial);
                    if let Some(own) = self.last_of.get_mut(sequence.0) {
                        *own = None;
                    }
                }
                self.gate_on(slot, serial);
                self.counters.count(rows, members.len());
                let flight = Flight {
                    members,
                    kill: Some(kill),
                    launcher,
                };
                flight.reevaluate();
                self.slots[slot].flights.push((serial, flight));
                1
            }
            Err(error) => {
                let why = error.to_string();
                for (sequence, serial) in serials {
                    self.release_now(sequence);
                    self.refuse(sequence, serial, StartError::Batch(why.clone()));
                }
                0
            }
        }
    }

    /// Runs the members of a pass one after the other, each as it would run with no pass: the first now, the others
    /// when the one before retired. Returns the retirements owed.
    fn start_alone(&mut self, slot: usize, pass: Vec<Offer<L>>) -> usize {
        let mut owed = 0;
        for offer in pass {
            let (sequence, serial) = (offer.sequence, L::serial(&offer.job));
            let item = Item::Start(Start {
                sequence,
                launcher: offer.launcher,
                job: offer.job,
                kill: offer.kill,
                on_workspace: true,
                more: false,
                pass: true,
            });
            let queued = if self.blocked(&item, &self.slots[slot].waiting) {
                self.slots[slot].waiting.push_back(item);
                Ok(())
            } else {
                self.run(item)
            };
            match queued {
                Ok(()) => owed += 1,
                Err(error) => self.refuse(sequence, serial, error),
            }
        }
        owed
    }

    /// Pays the retirement a pass owed for `sequence`'s job that will never start.
    fn paid(&mut self, sequence: SequenceId) {
        let slot = self.slot(sequence);
        let _ = self.slots[slot].assembler.retired(&[sequence]);
    }

    /// Ends `sequence`'s chain: nothing will start behind its last quantum, so its pins are dropped and it may retire.
    pub(crate) fn release(&mut self, sequence: SequenceId) {
        self.take_in();
        let item = Item::Release(sequence);
        let slot = self.slot(sequence);
        if self.blocked(&item, &self.slots[slot].waiting) {
            self.slots[slot].waiting.push_back(item);
        } else {
            self.release_now(sequence);
        }
        self.advance();
    }

    /// Leaves `sequence`'s pin allocated for ever: its quanta were abandoned with the owner's accounting lost, and they
    /// must not retire. A quantum that is the workspace's last stays the workspace's last.
    pub(crate) fn forget(&mut self, sequence: SequenceId) {
        if let Some(pin) = self.last_of.get_mut(sequence.0).and_then(Option::take) {
            mem::forget(pin);
        }
    }

    /// Whether `item` has to wait: for its slot's gate, or for an earlier item of the slot that waits and that it must
    /// start behind (`earlier` is the slot's).
    fn blocked(&self, item: &Item<L>, earlier: &VecDeque<Item<L>>) -> bool {
        if matches!(item, Item::Start(_)) && self.ended.get(item.sequence().0).is_some_and(Option::is_some) {
            return true;
        }
        if item.on_workspace() {
            self.slots[self.slot(item.sequence())].draining.is_some() || earlier.iter().any(Item::on_workspace)
        } else {
            earlier.iter().any(|before| before.sequence() == item.sequence())
        }
    }

    fn run(&mut self, item: Item<L>) -> Result<(), StartError> {
        match item {
            Item::Start(start) => self.start(start),
            Item::Release(sequence) => {
                self.release_now(sequence);
                Ok(())
            }
        }
    }

    /// Starts a job. One that does not start (or whose start panics) lets go of its sequence's pins: nothing is kept
    /// for a chain that ends there, whatever `more` said.
    fn start(&mut self, start: Start<L>) -> Result<(), StartError> {
        let Start {
            sequence,
            launcher,
            job,
            kill,
            on_workspace,
            more,
            pass,
        } = start;
        let rows = L::rows(&job);
        let cancel = pass.then(|| Arc::clone(&kill));
        let slot = self.slot(sequence);
        let own = self.last_of.get(sequence.0).and_then(Option::as_ref);
        let shared = self.slots[slot]
            .last
            .as_ref()
            .filter(|_| on_workspace)
            .map(|held| &held.started)
            .filter(|last| Some(L::serial_of(last)) != own.map(L::serial_of));
        // A panic in the launcher is a start that failed: what waits behind this one is still started.
        let launched = catch_unwind(AssertUnwindSafe(|| match (own, shared) {
            (Some(own), Some(shared)) => launcher.start(job, kill, &[own, shared]),
            (Some(only), None) | (None, Some(only)) => launcher.start(job, kill, &[only]),
            (None, None) => launcher.start(job, kill, &[]),
        }));
        match launched.unwrap_or(Err(StartError::Panicked)) {
            Ok(started) => {
                if let Some(cancel) = cancel {
                    self.counters.count(rows, 1);
                    self.slots[slot].flights.push((
                        L::serial_of(&started),
                        Flight {
                            members: vec![(sequence, cancel)],
                            kill: None,
                            launcher: Arc::clone(&launcher),
                        },
                    ));
                }
                self.keep(sequence, started, on_workspace, more);
                Ok(())
            }
            Err(error) => {
                self.release_now(sequence);
                Err(error)
            }
        }
    }

    /// Records a quantum that started: what pins it, and the gate when nothing will start behind it.
    fn keep(&mut self, sequence: SequenceId, started: L::Started, on_workspace: bool, more: bool) {
        if sequence.0 >= self.last_of.len() {
            return;
        }
        let slot = self.slot(sequence);
        if more {
            if on_workspace {
                self.slots[slot].last = Some(Held {
                    sequence,
                    started: started.clone(),
                });
            }
            // The quantum before it is let go here, after the start took its edge.
            self.last_of[sequence.0] = Some(started);
        } else if on_workspace {
            self.mark_ended(sequence, L::serial_of(&started));
            self.gate_on(slot, L::serial_of(&started));
            self.last_of[sequence.0] = None;
        } else {
            // Nothing is kept of it, and the workspace's last, if it is this sequence's, has nothing behind it either.
            self.mark_ended(sequence, L::serial_of(&started));
            self.release_now(sequence);
        }
    }

    /// Records that `sequence`'s last job, numbered `serial`, is no longer pinned: nothing of the sequence starts until
    /// it retired. Set before the pin is dropped, so that it cannot retire first.
    fn mark_ended(&mut self, sequence: SequenceId, serial: u64) {
        if let Some(ended) = self.ended.get_mut(sequence.0) {
            *ended = Some(serial);
            self.ended_gate[sequence.0].store(serial, Ordering::Release);
        }
    }

    fn release_now(&mut self, sequence: SequenceId) {
        let own = self.last_of.get_mut(sequence.0).and_then(Option::take);
        // A job that ended the chain after `own` is the later: it has an edge to `own`, so waiting for it covers it.
        if let Some(serial) = own
            .as_ref()
            .map(L::serial_of)
            .filter(|_| self.ended.get(sequence.0) == Some(&None))
        {
            self.mark_ended(sequence, serial);
        }
        let slot = self.slot(sequence);
        if let Some(serial) = self.slots[slot]
            .last
            .as_ref()
            .filter(|held| held.sequence == sequence)
            .map(|held| L::serial_of(&held.started))
        {
            self.gate_on(slot, serial);
        }
        drop(own);
    }

    /// Gates the workspace of `slot` on the quantum `serial`, which is the workspace's last and is no longer kept. The
    /// gate is set before the pin is dropped, so that the quantum cannot retire before it.
    fn gate_on(&mut self, slot: usize, serial: u64) {
        debug_assert!(self.slots[slot].draining.is_none(), "a gated workspace admits nothing");
        self.slots[slot].draining = Some(serial);
        self.gates[slot].store(serial, Ordering::Release);
        self.slots[slot].last = None;
    }

    fn take_in(&mut self) {
        while let Some(Message::Retired(serial)) = self.inbox.poll() {
            self.retire(serial);
        }
    }

    /// The job `serial` retired: what waited for it may start.
    fn retire(&mut self, serial: u64) {
        for (index, slot) in self.slots.iter_mut().enumerate() {
            if let Some(at) = slot.flights.iter().position(|(started, _)| *started == serial) {
                let (_, flight) = slot.flights.swap_remove(at);
                let members: Vec<SequenceId> = flight.members.iter().map(|(sequence, _)| *sequence).collect();
                let _ = slot.assembler.retired(&members);
            }
            if slot.draining == Some(serial) {
                slot.draining = None;
                self.gates[index].store(NONE, Ordering::Release);
            }
        }
        for (sequence, ended) in self.ended.iter_mut().enumerate() {
            if *ended == Some(serial) {
                *ended = None;
                self.ended_gate[sequence].store(NONE, Ordering::Release);
            }
        }
    }

    /// Starts what waited, in order, as far as each slot's gate lets it.
    fn flush(&mut self) {
        for slot in 0..self.slots.len() {
            self.flush_slot(slot);
        }
    }

    fn flush_slot(&mut self, slot: usize) {
        if self.slots[slot].waiting.is_empty() {
            return;
        }
        let mut kept = VecDeque::new();
        for item in mem::take(&mut self.slots[slot].waiting) {
            if self.blocked(&item, &kept) {
                kept.push_back(item);
                continue;
            }
            let (sequence, serial, pass) = (item.sequence(), item.serial(), item.is_pass());
            if let (Err(error), Some(serial)) = (self.run(item), serial) {
                self.refuse(sequence, serial, error);
                if pass {
                    self.paid(sequence);
                }
            }
        }
        self.slots[slot].waiting = kept;
    }

    fn refuse(&self, sequence: SequenceId, serial: u64, error: StartError) {
        if let Some(reply) = self.replies.get(sequence.0) {
            reply(serial, error);
        }
    }
}

impl<L: Launch> Turn for WorkspaceOwner<L> {
    type Message = Message;
    type Finished = Arc<Handoff<()>>;

    fn turn(&mut self) {
        self.settle();
    }

    fn take_finished(&mut self) -> Vec<Self::Finished> {
        Vec::new()
    }

    /// Whoever waited for the workspace is told its quantum did not start.
    fn abandon(&mut self, _why: &str) -> Vec<Self::Finished> {
        for slot in 0..self.slots.len() {
            for item in mem::take(&mut self.slots[slot].waiting) {
                if let Item::Start(start) = item {
                    let serial = L::serial(&start.job);
                    self.release_now(start.sequence);
                    self.refuse(start.sequence, serial, StartError::Closed);
                    if start.pass {
                        self.paid(start.sequence);
                    }
                }
            }
            for offer in self.slots[slot].assembler.withdraw(|_| true) {
                let serial = L::serial(&offer.job);
                self.release_now(offer.sequence);
                self.refuse(offer.sequence, serial, StartError::Closed);
            }
        }
        Vec::new()
    }

    fn deliver(_finished: Self::Finished) {}

    fn shut(&mut self, idle: Arc<Handoff<()>>) {
        // No request runs here: what waits is started or refused by the turns that follow, and the sequences' owners are
        // what a shutdown ends.
        idle.send(());
    }

    fn into_barrier(finished: Self::Finished) -> Result<Arc<Handoff<()>>, Self::Finished> {
        Ok(finished)
    }

    fn idle(&self) -> bool {
        self.slots
            .iter()
            .all(|slot| slot.waiting.is_empty() && slot.assembler.pending() == 0)
    }
}

/// The workspace's owner, its mailbox, and what the sequences' owners use to reach it.
pub(crate) struct Order<L: Launch> {
    mailbox: Arc<Mailbox<WorkspaceOwner<L>>>,
    /// What each slot's workspace is gated on.
    gates: Arc<[AtomicU64]>,
    /// The slot each sequence's quanta use.
    slot_of: Arc<[usize]>,
    /// Each sequence's last job that ended its chain and has not retired (see [`WorkspaceOwner`]).
    ended: Arc<[AtomicU64]>,
    replies: Arc<[Reply]>,
    /// The input records each sequence has.
    records: usize,
    counters: Arc<Counters>,
}

impl<L: Launch> Debug for Order<L> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("Order").finish_non_exhaustive()
    }
}

impl<L: Launch> Order<L> {
    /// The owner for the sequences `replies` lead to (one for each, by sequence number), each with `records` input
    /// records; `spawn` runs a frame on a worker. `slots` is the workspace slot each sequence uses (one for each, by
    /// sequence number): the quanta of a slot start one behind another, and the slots do not wait for one another. A
    /// sequence's slot never changes. The engine has `workspaces` workspaces, so a slot is below it. A `slots` of another
    /// length than `replies`, and a slot that is not below `workspaces`, are refused.
    pub(crate) fn new(
        replies: Vec<Reply>,
        slots: Vec<usize>,
        workspaces: usize,
        records: usize,
        caps: PassCaps,
        spawn: Spawn,
    ) -> Result<Order<L>, String> {
        if slots.len() != replies.len() {
            return Err(format!(
                "{} workspace slots were given for {} sequences",
                slots.len(),
                replies.len()
            ));
        }
        let queue = MpscQueue::<Message>::new(INBOX_CHUNK);
        let (producer, inbox) = (queue.producer(), queue.consumer());
        if let Some((sequence, slot)) = slots.iter().enumerate().find(|(_, slot)| **slot >= workspaces) {
            return Err(format!(
                "sequence {sequence} uses workspace slot {slot}, but the engine has {workspaces} workspaces"
            ));
        }
        let gates: Arc<[AtomicU64]> = (0..workspaces).map(|_| AtomicU64::new(NONE)).collect();
        let slot_of: Arc<[usize]> = slots.into();
        let replies: Arc<[Reply]> = replies.into();
        let ended: Arc<[AtomicU64]> = (0..replies.len()).map(|_| AtomicU64::new(NONE)).collect();
        let counters = Arc::new(Counters::default());
        let owner = WorkspaceOwner::new(
            inbox,
            Arc::clone(&replies),
            Arc::clone(&gates),
            Arc::clone(&slot_of),
            Arc::clone(&ended),
            &caps,
            Arc::clone(&counters),
        );
        Ok(Order {
            counters,
            mailbox: Arc::new(Mailbox::new(owner, producer, spawn)),
            gates,
            slot_of,
            ended,
            replies,
            records: records.max(1),
        })
    }

    /// The input record of `sequence`'s quantum that takes record `local` of the sequence's own: the sequences' records
    /// follow one another, so that no two sequences' quanta share one.
    pub(crate) fn record(&self, sequence: SequenceId, local: usize) -> usize {
        sequence.0 * self.records + local % self.records
    }

    /// The input records each sequence has.
    pub(crate) fn records(&self) -> usize {
        self.records
    }

    /// Starts `job` (see [`WorkspaceOwner::admit`]): now, if the owner is free, else as an operation the owner runs. Never
    /// waits. A job that cannot start now (also because the owner is closed) is the error returned, so that the caller
    /// admits nothing behind it; one that is deferred and cannot start is told to the sequence's owner.
    pub(crate) fn admit(
        &self,
        sequence: SequenceId,
        launcher: &Arc<L>,
        job: impl Into<L::Job>,
        kill: Arc<AtomicBool>,
        on_workspace: bool,
        more: bool,
    ) -> Result<(), StartError> {
        let job = job.into();
        let serial = L::serial(&job);
        let launcher = Arc::clone(launcher);
        let work = move |owner: &mut WorkspaceOwner<L>| owner.admit(sequence, launcher, job, kill, on_workspace, more);
        match self.mailbox.try_with(work) {
            Ok(Some(started)) => started,
            Ok(None) => Err(StartError::Closed),
            Err(work) => {
                let replies = Arc::clone(&self.replies);
                self.mailbox.defer(move |owner| {
                    let result = match owner {
                        Some(owner) => work(owner),
                        None => Err(StartError::Closed),
                    };
                    if let (Err(error), Some(reply)) = (result, replies.get(sequence.0)) {
                        reply(serial, error);
                    }
                    Vec::new()
                });
                Ok(())
            }
        }
    }

    /// Offers a verification of `sequence` for a pass (see [`WorkspaceOwner::offer`]): now, if the owner is free, else as
    /// an operation the owner runs. Never waits. An offer that cannot be taken now is the error returned; one that is
    /// deferred and cannot be taken is told to the sequence's owner. Whatever happens to the offer after this returns
    /// `Ok`, the sequence's owner is told exactly once: its quantum retires, or it did not start.
    pub(crate) fn offer(
        &self,
        sequence: SequenceId,
        launcher: &Arc<L>,
        job: impl Into<L::Job>,
        kill: Arc<AtomicBool>,
    ) -> Result<(), StartError> {
        let job = job.into();
        let serial = L::serial(&job);
        let launcher = Arc::clone(launcher);
        let work = move |owner: &mut WorkspaceOwner<L>| owner.offer(sequence, launcher, job, kill);
        match self.mailbox.try_with(work) {
            Ok(Some(offered)) => offered,
            Ok(None) => Err(StartError::Closed),
            Err(work) => {
                let replies = Arc::clone(&self.replies);
                self.mailbox.defer(move |owner| {
                    let result = match owner {
                        Some(owner) => work(owner),
                        None => Err(StartError::Closed),
                    };
                    if let (Err(error), Some(reply)) = (result, replies.get(sequence.0)) {
                        reply(serial, error);
                    }
                    Vec::new()
                });
                Ok(())
            }
        }
    }

    /// `sequence` offers no more steps (see [`WorkspaceOwner::leave`]). A pending offer is told back as not started.
    pub(crate) fn leave(&self, sequence: SequenceId) {
        self.mailbox.tell(move |owner| owner.leave(sequence));
    }

    /// Tells the owner the pass numbered `serial` retired, whichever sequences it holds: the passes' bookkeeping goes
    /// before any member's owner learns of it.
    pub(crate) fn pass_retired(&self, serial: u64) {
        self.mailbox.post(Message::Retired(serial));
    }

    /// What the passes did.
    pub(crate) fn statistics(&self) -> PassStatistics {
        self.counters.read()
    }

    /// Ends `sequence`'s chain (see [`WorkspaceOwner::release`]).
    pub(crate) fn release(&self, sequence: SequenceId) {
        self.mailbox.tell(move |owner| owner.release(sequence));
    }

    /// Abandons `sequence`'s pin (see [`WorkspaceOwner::forget`]).
    pub(crate) fn forget(&self, sequence: SequenceId) {
        self.mailbox.tell(move |owner| owner.forget(sequence));
    }

    /// Tells the owner the job numbered `serial` of `sequence` retired; only the job the sequence's workspace is gated on, and the
    /// sequence's own last that ended its chain, matter, and for any other this is two loads.
    pub(crate) fn retired(&self, sequence: SequenceId, serial: u64) {
        let own = self
            .ended
            .get(sequence.0)
            .is_some_and(|ended| ended.load(Ordering::Acquire) == serial);
        let gated = self
            .slot_of
            .get(sequence.0)
            .and_then(|slot| self.gates.get(*slot))
            .is_some_and(|gate| gate.load(Ordering::Acquire) == serial);
        if own || gated {
            self.mailbox.post(Message::Retired(serial));
        }
    }

    /// Takes the owner out for the engine's teardown, which drops what it still pins.
    pub(crate) fn close(&self) -> Option<WorkspaceOwner<L>> {
        self.mailbox.close()
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "the fake launcher logs each start from whichever thread runs it"
)]
#[path = "../../tests/unit/generation/order/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/unit/generation/order.rs"]
mod slot_tests;
