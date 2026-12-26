//! The copies of a held weight into its staging slot, ahead of the stage that reads it: from the pinned host arena, or
//! from the disk window the artifact was read into.

use std::fmt;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use euhedral_graph::{GateRef, Marker, Stage, StageCx, StageError, Submitted, Timeline};
use euhedral_inference_cuda::{DevicePtr, HostWeightsArena, KernelOps, PinnedBuffer};

use super::{DenseQuantum, Launch, await_failed, fatal, run_stage};
use crate::frames::{Kind, Task, transition};
use crate::residency::disk::{Claimed, DiskError, DiskReader, DiskUse, FailHandle};
use crate::tasks::Tasks;
use euhedral_inference_model::residency::offload::WindowGeometry;
use euhedral_inference_runtime::Handoff;

/// Copies one weight from the pinned host arena into a staging slot.
///
/// The stage reads nothing of the quantum: it is ordered by the plan's edges alone, behind the stage that last read
/// the slot and ahead of the one that reads the weight. It never joins a captured graph, as a staged plan's views are
/// not captured.
pub struct WeightTransfer {
    name: String,
    source: Option<Arc<HostWeightsArena>>,
    offset: u64,
    bytes: u64,
    destination: DevicePtr,
}

impl WeightTransfer {
    /// The copy of `bytes` bytes at `offset` of `source` to `destination`. A transfer of a plan over described weights
    /// has no `source` and fails when it runs.
    pub fn new(
        name: String,
        source: Option<Arc<HostWeightsArena>>,
        offset: u64,
        bytes: u64,
        destination: DevicePtr,
    ) -> Self {
        Self {
            name,
            source,
            offset,
            bytes,
            destination,
        }
    }

    /// The bytes the stage copies.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The slot the stage fills.
    pub fn destination(&self) -> DevicePtr {
        self.destination
    }
}

impl fmt::Debug for WeightTransfer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WeightTransfer")
            .field("name", &self.name)
            .field("offset", &self.offset)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Launch for WeightTransfer {
    fn launch(&self, _quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let source = self
            .source
            .as_ref()
            .ok_or_else(|| fatal(format!("{} has no host arena to be staged from", self.name)))?;
        let offset = usize::try_from(self.offset).map_err(fatal)?;
        let bytes = usize::try_from(self.bytes).map_err(fatal)?;
        // SAFETY: the stage holds the arena, which is only read once the model is loaded, so its bytes in the range
        // stay unmodified; the plan orders the copy behind the last read of the slot and ahead of the next, so no
        // other copy writes the slot meanwhile.
        unsafe { kernels.copy_host_weights_to_device(self.destination, source, offset, bytes) }.map_err(fatal)
    }
}

super::eager!(WeightTransfer);

/// What a ledger tells the disk reader.
pub(crate) trait Release {
    /// The copy of `ticket` out of window slot `slot` ended (or never began): the slot may be read into again.
    fn slot_freed(&self, slot: usize, ticket: u64);
    /// `ticket` reads no more.
    fn abandon(&self, ticket: u64);
}

impl Release for DiskReader {
    fn slot_freed(&self, slot: usize, ticket: u64) {
        DiskReader::slot_freed(self, slot, ticket);
    }

    fn abandon(&self, ticket: u64) {
        DiskReader::abandon(self, ticket);
    }
}

/// The use has not reached its stage's gate.
const FRESH: u8 = 0;
/// The stage asked for the use's read: the slot may be, or become, the copy's.
const ATTEMPTED: u8 = 1;
/// The copy is queued: its completion frees the slot.
const SUBMITTED: u8 = 2;
/// The slot was handed back.
const FREED: u8 = 3;

/// What one quantum owes the disk reader: for each of its disk uses, whether its window slot may be the quantum's, so
/// that every slot a read handed to the quantum goes back exactly once, by the completion of the copy that read it or,
/// for a copy that never ran, when the quantum ends.
#[derive(Debug)]
pub struct DiskLedger {
    ticket: u64,
    /// The window slot of each use, in use order.
    windows: Box<[usize]>,
    states: Box<[AtomicU8]>,
    /// Why a read of the quantum failed, set before the copy that would have read the bytes is released.
    failure: OnceLock<String>,
    /// Set once the quantum's stages ended without all of their copies.
    ended: AtomicBool,
}

impl DiskLedger {
    fn new(ticket: u64, windows: Box<[usize]>) -> DiskLedger {
        let states = windows.iter().map(|_| AtomicU8::new(FRESH)).collect();
        DiskLedger {
            ticket,
            windows,
            states,
            failure: OnceLock::new(),
            ended: AtomicBool::new(false),
        }
    }

    /// The quantum's number at the reader.
    pub fn ticket(&self) -> u64 {
        self.ticket
    }

    /// Why a read of the quantum failed, if one did.
    pub fn failure(&self) -> Option<&str> {
        self.failure.get().map(String::as_str)
    }

    fn fail(&self, why: String) {
        let _ = self.failure.set(why);
    }

    fn attempt(&self, use_index: usize) {
        self.states[use_index].store(ATTEMPTED, Ordering::SeqCst);
    }

    fn submitted(&self, use_index: usize) {
        self.states[use_index].store(SUBMITTED, Ordering::SeqCst);
    }

    /// The copy of `use_index` ended: its slot goes back.
    fn freed(&self, use_index: usize, release: &dyn Release) {
        if self.states[use_index]
            .compare_exchange(SUBMITTED, FREED, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            release.slot_freed(self.windows[use_index], self.ticket);
            // A use behind it that never ran may have waited for this slot.
            if self.ended.load(Ordering::SeqCst) {
                self.sweep(release);
            }
        }
    }

    /// The quantum's stages ended: what it never copied is not read. Once.
    pub(crate) fn end(&self, release: &dyn Release) {
        if !self.ended.swap(true, Ordering::SeqCst) {
            release.abandon(self.ticket);
            self.sweep(release);
        }
    }

    /// Hands back the slot of each use whose stage asked for it and never queued the copy, as soon as no earlier copy
    /// of the same slot is still to end: the reader frees a slot only for the ticket that holds it, so a free sent ahead
    /// of an earlier copy of the same ticket would free the slot under that copy.
    fn sweep(&self, release: &dyn Release) {
        for use_index in 0..self.states.len() {
            if self.states[use_index].load(Ordering::SeqCst) == ATTEMPTED
                && !self.behind_a_copy(use_index)
                && self.states[use_index]
                    .compare_exchange(ATTEMPTED, FREED, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            {
                release.slot_freed(self.windows[use_index], self.ticket);
            }
        }
    }

    fn behind_a_copy(&self, use_index: usize) -> bool {
        (0..use_index).any(|earlier| {
            self.windows[earlier] == self.windows[use_index] && self.states[earlier].load(Ordering::SeqCst) == SUBMITTED
        })
    }
}

/// The disk side of a run: the reader and the window it reads into, the order quanta register their reads in, and where
/// a copy's completion is told.
pub struct DiskTier {
    reader: DiskReader,
    /// The pinned memory the copies read and where their completions are told; `None` for a tier that only registers
    /// (host tests).
    copies: Option<Copies>,
    writes: AtomicUsize,
    geometry: WindowGeometry,
    /// The next ticket: taken as a quantum registers, so tickets grow with the order quanta start in.
    next: AtomicU64,
}

/// What a tier's copies need: the window they read and the tasks that give a slot back.
struct Copies {
    window: Arc<PinnedBuffer>,
    tasks: Arc<Tasks>,
}

impl fmt::Debug for DiskTier {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DiskTier")
            .field("geometry", &self.geometry)
            .finish_non_exhaustive()
    }
}

impl DiskTier {
    /// The tier over `reader`, whose reads land in `window`; a copy's completion is told through `tasks`.
    pub fn new(
        reader: DiskReader,
        window: Arc<PinnedBuffer>,
        geometry: WindowGeometry,
        tasks: Arc<Tasks>,
    ) -> Arc<DiskTier> {
        Arc::new(DiskTier {
            reader,
            copies: Some(Copies { window, tasks }),
            writes: AtomicUsize::new(0),
            geometry,
            next: AtomicU64::new(0),
        })
    }

    /// A tier with no window behind it: plans and quanta register their reads, and no copy can run.
    pub fn detached(reader: DiskReader, geometry: WindowGeometry) -> Arc<DiskTier> {
        Arc::new(DiskTier {
            reader,
            copies: None,
            writes: AtomicUsize::new(0),
            geometry,
            next: AtomicU64::new(0),
        })
    }

    /// The window's slots.
    pub fn geometry(&self) -> WindowGeometry {
        self.geometry
    }

    /// The reader, as what a ledger tells.
    pub(crate) fn reader(&self) -> &DiskReader {
        &self.reader
    }

    /// Registers the reads of a quantum that is about to start, with the next ticket. Called from the one place that
    /// starts quanta, one quantum at a time, so tickets and the reader's queues follow the order quanta start in.
    /// `kill` is the flag that stops the quantum: setting it ends the ticket ([`DiskTier::killed`]).
    pub fn register(&self, uses: &[DiskUse], kill: &Arc<AtomicBool>) -> Result<Arc<DiskLedger>, DiskError> {
        let ticket = self.next.fetch_add(1, Ordering::SeqCst);
        let windows = uses.iter().map(|use_| use_.slot).collect();
        let ledger = Arc::new(DiskLedger::new(ticket, windows));
        let told = Arc::clone(&ledger);
        let fail: FailHandle = Arc::new(move |why| told.fail(why));
        self.reader.enqueue(ticket, uses.to_vec(), fail)?;
        self.reader.watch(ticket, Arc::clone(kill));
        Ok(ledger)
    }

    /// `kill` was set: the quanta it stops read no more.
    pub fn killed(&self, kill: &Arc<AtomicBool>) {
        self.reader.killed(kill);
    }

    /// Stops reading: the hand-off is sent once no read is in flight. Free the window only after every quantum retired
    /// as well.
    pub fn close(&self) -> Arc<Handoff<()>> {
        self.reader.close()
    }

    /// Whether every disk copy positively retired before its device staging allocation may be freed.
    pub(crate) fn writes_retired(&self) -> bool {
        self.writes.load(Ordering::Acquire) == 0
    }

    fn enqueue_copy<T>(
        &self,
        ledger: &DiskLedger,
        use_index: usize,
        enqueue: impl FnOnce() -> Result<(), T>,
    ) -> Result<(), T> {
        self.writes.fetch_add(1, Ordering::AcqRel);
        match enqueue() {
            Ok(()) => {
                ledger.submitted(use_index);
                Ok(())
            }
            Err(error) => {
                self.writes.fetch_sub(1, Ordering::AcqRel);
                Err(error)
            }
        }
    }

    /// Gives the window slot back only after its write is confirmed.
    fn free_after(self: &Arc<Self>, marker: Marker, window_slot: usize, ledger: &Arc<DiskLedger>, use_index: usize) {
        let Some(copies) = &self.copies else {
            return;
        };
        let tasks = Arc::clone(&copies.tasks);
        let window = Arc::clone(&copies.window);
        copies.tasks.after(
            marker,
            self.retirement_frame(
                window_slot,
                ledger,
                use_index,
                move || tasks.confirmed(marker),
                move || mem::forget(window),
            ),
        );
    }

    fn retirement_frame(
        self: &Arc<Self>,
        window_slot: usize,
        ledger: &Arc<DiskLedger>,
        use_index: usize,
        confirmed: impl Fn() -> bool + Send + 'static,
        quarantine_window: impl FnOnce() + Send + 'static,
    ) -> Task {
        let tier = Arc::clone(self);
        let ledger = Arc::clone(ledger);
        transition(
            Kind::DiskCopy,
            window_slot,
            confirmed,
            |confirmed| confirmed(),
            move |confirmed, retired| {
                if retired.unwrap_or_else(confirmed) {
                    tier.writes.fetch_sub(1, Ordering::AcqRel);
                    ledger.freed(use_index, &tier.reader);
                } else {
                    ledger.fail(format!(
                        "the disk copy from window slot {window_slot} was not confirmed"
                    ));
                    quarantine_window();
                }
            },
        )
    }
}

/// Copies one weight out of the disk window into a staging slot, once the read that fills the window slot is in.
///
/// Its gate is taken when its last edge arrives ([`Stage::pass_gate`]): the reader releases it when the read has
/// arrived, so the copy is queued only when the bytes are there and nothing on the device waits for the host. The copy's
/// marker completion gives the window slot back; a copy that never ran gives it back when the quantum ends.
pub struct DiskTransfer {
    name: String,
    tier: Arc<DiskTier>,
    /// This use's place among the view's disk uses.
    use_index: usize,
    window_slot: usize,
    /// Where the payload starts in the window: its slot's start and the lead of the aligned read.
    window_offset: u64,
    bytes: u64,
    destination: DevicePtr,
}

impl DiskTransfer {
    /// The copy of `use_`'s payload from its window slot to `destination`, the `use_index`th disk use of its view.
    pub fn new(tier: Arc<DiskTier>, use_: &DiskUse, use_index: usize, destination: DevicePtr) -> Self {
        Self {
            name: use_.name.clone(),
            window_offset: use_.slot as u64 * tier.geometry.slot_bytes + use_.lead(),
            window_slot: use_.slot,
            tier,
            use_index,
            bytes: use_.bytes,
            destination,
        }
    }

    /// The bytes the stage copies.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// The window slot the stage reads.
    pub fn window_slot(&self) -> usize {
        self.window_slot
    }
}

impl fmt::Debug for DiskTransfer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DiskTransfer")
            .field("name", &self.name)
            .field("use", &self.use_index)
            .field("window_slot", &self.window_slot)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Launch for DiskTransfer {
    fn launch(&self, quantum: &DenseQuantum, kernels: &mut dyn KernelOps) -> Result<(), StageError> {
        let copies = self
            .tier
            .copies
            .as_ref()
            .ok_or_else(|| fatal(format!("{} has no disk window to be copied from", self.name)))?;
        let offset = usize::try_from(self.window_offset).map_err(fatal)?;
        let bytes = usize::try_from(self.bytes).map_err(fatal)?;
        let ledger = self.admit(quantum.disk.as_ref())?;
        self.tier
            .enqueue_copy(ledger, self.use_index, || {
                // SAFETY: the stage owns its window slot and the staging dependency protects the destination.
                unsafe { kernels.copy_upload_to_device(self.destination, &copies.window, offset, bytes) }
            })
            .map_err(fatal)
    }
}

impl DiskTransfer {
    /// The copy's claim on its window slot: `true` when the bytes are in and the stage may be published; otherwise the
    /// gate is the reader's (released when they arrive, failed when they never will) or already failed. A quantum with
    /// no ledger had no reads registered: its gate fails.
    fn claim(&self, ledger: Option<&DiskLedger>, gate: GateRef<'_>) -> bool {
        let Some(ledger) = ledger else {
            gate.hold().fail(fatal(format!(
                "{} was started with no disk reads registered",
                self.name
            )));
            return false;
        };
        ledger.attempt(self.use_index);
        match self.tier.reader.claim(self.window_slot, ledger.ticket, || gate.hold()) {
            Claimed::Ready => true,
            Claimed::Held => false,
        }
    }

    /// The ledger the copy may run under: refused when none was registered, or when a read of the quantum failed, as
    /// the copy would move bytes that are not the weights.
    fn admit<'a>(&self, ledger: Option<&'a Arc<DiskLedger>>) -> Result<&'a Arc<DiskLedger>, StageError> {
        let ledger = ledger.ok_or_else(|| fatal(format!("{} was started with no disk reads registered", self.name)))?;
        if let Some(why) = ledger.failure() {
            return Err(fatal(why));
        }
        Ok(ledger)
    }

    /// The quantum's stages ended: what it never copied is not read, and the slots it holds go back.
    fn ended(&self, ledger: Option<&DiskLedger>) {
        if let Some(ledger) = ledger {
            ledger.end(&self.tier.reader);
        }
    }

    /// The copy was queued, ending at `marker` (`None`: it ended already): its window slot goes back when it has.
    fn queued(&self, ledger: &Arc<DiskLedger>, marker: Option<Marker>) {
        ledger.submitted(self.use_index);
        match marker {
            Some(marker) => self.tier.free_after(marker, self.window_slot, ledger, self.use_index),
            None => ledger.freed(self.use_index, &self.tier.reader),
        }
    }
}

impl Stage<DenseQuantum> for DiskTransfer {
    fn pass_gate(&self, quantum: &DenseQuantum, gate: GateRef<'_>) -> bool {
        self.claim(quantum.disk.as_deref(), gate)
    }

    fn run(&self, quantum: &DenseQuantum, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        let ledger = self.admit(quantum.disk.as_ref())?;
        let submitted = run_stage(self, quantum, cx)?;
        self.queued(ledger, submitted.marker);
        Ok(submitted)
    }

    fn abandoned(&self, quantum: &DenseQuantum, home: Option<&(dyn Timeline + 'static)>) {
        await_failed(quantum, home);
        self.ended(quantum.disk.as_deref());
    }
}

#[cfg(test)]
#[allow(
    clippy::disallowed_types,
    reason = "the fake port and the recording release are shared between the test and the closures the reader is given"
)]
#[path = "../../tests/unit/stages/transfer.rs"]
mod tests;
