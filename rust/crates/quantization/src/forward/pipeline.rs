//! A layer's pass over every batch of sequences as one `StageGraph` of three kinds of stage:
//!
//! - `Start` runs the batch's head on the main lane;
//! - `Sequence[i]` runs the batch's `i`-th sequence on the slot lane `i`, behind the head: the recurrences or
//!   attention of different sequences overlap on the device;
//! - `Finish` runs the batch's tail on the main lane, behind every sequence.
//!
//! A batch is one quantum. The next batch's `Start` is behind the previous batch's `Finish` through an external edge,
//! so the batches share the main lane's state and the batch buffer in order. Nothing waits on the host: a stage only
//! submits device work, ordered across lanes by markers, and a batch retires once the device is through with it.
//!
//! [`Calls`] are the device-facing calls of the three stages; [`Pipeline`] is the graph over them and
//! [`device::ForwardPipeline`] is that over the layer forward and the card's lanes.
//!
//! The pass ends when its last batch retired: the error of the first failure, or the success after the lanes'
//! sequences were published. A failed batch ends its own run and the later ones are refused at their `Start`, so a
//! failure never stalls the pass; the error reaches the caller only after the device is through with every batch,
//! because that work still reads the caller's buffers.

pub mod device;

#[cfg(test)]
#[path = "../../tests/unit/forward/pipeline.rs"]
mod tests;

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::iter::once;
use std::mem::forget;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use euhedral_gpu::{Gpu, GpuError, Lane};
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, EdgeKind, ExternalEdge, GraphRuntime, LaneId, LanePool, Marker, QuantumOutcome,
    Stage, StageCx, StageError, StageGraph, StageGraphSpec, StageId, StageSpec, StartError, Submitted, Timeline,
};
use euhedral_inference_cuda::lanes::Unmarked;
use euhedral_inference_runtime::{Admission, Handoff, HostRuntime};

use super::ForwardError;

/// What a pass ends with, called once from a frame of the lattice; it must not wait. `Unfenced` means the device
/// may still use the pass's memory: it must be leaked.
pub type Done = Box<dyn FnOnce(Result<(), ForwardError>) + Send>;

/// Why a call queued nothing, or failed.
#[derive(Debug)]
pub enum CallError {
    /// The lane's marker ring is full: nothing was queued, and the call is made again once the lane progressed.
    Busy,
    /// The call failed; the pass ends with the error.
    Failed(ForwardError),
}

/// Where a call submits: the stage's lane, the markers on other lanes it waits for, and the quantum's record of the
/// markers of failed submissions.
pub struct Site<'a, L: Lane> {
    lane: &'a L,
    waits: &'a [Marker],
    unmarked: &'a Unmarked,
}

impl<L: Lane> Debug for Site<'_, L> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter
            .debug_struct("Site")
            .field("waits", &self.waits)
            .finish_non_exhaustive()
    }
}

impl<L: Lane> Site<'_, L> {
    /// The stage's lane.
    pub fn lane(&self) -> &L {
        self.lane
    }

    /// Runs `launch` on the lane in one submission that waits for the stage's markers first and ends with a marker of
    /// its own, which it returns. `Busy` when the lane could not claim the marker, with `launch` not run. A launch
    /// that fails has queued part of its work already: its marker is kept in the quantum's record, which orders the
    /// quantum's retirement behind it, and its error is the call's.
    pub fn submit(
        &self,
        launch: impl FnOnce(&mut L::Enqueue<'_>) -> Result<(), ForwardError>,
    ) -> Result<Marker, CallError> {
        let mut ran = None;
        let made = self.lane.submit_marked_after(self.waits, |queue| {
            ran = Some(launch(queue));
            Ok(())
        });
        match (made, ran) {
            (Ok((_, marker)), Some(Ok(()))) => Ok(marker),
            (Ok((_, marker)), Some(Err(error))) => {
                if let Err(unkept) = self.unmarked.record(marker) {
                    return Err(CallError::Failed(ForwardError::Invalid(format!("{error}; {unkept}"))));
                }
                Err(CallError::Failed(error))
            }
            (Err(GpuError::Busy), None) => Err(CallError::Busy),
            (_, Some(Err(error))) => Err(CallError::Failed(error)),
            (Err(error), _) => Err(CallError::Failed(error.into())),
            (Ok(_), None) => Err(CallError::Failed(ForwardError::Invalid(
                "a marked submission finished without running its launch".to_owned(),
            ))),
        }
    }
}

/// The device-facing calls of a pass. Each queues its work through its [`Site`] and returns the marker after it.
pub trait Calls: Send + Sync + 'static {
    /// The lanes the calls run on.
    type Lane: Lane;
    /// What `Start` and `Finish` own: the main lane's state.
    type Main: Send + 'static;
    /// What one sequence owns while it runs.
    type Slot: Send + 'static;
    /// What every stage of one pass reads.
    type Pass: Send + Sync + 'static;

    /// The head of the batch `first..first + count`, on the main lane.
    fn head(
        &self,
        pass: &Self::Pass,
        main: &mut Self::Main,
        site: &Site<'_, Self::Lane>,
        first: u32,
        count: u32,
    ) -> Result<Marker, CallError>;

    /// Sequence `index` of the batch on its slot's lane, behind the head.
    fn sequence(
        &self,
        pass: &Self::Pass,
        slot: &mut Self::Slot,
        site: &Site<'_, Self::Lane>,
        index: u32,
    ) -> Result<Marker, CallError>;

    /// The tail of the batch `first..first + count` on the main lane, behind every sequence.
    fn tail(
        &self,
        pass: &Self::Pass,
        main: &mut Self::Main,
        site: &Site<'_, Self::Lane>,
        first: u32,
        count: u32,
    ) -> Result<Marker, CallError>;

    /// The device is through with a pass that succeeded: publish what it appended.
    fn retire(&self, slots: &mut [Self::Slot]);
}

/// What the batches of one pass share, apart from what the stages read ([`Batch::job`]): that is let go of before the
/// caller is told, this lives until the last batch is gone.
struct Pass<C: Calls> {
    state: Arc<Shared<C>>,
    failed: AtomicBool,
    failure: Handoff<ForwardError>,
    /// The batches that did not retire yet.
    remaining: AtomicU32,
    /// The caller was told, or the pass never started: dropping the pass tells no one.
    told: AtomicBool,
    /// Held until the pass is gone: a graceful close of the host waits for it.
    _admission: Admission,
}

impl<C: Calls> Pass<C> {
    /// The first failure wins.
    fn fail(&self, error: ForwardError) {
        if !self.failed.swap(true, Ordering::AcqRel) {
            self.failure.send(error);
        }
    }

    fn has_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }
}

impl<C: Calls> Drop for Pass<C> {
    /// A pass whose batches were dropped before the last retired (a forced close that ran no retirement) still tells
    /// its caller. The device was not fenced: what the lanes hold is leaked.
    fn drop(&mut self) {
        if !self.told.load(Ordering::Acquire) {
            self.state.unfence();
        }
    }
}

/// One batch of a pass: the quantum of the graph.
pub struct Batch<C: Calls> {
    pass: Arc<Pass<C>>,
    /// What the stages read: every batch holds it, and the last to retire lets go of it before the caller is told.
    job: Arc<C::Pass>,
    first: u32,
    count: u32,
    unmarked: Unmarked,
}

impl<C: Calls> Debug for Batch<C> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter
            .debug_struct("Batch")
            .field("first", &self.first)
            .field("count", &self.count)
            .finish_non_exhaustive()
    }
}

impl<C: Calls> Batch<C> {
    /// The batch is done: lets go of its job, and only then hands over the pass to count it, so the batch that brings
    /// the count to zero finds every job gone.
    fn retire(self) -> Arc<Pass<C>> {
        let Batch { pass, job, .. } = self;
        drop(job);
        pass
    }
}

/// What the stages and the retirement share across passes: the calls and the state that rests between them.
struct Shared<C: Calls> {
    calls: C,
    main: Handoff<C::Main>,
    slots: Vec<Handoff<C::Slot>>,
    lanes: Arc<LanePool<C::Lane>>,
    /// Present while no pass runs.
    idle: Handoff<()>,
    /// Whom the running pass tells: whoever takes it tells.
    done: Handoff<Done>,
    /// The pipeline was closed: the state is freed once the device is through with the pass that runs.
    closing: AtomicBool,
}

impl<C: Calls> Shared<C> {
    /// The pass's last batch retired: publishes the slots on success, frees the pipeline for the next pass and tells
    /// the caller.
    fn finalize(&self, pass: &Pass<C>) {
        let result = match pass.failure.take() {
            Some(error) => Err(error),
            None => self.publish(),
        };
        pass.told.store(true, Ordering::Release);
        // Before `idle`: the next pass puts its own there as soon as the pipeline is idle.
        let done = self.done.take();
        self.idle.send(());
        if self.closing.load(Ordering::Acquire) {
            self.discard();
        }
        if let Some(done) = done {
            done(result);
        }
    }

    /// The running pass ended before the device was known to be through with it: what the lanes hold is leaked, and
    /// the caller is told so, once.
    fn unfence(&self) {
        let Some(done) = self.done.take() else {
            return;
        };
        self.leak();
        done(Err(ForwardError::Unfenced(
            "the pass ended before the device was known to be through with it".to_owned(),
        )));
    }

    /// Frees the state: only once the device is through with it.
    fn discard(&self) {
        drop(self.main.abandon());
        for cell in &self.slots {
            drop(cell.abandon());
        }
    }

    /// The device cannot be fenced: the state stays allocated for good, and what a stage returns later with it.
    fn leak(&self) {
        forget(self.main.abandon());
        for cell in &self.slots {
            forget(cell.abandon());
        }
    }

    /// Gives `state` back to `cell`, or keeps it allocated for good when the cell was given up meanwhile: the device
    /// was not fenced.
    fn rest<T>(cell: &Handoff<T>, state: T) {
        cell.deliver(state, forget);
    }

    fn publish(&self) -> Result<(), ForwardError> {
        let taken: Vec<Option<C::Slot>> = self.slots.iter().map(Handoff::take).collect();
        if taken.iter().any(Option::is_none) {
            for (cell, slot) in self.slots.iter().zip(taken) {
                if let Some(slot) = slot {
                    Self::rest(cell, slot);
                }
            }
            return Err(ForwardError::Invalid("the pass lost a slot".to_owned()));
        }
        let mut slots: Vec<C::Slot> = taken.into_iter().flatten().collect();
        self.calls.retire(&mut slots);
        for (cell, slot) in self.slots.iter().zip(slots) {
            Self::rest(cell, slot);
        }
        Ok(())
    }

    fn with_main<R>(&self, call: impl FnOnce(&mut C::Main) -> Result<R, CallError>) -> Result<R, CallError> {
        let Some(mut main) = self.main.take() else {
            return Err(CallError::Failed(ForwardError::Invalid(
                "the main lane's state is missing".to_owned(),
            )));
        };
        let made = call(&mut main);
        Self::rest(&self.main, main);
        made
    }

    fn with_slot<R>(
        &self,
        index: u32,
        call: impl FnOnce(&mut C::Slot) -> Result<R, CallError>,
    ) -> Result<R, CallError> {
        let Some(cell) = self.slots.get(index as usize) else {
            return Err(CallError::Failed(ForwardError::Invalid(format!(
                "sequence {index} has no slot"
            ))));
        };
        let Some(mut slot) = cell.take() else {
            return Err(CallError::Failed(ForwardError::Invalid(format!(
                "the state of slot {index} is missing"
            ))));
        };
        let made = call(&mut slot);
        Self::rest(cell, slot);
        made
    }
}

#[derive(Clone, Copy, Debug)]
enum Role {
    Start,
    Sequence(u32),
    Finish,
}

/// One stage of the graph: the same calls for every batch, the batch being the quantum.
struct Step<C: Calls> {
    role: Role,
    shared: Arc<Shared<C>>,
}

impl<C: Calls> Stage<Batch<C>, C::Lane> for Step<C> {
    fn run(&self, batch: &Batch<C>, cx: &StageCx<'_, C::Lane>) -> Result<Submitted, StageError> {
        let pass = &batch.pass;
        if pass.has_failed() {
            return Err(StageError::Fatal("the pass already failed".to_owned()));
        }
        if let Role::Sequence(index) = self.role
            && index >= batch.count
        {
            return Ok(Submitted::done());
        }
        let Some(lane) = cx.lane_handle() else {
            return Err(self.refuse(
                pass,
                ForwardError::Invalid("a stage with device work was given no lane".to_owned()),
            ));
        };
        let site = Site {
            lane: &**lane,
            waits: cx.waits,
            unmarked: &batch.unmarked,
        };
        let (shared, calls) = (&*batch.job, &self.shared.calls);
        let made = match self.role {
            Role::Start => self
                .shared
                .with_main(|main| calls.head(shared, main, &site, batch.first, batch.count)),
            Role::Sequence(index) => self
                .shared
                .with_slot(index, |slot| calls.sequence(shared, slot, &site, index)),
            Role::Finish => self
                .shared
                .with_main(|main| calls.tail(shared, main, &site, batch.first, batch.count)),
        };
        match made {
            Ok(marker) => Ok(Submitted::marker(marker)),
            Err(CallError::Busy) => Err(StageError::Retry),
            Err(CallError::Failed(error)) => Err(self.refuse(pass, error)),
        }
    }

    /// Orders the quantum's home lane behind the work its failed submissions left on other lanes, which the device
    /// still runs.
    fn abandoned(&self, batch: &Batch<C>, home: Option<&C::Lane>) {
        let Some(home) = home else {
            return;
        };
        let lanes = &self.shared.lanes;
        let errors = batch
            .unmarked
            .await_on(home, |lane| lanes.lane(lane).ok().map(|queue| Timeline::id(&**queue)));
        for error in errors {
            batch.pass.fail(ForwardError::Invalid(error.to_string()));
        }
    }
}

impl<C: Calls> Step<C> {
    /// Ends the batch with `error`, which the pass keeps if it is the first.
    fn refuse(&self, pass: &Pass<C>, error: ForwardError) -> StageError {
        let message = error.to_string();
        pass.fail(error);
        StageError::Fatal(message)
    }
}

/// The forward pass as a stage graph: layers' passes one after another, up to a batch of sequences in flight, no
/// host wait. The lanes of the pool are the main lane (lane 0) and one lane per slot, after it.
pub struct Pipeline<C: Calls> {
    shared: Arc<Shared<C>>,
    graph: Arc<StageGraph<Batch<C>, C::Lane>>,
    host: Arc<HostRuntime>,
    start: StageId,
    finish: StageId,
}

impl<C: Calls> Debug for Pipeline<C> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("Pipeline").finish_non_exhaustive()
    }
}

fn invalid(error: impl Debug) -> ForwardError {
    ForwardError::Invalid(format!("{error:?}"))
}

impl<C: Calls> Pipeline<C> {
    /// A pipeline of the lanes of `lanes` (the main lane, then one per entry of `slots`), whose stages run on the
    /// lattice of `host` over `partitions` partitions. A fault of `gpu` declares the lanes dead, which ends the
    /// batches waiting behind them. `Err` for a pool that is not one main lane and a lane per slot.
    pub fn new<G: Gpu>(
        calls: C,
        main: C::Main,
        slots: Vec<C::Slot>,
        gpu: &Arc<G>,
        lanes: Arc<LanePool<C::Lane>>,
        partitions: NonZeroUsize,
        host: Arc<HostRuntime>,
    ) -> Result<Self, ForwardError> {
        if slots.is_empty() {
            return Err(ForwardError::Invalid("a pipeline of no slots".to_owned()));
        }
        if lanes.len() != slots.len() + 1 {
            return Err(ForwardError::Invalid(format!(
                "{} slots need {} lanes, the pool has {}",
                slots.len(),
                slots.len() + 1,
                lanes.len()
            )));
        }
        let lane_id = |index: usize| u16::try_from(index).map(LaneId).map_err(invalid);
        let mut spec = StageGraphSpec::new();
        let start = spec.stage(StageSpec {
            name: "start",
            lanes: vec![lane_id(0)?],
        });
        let mut sequences = Vec::with_capacity(slots.len());
        for index in 0..slots.len() {
            sequences.push(spec.stage(StageSpec {
                name: "sequence",
                lanes: vec![lane_id(index + 1)?],
            }));
        }
        let finish = spec.stage(StageSpec {
            name: "finish",
            lanes: vec![lane_id(0)?],
        });
        for &sequence in &sequences {
            spec.edge(start, sequence, EdgeKind::Submission).map_err(invalid)?;
            spec.edge(sequence, finish, EdgeKind::Submission).map_err(invalid)?;
        }
        let watched = Arc::clone(&lanes);
        let device = Arc::clone(gpu);
        spec.set_health_check(move |_| {
            for index in 0..watched.len() {
                let lane = u16::try_from(index).ok().and_then(|id| watched.lane(LaneId(id)).ok());
                if let Some(lane) = lane {
                    let _ = lane.completed();
                }
            }
            if device.poisoned().is_some() {
                watched.declare_dead();
            }
        });

        let idle = Handoff::empty();
        idle.send(());
        let main_cell = Handoff::empty();
        main_cell.send(main);
        let shared = Arc::new(Shared {
            calls,
            main: main_cell,
            slots: slots
                .into_iter()
                .map(|slot| {
                    let cell = Handoff::empty();
                    cell.send(slot);
                    cell
                })
                .collect(),
            lanes: Arc::clone(&lanes),
            idle,
            done: Handoff::empty(),
            closing: AtomicBool::new(false),
        });
        let steps: Vec<Arc<dyn Stage<Batch<C>, C::Lane>>> = once(Role::Start)
            .chain((0..sequences.len()).filter_map(|index| u32::try_from(index).ok().map(Role::Sequence)))
            .chain(once(Role::Finish))
            .map(|role| {
                Arc::new(Step {
                    role,
                    shared: Arc::clone(&shared),
                }) as Arc<dyn Stage<Batch<C>, C::Lane>>
            })
            .collect();
        let retiring = Arc::clone(&shared);
        let graph = StageGraph::new(
            spec,
            steps,
            GraphRuntime {
                lanes,
                clock: Clock::wall(),
                retries: Arc::default(),
                retry_backstop: DEFAULT_RETRY_BACKSTOP,
            },
            host.lattice(),
            partitions,
            move |batch: Batch<C>, outcome| {
                let pass = batch.retire();
                if !matches!(outcome, QuantumOutcome::Completed) {
                    pass.fail(ForwardError::Invalid(format!("a batch of the pass ended {outcome:?}")));
                }
                if pass.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                    retiring.finalize(&pass);
                }
            },
        )
        .map_err(invalid)?;
        graph
            .set_dead_letters(host.dead_letters().clone())
            .map_err(|_| ForwardError::Invalid("the pipeline's dead letters were set twice".to_owned()))?;
        Ok(Pipeline {
            shared,
            graph,
            host,
            start,
            finish,
        })
    }

    /// The calls.
    pub fn calls(&self) -> &C {
        &self.shared.calls
    }

    /// Starts a pass of `sequences` sequences, `batch` at a time, reading `job`. `done` is called once, from a frame
    /// of the lattice, when the pass has ended, the device is through with it and `job` is dropped (or, when the host
    /// closed before that, on the thread that calls [`strand`](Self::strand), with `Unfenced`: then the buffers and
    /// the job were leaked); `Err` here started nothing and `done` is dropped. One pass runs at a time. The host runtime's graceful close waits for
    /// the pass.
    pub fn run(&self, job: C::Pass, sequences: u32, batch: u32, done: Done) -> Result<(), ForwardError> {
        if sequences == 0 || batch == 0 {
            return Err(ForwardError::Invalid("a pass of no sequences".to_owned()));
        }
        if batch as usize > self.shared.slots.len() {
            return Err(ForwardError::Invalid("more sequences per batch than slots".to_owned()));
        }
        let Some(admission) = self.host.admit() else {
            return Err(ForwardError::Invalid(
                "the host runtime is closed: the pass was not started".to_owned(),
            ));
        };
        if self.shared.idle.take().is_none() {
            return Err(ForwardError::Invalid("a pass is already running".to_owned()));
        }
        let batches = sequences.div_ceil(batch);
        self.shared.done.send(done);
        let pass = Arc::new(Pass::<C> {
            state: Arc::clone(&self.shared),
            failed: AtomicBool::new(false),
            failure: Handoff::empty(),
            remaining: AtomicU32::new(batches),
            told: AtomicBool::new(false),
            _admission: admission,
        });
        let job = Arc::new(job);
        let mut previous = None;
        let mut launch = |index: u32, held: Arc<C::Pass>| {
            let first = index * batch;
            let quantum = Batch {
                pass: Arc::clone(&pass),
                job: held,
                first,
                count: batch.min(sequences - first),
                unmarked: Unmarked::new(self.shared.lanes.len()),
            };
            let behind = previous.take().map(|from| ExternalEdge {
                from,
                from_stage: self.finish,
                to_stage: self.start,
                kind: EdgeKind::Submission,
            });
            match self.graph.start(quantum, behind, None) {
                Ok(started) => {
                    previous = Some(started);
                    Ok(())
                }
                Err(StartError { quantum, error }) => {
                    drop(quantum);
                    Err(error)
                }
            }
        };
        for index in 0..batches - 1 {
            if let Err(error) = launch(index, Arc::clone(&job)) {
                drop(job);
                return self.refused(&pass, index, batches, error);
            }
        }
        // The last batch takes the job itself: none retires while this call holds a reference.
        if let Err(error) = launch(batches - 1, job) {
            return self.refused(&pass, batches - 1, batches, error);
        }
        Ok(())
    }

    /// Batch `index` of `batches` could not start. With none started the caller is told by the return; otherwise the
    /// pass ends with the failure once the batches that did start retired, as a frame of the lattice tells the caller
    /// when none of them is left.
    fn refused(&self, pass: &Arc<Pass<C>>, index: u32, batches: u32, error: impl Debug) -> Result<(), ForwardError> {
        let refusal = ForwardError::Invalid(format!("the graph took no more batches of the pass: {error:?}"));
        if index == 0 {
            pass.told.store(true, Ordering::Release);
            drop(self.shared.done.take());
            self.shared.idle.send(());
            return Err(refusal);
        }
        pass.fail(refusal);
        let unstarted = batches - index;
        if pass.remaining.fetch_sub(unstarted, Ordering::AcqRel) == unstarted {
            let (shared, pass) = (Arc::clone(&self.shared), Arc::clone(pass));
            // A frame the host refuses is dropped with its closure called: the caller is told either way.
            drop(self.host.spawn_unordered(move |_| shared.finalize(&pass)));
        }
        Ok(())
    }

    /// The forced close while the host's lattice runs: the batches that run end killed, retire through the lattice,
    /// and the state is freed once the device is through with them, or at once when no pass runs. Idempotent.
    pub fn close(&self) {
        self.shared.closing.store(true, Ordering::Release);
        self.graph.kill_all_and_complete();
        if self.shared.idle.is_set() {
            self.shared.discard();
        }
    }

    /// The forced close for an owner that closed the host first: its lattice retires nothing, so the batches that
    /// run are stranded and dropped. Their pass tells its caller `Unfenced` and leaks the state the device may still
    /// use. With no pass running, as [`close`](Self::close). Idempotent.
    pub fn strand(&self) {
        self.close();
        self.graph.complete();
        self.shared.unfence();
    }
}

impl<C: Calls> Drop for Pipeline<C> {
    fn drop(&mut self) {
        self.close();
    }
}
