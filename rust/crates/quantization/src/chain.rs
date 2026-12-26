//! A chain of stages on one lane's stream: each stage submits work that ends in a readback, and the retirement of that
//! work, delivered by the lane's [`ChainPool`], runs the next stage on a lattice worker. Nothing waits on the device.
//!
//! The stream, the state the stages share and the lane's own parts travel with the chain from stage to stage. When
//! the chain ends, by a result or by a failure, [`Finished`] hands the lane back with the state. Dropping the state
//! gives its device buffers to the lane's queue (freed in stream order by the lane's next step) and its pinned staging
//! to the pool: nothing waits for the device.
//!
//! A chain that cannot arm its retirement ends at once, but the copies and launches it enqueued are still on the
//! stream and write into its pinned staging. That staging must not go back to the shared pool where another lane could
//! take it: the state is parked in the lane's [`Unsettled`], and the lane's next confirmed retirement (which the
//! stream's order puts behind that work) releases it. At shutdown the lane waits for the stream first.

use std::any::Any;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::forget;
#[cfg(feature = "test-hooks")]
use std::mem::take;
use std::sync::Arc;

use euhedral_gpu::cuda::CudaStream;
use euhedral_gpu::{
    Gpu, GpuError, POISONED_STATUS, RetireError, RetirePool, RetirePoolSpec, RetireTicket, Stream, retire_into_with,
};
use euhedral_graph::{LaneId, LanePool};
use euhedral_inference_runtime::{Admission, HostRuntime};

mod sealed {
    pub trait Sealed {}
}

/// One chain between two of its stages, as the pool's continuations carry it.
pub trait Chain<Q: Stream = CudaStream>: sealed::Sealed + Send + 'static {
    /// The retirement arrived: confirms it, then runs the next stage or ends the chain.
    fn resume(self: Box<Self>, stream: Q, ticket: RetireTicket);

    /// The retirement could not be armed: ends the chain with the failure, parking its state in the lane.
    fn refused(self: Box<Self>, stream: Q, error: GpuError);
}

/// The pool whose continuations run the chains of every lane that holds it, and the host that counts them: a chain
/// holds an admission of the host from its start to its end, so the host's graceful close waits for chains parked in
/// the pool, and a continuation the pool cannot run goes to the host's dead letters.
pub struct ChainPool<Q: Stream = CudaStream> {
    retire: Arc<RetirePool<Q, Box<dyn Chain<Q>>>>,
    host: Arc<HostRuntime>,
}

impl<Q: Stream> Drop for ChainPool<Q> {
    /// Ends the pool: the lattice keeps its source attached, so only completing it releases the pool and its lanes.
    fn drop(&mut self) {
        self.retire.complete_gracefully();
    }
}

impl<Q: Stream> Debug for ChainPool<Q> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("ChainPool").finish_non_exhaustive()
    }
}

/// The readiness check of a pool over `lanes`: asks each lane's queue whether its marked work completed (a failed
/// query poisons the device) and declares the device dead once `gpu` is poisoned, which releases the waits behind a
/// fault.
pub(crate) fn health_check<G: Gpu>(gpu: &Arc<G>, lanes: &Arc<LanePool>) -> impl Fn() + Send + Sync + 'static {
    let (gpu, watched) = (Arc::clone(gpu), Arc::clone(lanes));
    move || {
        for index in 0..watched.len() {
            let lane = u16::try_from(index).ok().and_then(|id| watched.lane(LaneId(id)).ok());
            if let Some(lane) = lane {
                let _ = lane.completed();
            }
        }
        if gpu.poisoned().is_some() {
            watched.declare_dead();
        }
    }
}

/// A pool of chain continuations over `lanes`, added to the lattice of `host`. Its readiness check is
/// [`health_check`], which releases the continuations behind a fault. Every lane that runs chains in the pool is one of
/// `lanes`.
pub fn chain_pool<Q: Stream, G: Gpu>(
    host: &Arc<HostRuntime>,
    gpu: &Arc<G>,
    lanes: &Arc<LanePool>,
) -> Result<Arc<ChainPool<Q>>, GpuError> {
    let spec = RetirePoolSpec::new(Arc::clone(lanes)).with_readiness(health_check(gpu, lanes));
    RetirePool::attached(host.lattice(), spec).map(|retire| {
        Arc::new(ChainPool {
            retire,
            host: Arc::clone(host),
        })
    })
}

/// What a lane's parts must tell the chain.
pub(crate) trait Parts<Q: Stream = CudaStream>: Send + 'static {
    /// The pool that delivers the lane's retirements.
    fn pool(&self) -> &Arc<ChainPool<Q>>;
    /// The states of chains that could not arm their retirement.
    fn unsettled(&mut self) -> &mut Unsettled;
}

/// An error the chain can raise itself: the device refusing a submission, or a stage that has nowhere to go.
pub(crate) trait ChainError: From<GpuError> + Send + 'static {
    /// A chain that broke its own rules.
    fn broken(message: &str) -> Self;
}

/// State parked until the lane's stream has run the work queued before it.
#[derive(Default)]
pub(crate) struct Unsettled {
    held: Vec<Box<dyn Any + Send>>,
    lost_retirement: bool,
    #[cfg(feature = "test-hooks")]
    refuse_next: bool,
}

impl Unsettled {
    fn park(&mut self, state: Box<dyn Any + Send>) {
        self.held.push(state);
    }

    /// Releases what is parked: the stream has retired everything enqueued before now.
    fn release(&mut self) {
        self.held.clear();
        self.lost_retirement = false;
    }

    /// Makes the lane's next chain fail to arm its retirement.
    #[cfg(feature = "test-hooks")]
    pub(crate) fn refuse_next_arming(&mut self) {
        self.refuse_next = true;
    }

    #[cfg(feature = "test-hooks")]
    fn take_refusal(&mut self) -> bool {
        take(&mut self.refuse_next)
    }

    /// How many failed chains' states are parked.
    pub(crate) fn len(&self) -> usize {
        self.held.len()
    }

    /// For a shutdown: calls `before_wait` if anything is parked, then waits for the stream. A poisoned stream or a
    /// lost retirement cannot establish a completion proof at shutdown; its state is quarantined on drop.
    pub(crate) fn settle<Q: Stream>(&mut self, stream: &mut Q, before_wait: impl FnOnce()) {
        let lost_retirement = self.lost_retirement;
        self.settle_after(before_wait, || {
            stream.quiesce();
            !lost_retirement && stream.gpu().poisoned().is_none()
        });
    }

    /// [`settle`](Self::settle) with the wait given as a call: `before_wait`, then `wait`, then the release, in that
    /// order when anything is parked and the wait confirmed completion.
    pub(crate) fn settle_after(&mut self, before_wait: impl FnOnce(), wait: impl FnOnce() -> bool) {
        if self.held.is_empty() {
            return;
        }
        before_wait();
        if wait() {
            self.release();
        }
    }
}

impl Drop for Unsettled {
    fn drop(&mut self) {
        for state in self.held.drain(..) {
            forget(state);
        }
    }
}

/// Memory a chain used. Dropping it gives its device buffers to the lane's queue (freed in stream order by the next
/// step on the lane, or by the lane's `reclaim`) and its pinned staging to the pool: nothing waits for the device. A
/// chain that failed to arm its retirement hands back an empty scratch: its state stays with the lane until a later
/// retirement confirms the stream has run the work still queued for it.
pub struct Scratch {
    _state: Box<dyn Any + Send>,
}

impl Scratch {
    pub(crate) fn new(state: impl Any + Send) -> Scratch {
        Scratch {
            _state: Box::new(state),
        }
    }
}

impl Debug for Scratch {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        formatter.debug_struct("Scratch").finish_non_exhaustive()
    }
}

/// What a chain hands to its `done` call, from the frame that ended it.
///
/// After a failed chain whose retirement could not be armed, `result` is an `Err` while the chain's kernels may still
/// read the caller's device memory and write what the caller gave them: it stays in use until the lane's unsettled count
/// is back to 0 or the lane's next step has been confirmed.
#[derive(Debug)]
pub struct Finished<L, T, E> {
    /// The lane, free again.
    pub lane: L,
    /// The memory the chain used.
    pub scratch: Scratch,
    /// The result, or the failure that ended the chain.
    pub result: Result<T, E>,
}

/// What a stage ends with.
pub(crate) enum Next<P, S, T, E, Q: Stream = CudaStream> {
    /// It submitted work ending in a readback: run the next stage when that retires.
    Wait(Stage<P, S, T, E, Q>),
    /// The result is complete.
    Done(T),
}

/// One stage: it may submit on the stream and read what the previous stage's readback brought.
pub(crate) type Stage<P, S, T, E, Q = CudaStream> =
    Box<dyn FnOnce(&mut Q, &mut P, &mut S) -> Result<Next<P, S, T, E, Q>, E> + Send>;

type Done<L, T, E> = Box<dyn FnOnce(Finished<L, T, E>) + Send>;
type Rebuild<L, P, Q = CudaStream> = fn(Q, P) -> L;

struct Link<L, P, S, T, E, Q: Stream = CudaStream> {
    parts: P,
    state: S,
    done: Done<L, T, E>,
    rebuild: Rebuild<L, P, Q>,
    /// A stage failed with work possibly in flight: the chain waits for the retirement, then ends with this.
    failure: Option<E>,
    /// Counts the chain in the host until it ends, whether it runs, is refused or is dropped as a dead letter.
    _admission: Admission,
}

/// Runs the first stage here, then each next one when the lane's retirement arrives. `rebuild` puts the lane
/// back together for `done`.
pub(crate) fn start<L, P, S, T, E, Q>(
    stream: Q,
    parts: P,
    state: S,
    rebuild: Rebuild<L, P, Q>,
    done: Done<L, T, E>,
    first: Stage<P, S, T, E, Q>,
) where
    L: Send + 'static,
    Q: Stream,
    P: Parts<Q>,
    S: Send + 'static,
    T: Send + 'static,
    E: ChainError,
{
    let Some(admission) = parts.pool().host.admit() else {
        // Nothing was submitted: the chain ends before its first stage.
        return done(Finished {
            lane: rebuild(stream, parts),
            scratch: Scratch::new(state),
            result: Err(E::broken("the host takes no more work")),
        });
    };
    advance(
        stream,
        Link {
            parts,
            state,
            done,
            rebuild,
            failure: None,
            _admission: admission,
        },
        first,
    );
}

fn advance<L, P, S, T, E, Q>(mut stream: Q, mut link: Link<L, P, S, T, E, Q>, stage: Stage<P, S, T, E, Q>)
where
    L: Send + 'static,
    Q: Stream,
    P: Parts<Q>,
    S: Send + 'static,
    T: Send + 'static,
    E: ChainError,
{
    match stage(&mut stream, &mut link.parts, &mut link.state) {
        Ok(Next::Wait(next)) => arm(stream, link, Some(next)),
        Ok(Next::Done(value)) => finish(stream, link, Ok(value)),
        Err(error) => {
            link.failure = Some(error);
            arm(stream, link, None);
        }
    }
}

/// A chain waiting for its retirement: what the pool's continuation carries.
struct Armed<L, P, S, T, E, Q: Stream> {
    link: Option<Link<L, P, S, T, E, Q>>,
    next: Option<Stage<P, S, T, E, Q>>,
}

impl<L, P, S, T, E, Q: Stream> Drop for Armed<L, P, S, T, E, Q> {
    fn drop(&mut self) {
        if let Some(Link { state, .. }) = self.link.take() {
            // The parcel was discarded without a retirement ticket.
            forget(state);
        }
    }
}

impl<L, P, S, T, E, Q: Stream> sealed::Sealed for Armed<L, P, S, T, E, Q> {}

impl<L, P, S, T, E, Q> Chain<Q> for Armed<L, P, S, T, E, Q>
where
    L: Send + 'static,
    Q: Stream,
    P: Parts<Q>,
    S: Send + 'static,
    T: Send + 'static,
    E: ChainError,
{
    fn resume(mut self: Box<Self>, stream: Q, ticket: RetireTicket) {
        if let Some(link) = self.link.take() {
            resume(stream, link, self.next.take(), ticket);
        }
    }

    fn refused(mut self: Box<Self>, stream: Q, error: GpuError) {
        if let Some(link) = self.link.take() {
            finish_unsettled(stream, link, error);
        }
    }
}

fn finish_unsettled<L, P, S, T, E, Q>(stream: Q, mut link: Link<L, P, S, T, E, Q>, error: GpuError)
where
    L: Send + 'static,
    Q: Stream,
    P: Parts<Q>,
    S: Send + 'static,
    T: Send + 'static,
    E: ChainError,
{
    let cause = link.failure.take().unwrap_or_else(|| E::from(error));
    let Link {
        mut parts,
        state,
        done,
        rebuild,
        ..
    } = link;
    parts.unsettled().park(Box::new(state));
    done(Finished {
        lane: rebuild(stream, parts),
        scratch: Scratch::new(()),
        result: Err(cause),
    });
}

fn arm<L, P, S, T, E, Q>(stream: Q, link: Link<L, P, S, T, E, Q>, next: Option<Stage<P, S, T, E, Q>>)
where
    L: Send + 'static,
    Q: Stream,
    P: Parts<Q>,
    S: Send + 'static,
    T: Send + 'static,
    E: ChainError,
{
    let pool = Arc::clone(link.parts.pool());
    #[cfg(feature = "test-hooks")]
    let mut link = link;
    #[cfg(feature = "test-hooks")]
    let refused = link.parts.unsettled().take_refusal();
    let armed = Armed { link: Some(link), next };
    #[cfg(feature = "test-hooks")]
    if refused {
        let error = GpuError::Invalid("the retirement was refused by a test hook".into());
        return Box::new(armed).refused(stream, error);
    }
    let chain: Box<dyn Chain<Q>> = Box::new(armed);
    let outcome = retire_into_with(
        stream,
        chain,
        &pool.retire,
        Some(pool.host.dead_letters()),
        |stream, chain, ticket, _pool| chain.resume(stream, ticket),
    );
    if let Err(RetireError { stream, state, error }) = outcome {
        state.refused(stream, error);
    }
}

fn resume<L, P, S, T, E, Q>(
    mut stream: Q,
    mut link: Link<L, P, S, T, E, Q>,
    next: Option<Stage<P, S, T, E, Q>>,
    ticket: RetireTicket,
) where
    L: Send + 'static,
    Q: Stream,
    P: Parts<Q>,
    S: Send + 'static,
    T: Send + 'static,
    E: ChainError,
{
    let poisoned = ticket.status() == POISONED_STATUS;
    let confirmed = stream.confirm_retired(ticket);
    if poisoned {
        let error = confirmed.unwrap_or_else(|| GpuError::Invalid("the retirement has no completion proof".into()));
        link.parts.unsettled().lost_retirement = true;
        return finish_unsettled(stream, link, error);
    }
    // The stream has run everything enqueued before this retirement, what an earlier failed arm left included.
    link.parts.unsettled().release();
    if let Some(failure) = link.failure.take() {
        return finish(stream, link, Err(failure));
    }
    if let Some(error) = confirmed {
        return finish(stream, link, Err(E::from(error)));
    }
    match next {
        Some(stage) => advance(stream, link, stage),
        None => finish(stream, link, Err(E::broken("a chain resumed with no stage"))),
    }
}

fn finish<L, P, S, T, E, Q>(stream: Q, link: Link<L, P, S, T, E, Q>, result: Result<T, E>)
where
    L: Send + 'static,
    Q: Stream,
    P: Parts<Q>,
    S: Send + 'static,
    T: Send + 'static,
    E: ChainError,
{
    let Link {
        parts,
        state,
        done,
        rebuild,
        ..
    } = link;
    done(Finished {
        lane: rebuild(stream, parts),
        scratch: Scratch::new(state),
        result,
    });
}

/// Runs `body` as one submission, keeping its own error type.
pub(crate) fn submit<R, E: ChainError, Q: Stream>(
    stream: &mut Q,
    body: impl for<'a> FnOnce(&mut <Q as Stream>::Enqueue<'a>) -> Result<R, E>,
) -> Result<R, E> {
    let mut failure = None;
    let outcome = stream.submit(|queue| match body(queue) {
        Ok(value) => Ok(Some(value)),
        Err(error) => {
            failure = Some(error);
            Ok(None)
        }
    });
    if let Some(error) = failure {
        return Err(error);
    }
    outcome?.ok_or_else(|| E::broken("a submission produced nothing"))
}

#[cfg(test)]
#[path = "../tests/unit/chain.rs"]
mod tests;
