//! The cache's public face: built from the plan's memory and the store, asked for experts, closed. Every call posts a
//! record to the owner and returns; the owner is a pool of the lattice (see `source`) and a worker applies the records.

use std::array;
use std::fmt::{self, Formatter};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_data_structures::queues::MpscQueue;
use euhedral_graph::WorkPool;
use euhedral_memory::SlotArena;

use super::CacheError;
use super::host::{CopyLane, DeviceSlots, Frames};
use super::owner::{CloseCallback, CloseNotice, Listener, Message, Outcome, Owner, Parts, Reply, Request};
use super::source::{Inbox, OwnerSource, TurnPool, TurnSpec};
use super::stats::{CacheSnapshot, CacheStats};
use crate::residency::experts::{ExpertError, ExpertId, ExpertStore, RamTierShard};
use euhedral_inference_runtime::Handoff;

/// Slots in a chunk of the owner's record queue.
const INBOX_CHUNK: usize = 64;

/// What a cache is built from.
pub struct CacheConfig {
    /// The store loads come from. Its layout fixes the experts the cache holds; its staging memory is the loads' target.
    pub store: Arc<ExpertStore>,
    /// The host tier's shards, as the store's tier was split; empty when the store has no tier.
    pub tier: Vec<RamTierShard>,
    /// The device slots, leased from the plan's pool.
    pub device: DeviceSlots,
    /// The free list over the staging memory's slots: at most the staging arena's slots, and each load takes one.
    pub staging_slots: Arc<SlotArena>,
    /// Store reads in flight at once, at least one.
    pub max_reads: usize,
    pub frames: Arc<dyn Frames>,
    pub copier: Arc<dyn CopyLane>,
}

impl fmt::Debug for CacheConfig {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CacheConfig")
            .field("device_slots", &self.device.len())
            .field("max_reads", &self.max_reads)
            .finish_non_exhaustive()
    }
}

/// The device cache of routed experts.
pub struct ExpertCache {
    source: Arc<OwnerSource>,
    store: Arc<ExpertStore>,
    stats: Arc<CacheStats>,
    writes: Arc<AtomicUsize>,
}

impl fmt::Debug for ExpertCache {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("ExpertCache").finish_non_exhaustive()
    }
}

impl ExpertCache {
    /// A cache over `config`, attached to `lattice`: a worker of it applies the records posted, so there is no cache
    /// that nothing serves. Refuses what [`new`](ExpertCache::new) refuses, and a lattice that is closed.
    pub fn on_lattice(config: CacheConfig, lattice: &ControlPlaneLattice) -> Result<ExpertCache, CacheError> {
        ExpertCache::new(config, |spec| {
            WorkPool::attached(lattice, spec).map_err(|error| error.to_string())
        })
    }

    /// A cache over `config`, whose owner is served by the pool `build` makes of the spec it is given (a pool attached
    /// to the lattice): the owner does nothing until a worker visits it, so a cache that `build` refuses is not built,
    /// and its error is returned. Refuses a device slot smaller than the largest record, a staging free list larger than
    /// the staging memory, and no device slot or no read.
    pub(super) fn new(
        config: CacheConfig,
        build: impl FnOnce(TurnSpec) -> Result<TurnPool, String>,
    ) -> Result<ExpertCache, CacheError> {
        let CacheConfig {
            store,
            tier,
            device,
            staging_slots,
            max_reads,
            frames,
            copier,
        } = config;
        let stats = Arc::new(CacheStats::default());
        let writes = Arc::new(AtomicUsize::new(0));
        let queue = MpscQueue::<Message>::new(INBOX_CHUNK);
        let (producer, records) = (queue.producer(), queue.consumer());
        let inbox = Arc::new(Inbox::new(producer));
        let parts = Parts {
            layout: Arc::clone(store.layout()),
            store: Arc::clone(&store),
            tier,
            device,
            staging: Arc::clone(store.staging()),
            staging_slots,
            max_reads,
            frames,
            copier,
            stats: Arc::clone(&stats),
            writes: Arc::clone(&writes),
        };
        let owner = Owner::new(records, Arc::clone(&inbox), parts)?;
        let source = OwnerSource::new(inbox, owner, build).map_err(|why| CacheError::Attach { why })?;
        Ok(ExpertCache {
            source,
            store,
            stats,
            writes,
        })
    }

    /// Asks for `id`'s expert: `listener` is told, on a worker, with a lease (at once when the expert is resident), the
    /// error that names the expert, or that the request was cancelled. `cancel` ends the request when set (and the
    /// cache told by [`cancel`](ExpertCache::cancel)); `scan` marks a prefill scan, which the host tier may refuse to
    /// keep. Refuses an id the layout does not hold, with the listener not called. A cache that is closed and done (its
    /// source has completed, so no worker would apply the request) tells the listener [`CacheError::Closed`] at once,
    /// on the calling thread.
    pub fn fetch(
        &self,
        id: ExpertId,
        scan: bool,
        cancel: Arc<AtomicBool>,
        listener: Listener,
    ) -> Result<(), ExpertError> {
        let layout = self.store.layout();
        let key = layout.key(id)?;
        let bytes = layout.record(id)?.bytes;
        if self.source.is_complete() {
            listener(Outcome::Failed(CacheError::Closed));
            return Ok(());
        }
        self.send(Request {
            id,
            key,
            bytes,
            scan,
            cancel,
            reply: self.source.reply(listener),
        });
        Ok(())
    }

    /// Claims up to eight resident or already marked records in one owner turn. An absent record is answered
    /// immediately, without starting a read or waiting for one. Each supplied listener settles independently.
    pub fn claim_ready(&self, items: [Option<(ExpertId, Listener)>; 8], cancel: Arc<AtomicBool>) {
        let layout = self.store.layout();
        let requests = items.map(|item| {
            let (id, listener) = item?;
            if self.source.is_complete() {
                listener(Outcome::Failed(CacheError::Closed));
                return None;
            }
            match layout
                .key(id)
                .and_then(|key| layout.record(id).map(|record| (key, record.bytes)))
            {
                Ok((key, bytes)) => Some(Request {
                    id,
                    key,
                    bytes,
                    scan: false,
                    cancel: Arc::clone(&cancel),
                    reply: self.source.reply(listener),
                }),
                Err(error) => {
                    listener(Outcome::Failed(CacheError::Transfer {
                        bank: id.bank.to_string(),
                        expert: id.expert,
                        why: error.to_string(),
                    }));
                    None
                }
            }
        });
        let slots = array::from_fn::<_, 8, _>(|i| requests[i].as_ref().map(|request| request.reply.slot()));
        if slots.iter().all(Option::is_none) {
            return;
        }
        self.source.post(Message::Ready(Box::new(requests)));
        fence(Ordering::SeqCst);
        if self.source.is_complete() {
            for slot in slots.iter().flatten() {
                Reply::refuse(slot);
            }
        }
    }

    /// Posts `request`, then looks again at whether the source completed: a request posted after the owner's last drain
    /// is told [`CacheError::Closed`] here, by the shared slot, so it is told once, by whoever takes the listener first.
    /// (Split from `fetch` so that a test can post between the check and the post.)
    pub(super) fn send(&self, request: Request) {
        let slot = request.reply.slot();
        self.source.post(Message::Request(request));
        fence(Ordering::SeqCst);
        if self.source.is_complete() {
            Reply::refuse(&slot);
        }
    }

    /// Sets `cancel` and has the owner end the requests that wait on it.
    pub fn cancel(&self, cancel: &AtomicBool) {
        cancel.store(true, Ordering::Release);
        self.source.post(Message::Sweep);
    }

    /// Closes the cache: requests waiting and loads in flight are ended with [`CacheError::Closed`], the loads are awaited,
    /// and the handoff is sent when none is left. Requests after it are refused with the same error.
    pub fn close(&self) -> Arc<Handoff<()>> {
        let done = Handoff::new();
        if self.source.is_complete() {
            done.send(());
            return done;
        }
        self.source
            .post(Message::Close(CloseNotice::Handoff(Arc::clone(&done))));
        done
    }

    /// Runs cleanup outside the cache owner. Only the owner can confirm that its close completed.
    pub(crate) fn close_then(&self, done: impl FnOnce(bool) + Send + 'static) {
        let callback = CloseCallback::new();
        callback.send(Box::new(done));
        if self.source.is_complete() {
            Self::refuse_close(&callback);
        } else {
            self.send_close(callback);
        }
    }

    pub(super) fn send_close(&self, done: Arc<CloseCallback>) {
        if self
            .source
            .offer_close(Message::Close(CloseNotice::Callback(Arc::clone(&done))))
        {
            fence(Ordering::SeqCst);
            if !self.source.is_complete() {
                return;
            }
        }
        Self::refuse_close(&done);
    }

    fn refuse_close(done: &CloseCallback) {
        if let Some(done) = done.take() {
            done(false);
        }
    }

    /// Whether every offered copy has settled with proof that its destination may be freed.
    pub(crate) fn writes_retired(&self) -> bool {
        self.writes.load(Ordering::Acquire) == 0
    }

    /// The counters, read now.
    pub fn stats(&self) -> CacheSnapshot {
        self.stats.snapshot()
    }
}
