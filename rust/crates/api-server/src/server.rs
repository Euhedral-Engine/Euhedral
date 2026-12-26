use std::fmt::{self, Debug, Formatter};
use std::io;
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::frames::FrameBox;
use euhedral_core::ingest::{IngestSink, QueueIngestSink};
use euhedral_data_structures::sync::ClaimCell;
use euhedral_graph::Clock;
use euhedral_io::{AsyncIo, AsyncIoOptions};
use euhedral_net::{EuhedralHttpServer, HttpServerConfig, HttpServerCounters, HttpServerHandle, StopPolicy};

use crate::admission::Admission;
use crate::answer::Answerer;
use crate::backend::Backend;
use crate::frames::{once, once_or_refused};
use crate::limits::Limits;
use crate::metrics::Metrics;
use crate::planning::{Planner, RequestDefaults};
use crate::router::{ApiErrors, Router};
use crate::timers::Timers;

/// What a server needs to start.
#[derive(Clone)]
pub struct ApiConfig {
    /// The address to listen on; port 0 takes a free one (see [`ApiServer::local_addr`]).
    pub address: SocketAddr,
    pub limits: Limits,
    /// What the generating routes use. Its identity is the model name the lists and `/health` show, and its readiness
    /// is what `/health` and those routes report.
    pub backend: Arc<dyn Backend>,
    /// When the model was created, in seconds since the epoch, as the model lists show it.
    pub created_at: i64,
    /// What a request that states nothing takes, and the completion budget when it states none.
    pub defaults: RequestDefaults,
    /// The sockets' engine, when the caller has one to share: it must be attached to the lattice already, and the
    /// caller completes it. `None`: the server attaches one and completes it on release.
    pub io: Option<Arc<AsyncIo>>,
    /// The time admission, the timers and the transport read: [`Clock::wall`], or a stepped clock a test moves itself.
    pub clock: Clock,
}

impl Debug for ApiConfig {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("ApiConfig")
            .field("address", &self.address)
            .field("limits", &self.limits)
            .field("created_at", &self.created_at)
            .finish_non_exhaustive()
    }
}

/// A running server. Stop it, wait to be told, then [`release`](ApiServer::release) it before the lattice closes.
pub struct ApiServer {
    handle: HttpServerHandle,
    local_addr: SocketAddr,
    sink: Arc<QueueIngestSink>,
    timers: Arc<Timers>,
    admission: Admission,
    // The sockets' engine, held so that it outlives the server (the transport holds it weakly); `own_io` says the
    // server opened it and so completes it.
    io: Arc<AsyncIo>,
    own_io: bool,
    metrics: Arc<Metrics>,
}

impl Debug for ApiServer {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("ApiServer")
            .field("local_addr", &self.local_addr)
            .finish_non_exhaustive()
    }
}

/// Starts the server on `lattice`: it binds the address, attaches the sockets' engine (unless the config brings one),
/// the sink and the timers to the lattice and attaches the listener as a source. Every step of the server is a frame
/// of the lattice. If it fails, what it attached is completed and nothing is left running.
pub fn start(lattice: &Arc<ControlPlaneLattice>, config: ApiConfig) -> io::Result<ApiServer> {
    // Settings the planner cannot hold are refused before anything is bound.
    config
        .defaults
        .validate()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    let listener = TcpListener::bind(config.address)?;
    start_on(lattice, config, listener)
}

/// Starts the server like [`start`] on a `listener` the caller bound (to set what `TcpListener::bind` does not, such as
/// listening on both address families); `config.address` is not used.
pub fn start_on(lattice: &Arc<ControlPlaneLattice>, config: ApiConfig, listener: TcpListener) -> io::Result<ApiServer> {
    // Settings the planner cannot hold are refused before anything is bound or attached.
    config
        .defaults
        .validate()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    config
        .limits
        .validate()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    let local_addr = listener.local_addr()?;
    let sink = Arc::new(QueueIngestSink::new());
    let attach = |result: Result<_, _>| result.map(|_| ()).map_err(|e| io::Error::other(format!("{e:?}")));
    let (io, own_io) = match config.io {
        Some(io) => (io, false),
        None => (AsyncIo::attached(lattice, AsyncIoOptions::default())?, true),
    };
    let undo = |timers: Option<&Timers>| {
        sink.complete_gracefully();
        if let Some(timers) = timers {
            timers.complete();
        }
        if own_io {
            io.complete();
        }
    };
    if let Err(error) = attach(lattice.add_upstream(sink.delegate())) {
        undo(None);
        return Err(error);
    }
    let timers = match Timers::attach(lattice, config.clock.clone()) {
        Ok(timers) => Arc::new(timers),
        Err(error) => {
            undo(None);
            return Err(io::Error::other(format!("{error:?}")));
        }
    };
    let admission = Admission::new(config.backend.clone(), &config.limits, sink.clone(), timers.clone());
    let metrics = Arc::new(Metrics::new(
        config.backend.engine_report().speculative_depth,
        Metrics::wall_clock_ms(),
    ));
    #[cfg(any(test, feature = "test-support"))]
    if let Some(signal) = config.backend.observer() {
        admission.notify_on(signal.clone());
        metrics.notify_on(signal);
    }
    let planner = match Planner::new(config.backend.clone(), config.defaults, sink.clone()) {
        Ok(planner) => planner,
        Err(error) => {
            undo(Some(&timers));
            return Err(io::Error::new(io::ErrorKind::InvalidInput, error));
        }
    };
    let answerer = Answerer::new(config.backend.clone(), metrics.clone(), admission.clone(), sink.clone());
    let transport = HttpServerConfig {
        error_formatter: Arc::new(ApiErrors),
        stop_policy: StopPolicy {
            drain_limit: None,
            ..StopPolicy::default()
        },
        ..config.limits.transport()
    };
    let router = Router::new(
        config.backend,
        config.created_at,
        config.limits,
        metrics.clone(),
        planner,
        answerer,
    );
    let handle = match EuhedralHttpServer::serve_with_listener(transport, listener, lattice, &io, config.clock, router)
    {
        Ok(handle) => handle,
        Err(error) => {
            undo(Some(&timers));
            return Err(error);
        }
    };
    Ok(ApiServer {
        handle,
        local_addr,
        sink,
        timers,
        admission,
        io,
        own_io,
        metrics,
    })
}

impl ApiServer {
    /// The address the server listens on.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// The registry the routes export: what the request code records into.
    pub fn metrics(&self) -> &Arc<Metrics> {
        &self.metrics
    }

    /// What the transport counted so far.
    pub fn counters(&self) -> &Arc<HttpServerCounters> {
        self.handle.counters()
    }

    /// The admission of generations the generating routes use.
    pub fn admission(&self) -> &Admission {
        &self.admission
    }

    /// Stops the server gracefully and offers `stopped` when it is done; returns at once.
    ///
    /// The transport accepts no new connection and no new request, and the requests in flight, the waiting ones
    /// included, run to their end however long that takes; a request the transport accepted before the stop is still
    /// served. `stopped` is offered once the transport has reaped its connections and admission is empty. The caller
    /// that wants a bound calls [`stop_now`](ApiServer::stop_now) when its deadline passes.
    pub fn stop(&self, stopped: FrameBox) {
        stop_on(&self.handle, &self.admission, &self.sink, stopped);
    }

    /// Stops the server at once and returns at once; it escalates a [`stop`](ApiServer::stop) already running.
    ///
    /// The transport kills its connections and reports it once every operation it had pending is reaped, which does
    /// not wait for the backend. Only then does admission refuse the waiting entries and interrupt the running
    /// generations, which end as the backend ends them: a generation interrupted by the shutdown never reaches a
    /// client whose connection is still open. `stopped` is offered after that.
    ///
    /// A transport that drops its report unrun never killed its connections for sure: admission is forced all the
    /// same, and `stopped` is dropped unrun, which tells the caller not to [`release`](ApiServer::release) the
    /// server.
    pub fn stop_now(&self, stopped: FrameBox) {
        kill_on(&self.handle, &self.admission, &self.sink, stopped);
    }

    /// Completes everything the server opened: its sink, its timers and, if it opened it, the sockets' engine. Call it
    /// once the stop was reported (no transport operation is pending then; after [`stop_now`](ApiServer::stop_now)
    /// generations may still run, and the close of the backend below ends them) and before the lattice closes.
    ///
    /// A server whose stop was never reported (its `stopped` was dropped unrun) is dropped instead: the transport may
    /// still use what the server opened, and the forced close of the lattice strands it.
    pub fn release(self) {
        self.sink.complete_gracefully();
        self.timers.complete();
        if self.own_io {
            self.io.complete_gracefully();
        }
    }
}

/// The part of the server that holds the connections: what a stop orders admission around.
pub(crate) trait Transport {
    /// Accepts nothing new and offers `stopped` once the connections in flight ended.
    fn stop(&self, stopped: FrameBox);

    /// Kills the connections and offers `stopped` once none is left; escalates a [`stop`](Transport::stop).
    fn stop_now(&self, stopped: FrameBox);
}

impl Transport for HttpServerHandle {
    fn stop(&self, stopped: FrameBox) {
        HttpServerHandle::stop(self, stopped);
    }

    fn stop_now(&self, stopped: FrameBox) {
        HttpServerHandle::stop_now(self, stopped);
    }
}

/// [`ApiServer::stop`] over `transport`: `stopped` goes to `sink` once the transport and admission both ended.
fn stop_on(transport: &impl Transport, admission: &Admission, sink: &Arc<QueueIngestSink>, stopped: FrameBox) {
    let join = Join::new(stopped, sink.clone());
    let ended = join.clone();
    transport.stop(once(move || ended.arrive()));
    admission.drain(move || join.arrive());
}

/// [`ApiServer::stop_now`] over `transport`: admission is forced only by the transport's report, run or dropped, and
/// `stopped` goes to `sink` once the transport reported and the entries accepted their interruptions. An answer
/// latches its cut and posts the interruption before returning. Backend cancellation can follow when launch ends.
fn kill_on(transport: &impl Transport, admission: &Admission, sink: &Arc<QueueIngestSink>, stopped: FrameBox) {
    let admission = admission.clone();
    let sink = sink.clone();
    transport.stop_now(once_or_refused(move |reported| {
        if reported {
            admission.force_delivered(move || drop(sink.offer(stopped)));
        } else {
            admission.force_delivered(|| {});
        }
    }));
}

/// What a stop waits for: the transport and admission. Offers `stopped` when both arrived.
struct Join {
    remaining: AtomicUsize,
    /// Taken by the last arrival only, so it is never contended.
    stopped: ClaimCell<Option<FrameBox>>,
    sink: Arc<QueueIngestSink>,
}

impl Join {
    fn new(stopped: FrameBox, sink: Arc<QueueIngestSink>) -> Arc<Join> {
        Arc::new(Join {
            remaining: AtomicUsize::new(2),
            stopped: ClaimCell::new(Some(stopped)),
            sink,
        })
    }

    fn arrive(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        if let Some(mut claim) = self.stopped.try_claim()
            && let Some(stopped) = claim.take()
        {
            drop(self.sink.offer(stopped));
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/server.rs"]
mod tests;
