//! A server on a lattice of its own and a client that talks to it through `euhedral-net`'s client.
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "test fixture: the test thread is not a lattice worker; it waits on a channel with a bound"
)]

use std::io::{self, ErrorKind, Read, Write};
use std::mem::take;
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::slice::Iter;
use std::str::from_utf8;
use std::sync::Arc;
use std::sync::mpsc::{Sender, channel};
use std::time::{Duration, Instant};

use euhedral_core::config::{FragmentConfig, LatticeConfig};
use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::frames::FrameBox;
use euhedral_core::frames::{FrameError, FrameHeader};
use euhedral_core::impls::{BaseCloneableObject, DefaultExecutor};
use euhedral_graph::Clock;
use euhedral_graph::testing::StepClock;
use euhedral_hardware_utils::affinity;
use euhedral_inference_api_server::scripted::ScriptedBackend;
use euhedral_inference_api_server::{ApiConfig, ApiServer, EngineReport, Limits, RequestDefaults, start};
use euhedral_inference_runtime::OnceFrame;
use euhedral_io::{AsyncIo, AsyncIoOptions};
use euhedral_net::client::{
    AlpnPreference, CallOptions, ClientConfig, ClientResponseHandler, EuhedralHttpClient, NetError,
};
use euhedral_net::{
    Authority, HeaderList, HeaderName, HeaderValue, Method, Piece, PieceChain, RequestHead, ResponseHead, Scheme,
};

/// A frame that calls `work` once on a worker.
pub fn once(work: impl FnOnce() + Send + 'static) -> FrameBox {
    OnceFrame::unordered(0, move |ran| {
        if ran {
            work();
        }
    })
    .into_box()
}

/// The bound of a test that waits for something that never happens: a hang guard, not a speed limit. No test passes or
/// fails on how fast the host ran it, so the bound is long enough that a loaded host never reaches it.
pub const HANG_GUARD: Duration = Duration::from_secs(120);

/// A lattice on at most `cpus` of the CPUs this process may use (`None`: the default worker count).
pub fn lattice(cpus: Option<usize>) -> Arc<ControlPlaneLattice> {
    let cloneable = BaseCloneableObject::new(FragmentConfig::default(), DefaultExecutor::new());
    let mut config = LatticeConfig::new(Arc::new(cloneable));
    config.name = "api-server-test".into();
    config.shard_name = "api-server-test".into();
    if let Some(count) = cpus {
        config.allowed_cpus = affinity::base_mask().iter().take(count).collect();
    }
    config.shutdown_timeout = HANG_GUARD;
    config.startup_timeout = HANG_GUARD;
    let lattice = ControlPlaneLattice::new(config).expect("a lattice");
    lattice.start().expect("a started lattice");
    lattice
}

/// Time that only the test moves: the server's clock reads it, and a timer of the server fires, as a frame of the
/// lattice, when the test moves it to the timer's deadline or past it.
pub struct Stepped {
    step: Arc<StepClock>,
    clock: Clock,
}

impl Stepped {
    pub fn new() -> Arc<Stepped> {
        let step = StepClock::new();
        Arc::new(Stepped {
            clock: Clock::stepped(step.clone()),
            step,
        })
    }

    /// The clock the server and its timers read.
    pub fn clock(&self) -> Clock {
        self.clock.clone()
    }

    /// The moment now on the stepped clock.
    pub fn now(&self) -> Instant {
        self.clock.now()
    }

    /// Moves the clock on by `by`; the timers that are due fire.
    pub fn advance(&self, by: Duration) {
        self.step.advance_by(by);
    }
}

/// A request to send.
pub struct Request {
    method: Method,
    target: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    pub fn new(method: Method, target: &str) -> Request {
        Request {
            method,
            target: target.to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
        }
    }

    pub fn header(mut self, name: &str, value: &str) -> Request {
        self.headers.push((name.to_owned(), value.to_owned()));
        self
    }

    pub fn with_body(mut self, body: impl AsRef<[u8]>) -> Request {
        self.body = body.as_ref().to_vec();
        self
    }
}

/// An answer, collected whole.
#[derive(Debug)]
pub struct Response {
    pub status: u16,
    pub headers: Headers,
    pub body: Vec<u8>,
}

/// The fields of an answer, in the order they arrived.
#[derive(Debug)]
pub struct Headers(pub Vec<(String, String)>);

impl Headers {
    /// The first value of the field `name` (any case).
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(field, _)| field.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    pub fn iter(&self) -> Iter<'_, (String, String)> {
        self.0.iter()
    }
}

/// The name with each word capitalized, as the API writes its headers.
fn title_case(name: &str) -> String {
    name.split('-')
        .map(|word| {
            let mut chars = word.chars();
            chars
                .next()
                .map(|first| first.to_ascii_uppercase().to_string() + &chars.as_str().to_ascii_lowercase())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>()
        .join("-")
}

/// Collects a response and reports it, once, on a channel.
struct Collect {
    status: u16,
    headers: HeaderList,
    body: Vec<u8>,
    done: Option<Sender<Result<Response, NetError>>>,
}

impl ClientResponseHandler for Collect {
    fn on_head(&mut self, head: ResponseHead, _header: &mut FrameHeader) -> Result<(), FrameError> {
        self.status = head.status;
        self.headers = head.headers;
        Ok(())
    }

    fn on_pieces(&mut self, pieces: PieceChain, _header: &mut FrameHeader) -> Result<(), FrameError> {
        for piece in pieces.iter() {
            self.body.extend_from_slice(piece.as_slice());
        }
        Ok(())
    }

    fn on_complete(&mut self, _trailers: Option<HeaderList>, _header: &mut FrameHeader) -> Result<(), FrameError> {
        if let Some(done) = self.done.take() {
            let headers = self
                .headers
                .iter()
                .map(|field| {
                    (
                        title_case(&String::from_utf8_lossy(field.name.as_bytes())),
                        String::from_utf8_lossy(field.value.as_bytes()).into_owned(),
                    )
                })
                .collect();
            done.send(Ok(Response {
                status: self.status,
                headers: Headers(headers),
                body: take(&mut self.body),
            }))
            .ok();
        }
        Ok(())
    }

    fn on_error(&mut self, error: NetError) {
        if let Some(done) = self.done.take() {
            done.send(Err(error)).ok();
        }
    }
}

/// A client of the server under test: the net crate's HTTP client on the test's lattice.
pub struct Client {
    inner: EuhedralHttpClient,
}

impl Client {
    /// A client on `lattice`, whose sockets are `io` (attached to it already).
    pub fn start(lattice: &Arc<ControlPlaneLattice>, io: &Arc<AsyncIo>) -> Client {
        let inner =
            EuhedralHttpClient::start(ClientConfig::default(), lattice, io, Clock::wall()).expect("a started client");
        Client { inner }
    }

    /// One request to `addr`, and the answer or the client's error.
    pub fn try_call(
        &self,
        addr: SocketAddr,
        request_to_send: &Request,
        alpn: AlpnPreference,
    ) -> Result<Response, NetError> {
        let (tx, rx) = channel();
        let mut head = RequestHead::new(
            request_to_send.method.clone(),
            Piece::from(request_to_send.target.clone().into_bytes()),
        )
        .with_scheme(Scheme::Http)
        .with_authority(Authority::parse_static("t").expect("an authority"));
        for (name, value) in &request_to_send.headers {
            head.headers.push(
                HeaderName::from_bytes(name.as_bytes()).expect("a header name"),
                HeaderValue::from_bytes(value.as_bytes()).expect("a header value"),
            );
        }
        let body = if request_to_send.body.is_empty() {
            PieceChain::empty()
        } else {
            PieceChain::single(Piece::from(request_to_send.body.clone()))
        };
        let options = CallOptions::default().with_explicit_addr(addr).with_alpn(alpn);
        let handler = Collect {
            status: 0,
            headers: HeaderList::new(),
            body: Vec::new(),
            done: Some(tx),
        };
        if self.inner.unary(head, body, options, handler).is_err() {
            panic!("the client refused the call");
        }
        rx.recv_timeout(HANG_GUARD).expect("the client reported")
    }

    /// One request to `addr` over HTTP/1.1, which must be answered.
    pub fn call(&self, addr: SocketAddr, request_to_send: &Request) -> Response {
        self.try_call(addr, request_to_send, AlpnPreference::Http1Only)
            .expect("an answer")
    }

    /// Stops the client and waits (bounded) for it to say so.
    pub fn stop(&self) {
        let (tx, rx) = channel();
        self.inner.stop(once(move || {
            tx.send(()).ok();
        }));
        rx.recv_timeout(HANG_GUARD).expect("the client did not stop");
    }
}

/// Limits small enough to cross in a test.
pub fn small_limits() -> Limits {
    Limits {
        max_body_bytes: 64,
        over_limit_read_bytes: 1024,
        max_connections: 16,
        read_limit: None,
        idle_limit: None,
        write_limit: None,
        ..Limits::default()
    }
}

pub const CREATED: i64 = 1_715_935_800;

pub struct Fixture {
    pub lattice: Arc<ControlPlaneLattice>,
    pub backend: Arc<ScriptedBackend>,
    pub server: ApiServer,
    pub addr: SocketAddr,
    pub client: Client,
    io: Arc<AsyncIo>,
}

impl Fixture {
    pub fn start() -> Fixture {
        Fixture::with(small_limits(), Some(2))
    }

    pub fn with(limits: Limits, cpus: Option<usize>) -> Fixture {
        Fixture::reporting(limits, cpus, EngineReport::default())
    }

    /// A server whose backend reports `report` for the metrics.
    pub fn reporting(limits: Limits, cpus: Option<usize>, report: EngineReport) -> Fixture {
        Fixture::build(limits, cpus, report, Clock::wall())
    }

    /// A server on a clock the test moves: its limits pass when [`Stepped::advance`] reaches them.
    pub fn timed(limits: Limits) -> (Fixture, Arc<Stepped>) {
        let stepped = Stepped::new();
        let fixture = Fixture::build(limits, Some(2), EngineReport::default(), stepped.clock());
        (fixture, stepped)
    }

    /// The error a server refuses to start with on `limits`.
    pub fn refused(limits: Limits) -> io::Error {
        let lattice = lattice(Some(2));
        let backend = ScriptedBackend::on(&lattice);
        let config = ApiConfig {
            address: "127.0.0.1:0".parse().expect("an address"),
            limits,
            backend,
            defaults: RequestDefaults::default(),
            io: None,
            clock: Clock::wall(),
            created_at: CREATED,
        };
        let refusal = start(&lattice, config).expect_err("a refusal");
        lattice.close();
        refusal
    }

    fn build(limits: Limits, cpus: Option<usize>, report: EngineReport, clock: Clock) -> Fixture {
        let lattice = lattice(cpus);
        let backend = ScriptedBackend::on(&lattice);
        backend.set_engine_report(report);
        let io = AsyncIo::attached(&lattice, AsyncIoOptions::default()).expect("an AsyncIo");
        let config = ApiConfig {
            address: "127.0.0.1:0".parse().expect("an address"),
            limits,
            backend: backend.clone(),
            defaults: RequestDefaults::default(),
            io: Some(io.clone()),
            clock: clock.clone(),
            created_at: CREATED,
        };
        let server = start(&lattice, config).expect("a started server");
        let client = Client::start(&lattice, &io);
        let addr = server.local_addr();
        Fixture {
            lattice,
            backend,
            server,
            addr,
            client,
            io,
        }
    }

    /// Blocks until `condition` holds, re-checked each time the backend or admission reports a change. Fails with
    /// `what` if it never does.
    pub fn until(&self, what: &str, condition: impl FnMut() -> bool) {
        assert!(
            self.backend.signal().wait(HANG_GUARD, condition),
            "never happened: {what}; admission {:?}",
            self.server.admission().counts()
        );
    }

    /// One request over HTTP/1.1, and the answer or the client's error.
    pub fn try_call(&self, request_to_send: &Request) -> Result<Response, NetError> {
        self.client
            .try_call(self.addr, request_to_send, AlpnPreference::Http1Only)
    }

    /// One request, with the protocol the client is told to use.
    pub fn try_call_over(&self, request_to_send: &Request, alpn: AlpnPreference) -> Result<Response, NetError> {
        self.client.try_call(self.addr, request_to_send, alpn)
    }

    pub fn call(&self, request_to_send: &Request) -> Response {
        self.try_call(request_to_send).expect("an answer")
    }

    /// A request.
    pub fn req(method: Method, target: &str) -> Request {
        Request::new(method, target)
    }

    pub fn get(&self, target: &str) -> Response {
        self.call(&Fixture::req(Method::Get, target))
    }

    pub fn post(&self, target: &str, content_type: Option<&str>, body: &str) -> Response {
        let mut post = Fixture::req(Method::Post, target);
        if let Some(content_type) = content_type {
            post = post.header("Content-Type", content_type);
        }
        self.call(&post.with_body(body))
    }

    /// Stops the server gracefully, waits for the report and releases everything.
    pub fn finish(self) {
        self.stop();
        self.finish_after_stop();
    }

    /// Releases everything of a server that was stopped.
    pub fn finish_after_stop(self) {
        let Fixture {
            lattice,
            backend,
            server,
            client,
            io,
            ..
        } = self;
        let counters = server.counters().clone();
        assert_eq!(counters.active_connections(), 0, "a connection is still counted");
        server.release();
        client.stop();
        backend.release();
        io.complete_gracefully();
        lattice.close();
    }

    /// Stops the server gracefully and waits (bounded) for it to say so.
    pub fn stop(&self) {
        let (tx, rx) = channel();
        self.server.stop(once(move || {
            tx.send(()).ok();
        }));
        rx.recv_timeout(HANG_GUARD)
            .expect("the server did not report that it stopped");
    }

    /// Stops the server at once and waits (bounded) for it to say so.
    pub fn stop_now(&self) {
        let (tx, rx) = channel();
        self.server.stop_now(once(move || {
            tx.send(()).ok();
        }));
        rx.recv_timeout(HANG_GUARD)
            .expect("the server did not report that it stopped");
    }
}

/// The response's headers as written, without the transport's own `Connection`.
pub fn headers(response: &Response) -> Vec<(String, String)> {
    response
        .headers
        .iter()
        .filter(|(name, _)| !name.eq_ignore_ascii_case("connection"))
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect()
}

/// The headers of a JSON answer with a body of `length` bytes.
pub fn json_headers(length: usize) -> Vec<(String, String)> {
    vec![
        ("Content-Type".to_owned(), "application/json".to_owned()),
        ("Content-Length".to_owned(), length.to_string()),
    ]
}

pub fn text(response: &Response) -> &str {
    from_utf8(&response.body).expect("a UTF-8 body")
}

/// Asserts a JSON answer: status, the headers the API sets and the exact body.
pub fn assert_json(response: &Response, status: u16, body: &str) {
    assert_eq!(response.status, status, "{}", text(response));
    assert_eq!(headers(response), json_headers(body.len()));
    assert_eq!(text(response), body);
}

/// A plain socket to the server, for what the client cannot do: send a request in parts, hold a connection open.
pub struct Raw {
    stream: TcpStream,
    /// The start of a multi-byte character whose end has not arrived yet.
    held: Vec<u8>,
}

/// The text of `held` followed by `fresh`, without a character cut by the end of a read: the cut start stays in `held`
/// for the next read, so the text has the bytes of the wire, whatever the sizes of the reads.
pub fn utf8_text(held: &mut Vec<u8>, fresh: &[u8]) -> String {
    held.extend_from_slice(fresh);
    let whole = match from_utf8(held) {
        Ok(text) => held.len().min(text.len()),
        Err(error) if error.error_len().is_none() => error.valid_up_to(),
        Err(_) => held.len(),
    };
    let rest = held.split_off(whole);
    let text = String::from_utf8_lossy(held).into_owned();
    *held = rest;
    text
}

impl Raw {
    pub fn connect(addr: SocketAddr) -> Raw {
        Raw::try_connect(addr).expect("a connection")
    }

    /// Connects to `addr`; an `Err` is a server that refuses or resets the connection.
    pub fn try_connect(addr: SocketAddr) -> io::Result<Raw> {
        let stream = TcpStream::connect_timeout(&addr, HANG_GUARD)?;
        Ok(Raw {
            stream,
            held: Vec::new(),
        })
    }

    /// Whether `kind` is how a closed or closing server refuses a connect or a write; a timeout is not.
    pub fn is_refusal(kind: ErrorKind) -> bool {
        matches!(
            kind,
            ErrorKind::ConnectionRefused
                | ErrorKind::ConnectionReset
                | ErrorKind::ConnectionAborted
                | ErrorKind::BrokenPipe
        )
    }

    pub fn send(&mut self, bytes: &str) {
        self.try_send(bytes).expect("a write");
    }

    /// Writes `bytes`; an `Err` is a connection the server has already closed.
    pub fn try_send(&mut self, bytes: &str) -> io::Result<()> {
        self.stream.write_all(bytes.as_bytes())
    }

    /// Closes the sending side only: the client still reads, as one that has sent its whole request does.
    pub fn half_close(&mut self) {
        self.stream.shutdown(Shutdown::Write).expect("a half close");
    }

    /// What arrives within `wait`, possibly nothing; `None` once the server has closed and nothing is left.
    pub fn read_for(&mut self, wait: Duration) -> Option<String> {
        self.stream.set_read_timeout(Some(wait)).expect("a read timeout");
        let mut buffer = [0u8; 4096];
        let read = loop {
            match self.stream.read(&mut buffer) {
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                other => break other,
            }
        };
        match read {
            Ok(0) => None,
            Ok(count) => Some(utf8_text(&mut self.held, &buffer[..count])),
            Err(error) if matches!(error.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => Some(String::new()),
            Err(error) if matches!(error.kind(), ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted) => None,
            Err(error) => panic!("a read failed: {error}"),
        }
    }

    /// Reads until `needle` has arrived, within the hang guard.
    pub fn read_until(&mut self, needle: &str) -> String {
        let end = Instant::now() + HANG_GUARD;
        let mut seen = String::new();
        while !seen.contains(needle) {
            assert!(Instant::now() < end, "no {needle:?} in {seen:?}");
            match self.read_for(Duration::from_millis(200)) {
                Some(more) => seen.push_str(&more),
                None => panic!("the server closed before {needle:?}; seen {seen:?}"),
            }
        }
        seen
    }

    /// Whether the server closes the connection within the hang guard.
    pub fn closed_by_server(&mut self) -> bool {
        self.read_to_close().is_some()
    }

    /// Everything the server sends until it closes the connection, or `None` if it does not within the hang guard.
    pub fn read_to_close(&mut self) -> Option<String> {
        let mut seen = String::new();
        let end = Instant::now() + HANG_GUARD;
        while Instant::now() < end {
            match self.read_for(Duration::from_millis(200)) {
                Some(more) => seen.push_str(&more),
                None => return Some(seen),
            }
        }
        None
    }
}
