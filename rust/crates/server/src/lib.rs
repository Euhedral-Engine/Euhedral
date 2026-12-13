//! The server's life: bind the address, start the backend, serve the API, wait for the request to stop, stop in order, and say which
//! exit code the process ends with.
//!
//! The functions here are the whole of `main` apart from the process's edge (arguments, the logger, the signals): the
//! backend comes in through a start function and the stop request through a wait function, so a test drives them with
//! a scripted backend and a closure, and the binary drives them with the engine and the signals.
//!
//! The shutdown of [`serve`] is the owner's, from the top down, under one deadline (`server.shutdown-timeout` after the
//! stop request):
//! 1. The wait function returns: the stop was requested.
//! 2. [`ApiServer::stop`] accepts no new connection or request and lets the requests in flight, the waiting ones
//!    included, run to their end. When the server reports it is empty before the deadline, it is released and the
//!    backend closes gracefully ([`Close::Graceful`]) within what is left of the deadline.
//! 3. When the deadline passes first, [`ApiServer::stop_now`] kills the connections and the backend closes by force
//!    ([`Close::Forced`]), bottom up, and every generation ends. The connections are killed at once; the close below
//!    starts on the transport's report that they are, with no second deadline. The server is released before the
//!    backend closes, unless the transport dropped its report unrun: that is logged, the server is not released, and
//!    the close goes on.
//!
//! This crate is a binary: its main thread may block, and does, only to wait for the stop request and for the server's
//! report that it stopped. A packaged binary must be built with `-p euhedral-inference-server --bin euhedral-server`:
//! building the workspace's tests unifies the hidden `scripted` feature into it.
#![cfg_attr(not(test), warn(unreachable_pub))]
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a binary: the main thread waits for the stop request and for the server's report that it stopped"
)]

pub mod engine;
pub mod exit_codes;
mod logger;
#[cfg(feature = "scripted")]
pub mod scripted;
pub mod signals;

use std::ffi::OsString;
use std::fmt::{self, Debug, Formatter};
use std::io;
use std::io::{Write, stderr};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::frames::FrameBox;
use euhedral_graph::Clock;
use euhedral_inference_api_server::{ApiConfig, Backend, Limits, RequestDefaults, start_on};
use euhedral_inference_runtime::OnceFrame;
use euhedral_inference_settings::{Auto, Settings, load};
use euhedral_io::AsyncIo;
use socket2::{Domain, Socket, Type};

pub use euhedral_inference_api_server::ApiServer;
pub use logger::install_logger;

use crate::exit_codes::{EXIT_START_FAILED, signal_name};

const SETTINGS_HELP: &str = "The settings and their environment variables are listed in docs/OPERATIONS.md.";

/// A started backend and what stops it.
#[must_use = "the backend is running: its shutdown must run"]
pub struct Started {
    /// The lattice the server's frames run on.
    pub lattice: Arc<ControlPlaneLattice>,
    /// What the generating routes use.
    pub backend: Arc<dyn Backend>,
    /// The asynchronous I/O attached to the lattice, which the server's sockets use; `None`: the server opens its own.
    pub io: Option<Arc<AsyncIo>>,
    /// Stops the backend and closes the lattice as asked, once the server is released (a graceful close) or after the
    /// connections were killed (a forced one). Runs on the main thread and returns when the close is done.
    pub shutdown: Box<dyn FnOnce(Close) -> Result<(), String>>,
}

/// How the backend closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Close {
    /// Top down: what is in flight finishes, within `deadline`, the owner's.
    Graceful(Instant),
    /// Bottom up: the lattice closes at once and each layer drops what it holds.
    Forced,
}

impl Debug for Started {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("Started").finish_non_exhaustive()
    }
}

/// Why the backend did not start: the step that failed and the messages of its causes, outermost first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StartError {
    /// What was being done, such as `Loading the model`.
    pub step: String,
    pub causes: Vec<String>,
    /// The device is what failed (no driver, no card, no memory): the report then names what the engine needs.
    pub device: bool,
}

impl StartError {
    /// A failed `step` for the reasons `causes`.
    pub fn new(step: impl Into<String>, causes: impl IntoIterator<Item = impl Into<String>>) -> StartError {
        StartError {
            step: step.into(),
            causes: causes.into_iter().map(Into::into).collect(),
            device: false,
        }
    }

    /// The text printed on the error stream: what failed, in the messages of its causes, and what to change.
    pub fn report(&self) -> String {
        let action = if self.device {
            format!(
                "The engine needs the NVIDIA driver, the CUDA 13 runtime libraries, and a Blackwell GPU (compute \
                 capability 12.x) this process can see: check nvidia-smi, and in a container pass the GPU \
                 (docker run --gpus all). {SETTINGS_HELP}"
            )
        } else {
            format!("Correct what the message names. {SETTINGS_HELP}")
        };
        failure_report(
            &format!("{} failed:\n\n    {}", self.step, self.causes.join("\n    caused by: ")),
            &action,
        )
    }
}

fn failure_report(description: &str, action: &str) -> String {
    format!(
        "\n***************************\nAPPLICATION FAILED TO START\n***************************\n\nDescription:\n\n\
         {description}\n\nAction:\n\n{action}\n"
    )
}

/// The report of a server that could not listen on `host` and `port`, the values of `server.host` and `server.port`.
fn bind_report(host: IpAddr, port: u16, error: &io::Error) -> String {
    if error.kind() == io::ErrorKind::AddrInUse {
        failure_report(
            &format!("Web server failed to start. Port {port} was already in use on server.host {host}."),
            &format!(
                "Identify and stop the process that's listening on port {port} or configure this application to \
                 listen on another port."
            ),
        )
    } else {
        failure_report(
            &format!("Web server failed to start on server.host {host}, server.port {port}:\n\n    {error}"),
            &format!("Correct what the message names. {SETTINGS_HELP}"),
        )
    }
}

/// The report of a server that could not start serving on the address it bound: the failing step's own message.
fn serve_report(host: IpAddr, port: u16, error: &io::Error) -> String {
    if error.kind() == io::ErrorKind::AddrInUse {
        return bind_report(host, port, error);
    }
    failure_report(
        &format!("Web server failed to start serving on {host}:{port}:\n\n    {error}"),
        &format!("Correct what the message names. {SETTINGS_HELP}"),
    )
}

/// The limits of the server the settings state. `server.shutdown-timeout` is not among them: it is the owner's.
pub fn limits(settings: &Settings) -> Limits {
    let requests = &settings.server.requests;
    Limits {
        max_body_bytes: usize::try_from(requests.max_body_size.bytes()).unwrap_or(usize::MAX),
        max_queued: usize::try_from(requests.max_queued).unwrap_or(usize::MAX),
        request_limit: requests.timeout,
        max_stream_tx_bytes: match requests.max_stream_buffer {
            Auto::Auto => None,
            Auto::Value(size) => Some(usize::try_from(size.bytes()).unwrap_or(usize::MAX)),
        },
        ..Limits::default()
    }
}

/// What a request that states nothing takes, from the settings.
pub fn defaults(settings: &Settings) -> RequestDefaults {
    RequestDefaults {
        temperature: settings.sampling.temperature,
        top_k: i32::try_from(settings.sampling.top_k).unwrap_or(i32::MAX),
        top_p: settings.sampling.top_p,
        max_tokens: i32::try_from(settings.server.requests.default_max_tokens).unwrap_or(i32::MAX),
    }
}

/// Binds `host` and `port`, on that address only, without listening: a connection is refused until [`listen`] runs.
/// The unspecified IPv6 address `::` is every interface: both families on one socket where the host has IPv6, else
/// IPv4. Fails for an address the machine does not own and for one that is already listened on. Two sockets of this
/// server that are bound and not yet listening do not exclude each other on Linux (`SO_REUSEADDR`): that case fails
/// at [`listen`].
fn bind(host: IpAddr, port: u16) -> io::Result<Socket> {
    let bind_one = |address: IpAddr| -> io::Result<Socket> {
        let domain = if address.is_ipv6() { Domain::IPV6 } else { Domain::IPV4 };
        let socket = Socket::new(domain, Type::STREAM, None)?;
        if address.is_ipv6() && address.is_unspecified() {
            socket.set_only_v6(false)?;
        }
        // As the standard library does on Unix; on Windows the option would let another process take the port.
        #[cfg(unix)]
        socket.set_reuse_address(true)?;
        socket.bind(&SocketAddr::new(address, port).into())?;
        Ok(socket)
    };
    if host != IpAddr::V6(Ipv6Addr::UNSPECIFIED) {
        return bind_one(host);
    }
    // Windows lets a dual-stack socket take a port another program holds on IPv4 only, so the IPv4 side is tried first
    // (and released at once): the start fails with the same address-in-use error as elsewhere.
    #[cfg(windows)]
    drop(bind_one(IpAddr::V4(Ipv4Addr::UNSPECIFIED))?);
    match bind_one(host) {
        Err(error) if error.kind() != io::ErrorKind::AddrInUse => {
            log::info!("listening on IPv6 is not possible ({error}): IPv4 only");
            bind_one(IpAddr::V4(Ipv4Addr::UNSPECIFIED))
        }
        other => other,
    }
}

/// Starts listening on a socket [`bind`] bound: connections queue from here on.
fn listen(socket: Socket) -> io::Result<TcpListener> {
    socket.listen(1024)?;
    Ok(socket.into())
}

static PROCESS_START: OnceLock<Instant> = OnceLock::new();

/// Marks the start of the process, which the start time of the log is counted from. The first call counts; `main` makes
/// it before it reads anything.
pub fn mark_process_start() {
    PROCESS_START.get_or_init(Instant::now);
}

/// Binds `settings.server.host` and `settings.server.port` (that address only; connections are refused while the
/// backend loads), then starts the backend with `start_backend`, listens, serves the API on the socket, calls
/// `wait_for_stop` with the address the server listens on and, when it returns, stops (see the crate documentation).
/// Returns the process's exit code: what `wait_for_stop` returned after a stop, [`EXIT_START_FAILED`] when the address
/// could not be listened on or the backend did not start (the report is on the error stream).
///
/// `wait_for_stop` is where the caller installs its signals and blocks until the first one; it returns the exit code
/// of that stop (128 plus the signal's number). The stop is graceful for up to `server.shutdown-timeout`, then forced.
pub fn serve(
    settings: &Settings,
    start_backend: impl FnOnce(&Settings) -> Result<Started, StartError>,
    wait_for_stop: impl FnOnce(SocketAddr) -> u8,
) -> u8 {
    let host = settings.server.host;
    let port = settings.server.port;
    let socket = match bind(host, port) {
        Ok(socket) => socket,
        Err(error) => {
            say(&bind_report(host, port, &error));
            return EXIT_START_FAILED;
        }
    };
    // The limits are refused before the backend loads: a refusal that waits for the model wastes its load.
    let limits = limits(settings);
    if let Err(error) = limits.validate() {
        say(&format!("invalid server settings: {error}"));
        return EXIT_START_FAILED;
    }
    let started = match start_backend(settings) {
        Ok(started) => started,
        Err(error) => {
            say(&error.report());
            return EXIT_START_FAILED;
        }
    };
    let Started {
        lattice,
        backend,
        io,
        shutdown,
    } = started;
    let model = backend.model_id().to_owned();
    let config = ApiConfig {
        address: SocketAddr::new(host, port),
        limits,
        backend,
        created_at: now_seconds(),
        defaults: defaults(settings),
        io,
        clock: Clock::wall(),
    };
    let timeout = settings.server.shutdown_timeout;
    let started = listen(socket).and_then(|listener| start_on(&lattice, config, listener));
    let server = match started {
        Ok(server) => server,
        Err(error) => {
            say(&serve_report(host, port, &error));
            stop_backend(shutdown, Close::Forced);
            return EXIT_START_FAILED;
        }
    };
    log::info!("Listening on {}, serving model {model}", server.local_addr());
    if let Some(start) = PROCESS_START.get() {
        log::info!("Started in {:.3} seconds", start.elapsed().as_secs_f64());
    }
    let code = wait_for_stop(server.local_addr());
    log::info!("{}: shutting down", signal_name(code));
    // The one deadline of the stop: the requests in flight finish before it, or the close is forced.
    let deadline = Instant::now() + timeout;
    let (stopped, reported) = channel();
    server.stop(report(stopped));
    match reported.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(()) => {
            server.release();
            stop_backend(shutdown, Close::Graceful(deadline));
        }
        Err(_) => {
            log::warn!("the requests in flight did not end within {timeout:?}: closing by force");
            let (killed, connections) = channel();
            server.stop_now(report(killed));
            // The connections are killed, and the requests in flight interrupted, before anything below closes. The
            // wait has no bound of its own: the transport reports the kill once the operations it had pending are
            // reaped, and a transport that held its report forever would hold the process here. A send cancelled on a
            // peer that reads nothing ends once (euhedral-io's
            // `a_cancelled_send_to_a_peer_with_full_buffers_ends_once_and_a_limited_one_times_out`), the escalation
            // closes a stalled stream at once (euhedral-net's
            // `escalate_now_closes_stalled_stream_tx_budget_clears_credits_and_wakes_on_writable`), and the whole stop
            // ends at the timeout (`a_stop_that_a_hung_generation_outlasts_is_forced_at_the_timeout`). A report dropped
            // unrun reads as a disconnect: admission was forced all the same, and the server, whose transport may still
            // use what it opened, is not released.
            if connections.recv().is_ok() {
                server.release();
            } else {
                log::error!(
                    "the transport never reported its connections killed: the server is left to the lattice's close"
                );
                drop(server);
            }
            stop_backend(shutdown, Close::Forced);
        }
    }
    log::info!("Stopped");
    code
}

/// A frame that sends `()` on `reported` when it runs. One that never runs drops the sender: the receiver then reads a
/// disconnect, which it treats as no report.
fn report(reported: Sender<()>) -> FrameBox {
    OnceFrame::unordered(0, move |ran| {
        if ran {
            reported.send(()).ok();
        }
    })
    .into_box()
}

fn stop_backend(shutdown: Box<dyn FnOnce(Close) -> Result<(), String>>, close: Close) {
    if let Err(error) = shutdown(close) {
        log::error!("closing the backend failed: {error}");
    }
}

fn now_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX))
}

/// Prints `text` and a line end on the error stream. A closed stream is not an error of the process: nothing is lost
/// that anyone could read.
pub fn say(text: &str) {
    let mut error = stderr().lock();
    writeln!(error, "{text}").ok();
}

/// The settings the file named by `--config` (or `--config=`, else `EUHEDRAL_CONFIG`) and the environment give; on
/// failure every problem, each as one line.
pub fn load_settings(args: &[OsString], env: &dyn Fn(&str) -> Option<String>) -> Result<Settings, Vec<String>> {
    load(args, env).map_err(|errors| errors.0.iter().map(|problem| problem.message().to_owned()).collect())
}

/// The arguments of `args` that are neither `--config` with its value nor `--config=...`.
pub fn ignored_arguments(args: &[OsString]) -> Vec<String> {
    let mut ignored = Vec::new();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        if arg == "--config" {
            rest.next();
        } else if !arg
            .to_str()
            .is_some_and(|text| text.starts_with("--config=") || text.starts_with("--scripted-"))
        {
            ignored.push(arg.to_string_lossy().into_owned());
        }
    }
    ignored
}

#[cfg(test)]
mod tests {
    use euhedral_inference_settings::{ByteSize, ModelSettings};

    use super::*;

    #[test]
    fn the_listener_binds_the_configured_address_only() -> io::Result<()> {
        let host = IpAddr::V4(Ipv4Addr::LOCALHOST);
        let bound = listen(bind(host, 0)?)?.local_addr()?;
        assert_eq!(bound.ip(), host);
        assert_ne!(bound.port(), 0);
        Ok(())
    }

    #[test]
    fn a_stream_buffer_below_the_least_is_refused_before_the_backend_starts() -> Result<(), String> {
        let mut settings = Settings::with_model(ModelSettings::default());
        settings.server.host = IpAddr::V4(Ipv4Addr::LOCALHOST);
        settings.server.port = 0;
        let below = ByteSize::parse("1KiB")?;
        settings.server.requests.max_stream_buffer = Auto::Value(below);
        let code = serve(
            &settings,
            |_| panic!("the backend started with a stream buffer the server refuses"),
            |_| panic!("the server listened with a stream buffer it refuses"),
        );
        assert_eq!(code, EXIT_START_FAILED);
        Ok(())
    }

    #[test]
    fn a_host_that_cannot_be_bound_is_an_error_not_a_fallback() {
        // 192.0.2.0/24 is reserved for documentation: no interface owns it.
        let unowned = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1));
        assert!(bind(unowned, 0).is_err());
    }
}
