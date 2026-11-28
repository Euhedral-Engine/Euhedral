//! The server's life: bind the address, start the backend, serve the API, wait for the request to stop, stop in order, and say which
//! exit code the process ends with.
//!
//! The functions here are the whole of `main` apart from the process's edge (arguments, the logger, the signals): the
//! backend comes in through a start function and the stop request through a wait function, so a test drives them with
//! a scripted backend and a closure, and the binary drives them with the engine and the signals.
//!
//! The shutdown order of [`serve`]:
//! 1. The wait function returns: the stop was requested.
//! 2. [`ApiServer::stop`] stops accepting at once and lets the requests in flight, the waiting ones included, finish
//!    for up to the drain window ([`DRAIN_WINDOW`]). Then admission refuses the requests that still wait with 503
//!    "shutting down", interrupts the running generations with "Generation was interrupted by server shutdown." and
//!    waits for them up to the shutdown window ([`SHUTDOWN_WINDOW`]), after which it tells them to give up.
//! 3. The server is released (its sink, its timers and its sockets' engine are completed).
//! 4. The backend's own shutdown (`Started::shutdown`) closes the engine and its lattice, within
//!    `server.shutdown-timeout`.
//!
//! This crate is a binary: its main thread may block, and does, only to wait for the stop request and for the server's
//! report that it stopped. A packaged binary must be built with `-p euhedral-inference-server --bin euhedral-server`:
//! building the workspace's tests unifies the hidden `scripted` feature into it.
#![allow(
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "a binary: the main thread waits for the stop request and for the server's report that it stopped"
)]

pub mod engine;
mod logger;
#[cfg(feature = "scripted")]
pub mod scripted;
pub mod signals;

use std::ffi::OsString;
use std::fmt::{self, Debug, Formatter};
use std::io;
use std::io::{Write, stderr};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener};
use std::sync::mpsc::channel;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_inference_api_server::{ApiConfig, Backend, Limits, RequestDefaults, once, start_on};
use euhedral_inference_settings::{Settings, load};
use socket2::{Domain, Socket, Type};

pub use euhedral_inference_api_server::ApiServer;
pub use logger::install_logger;

/// The exit code when the settings cannot be used.
pub const EXIT_INVALID_SETTINGS: u8 = 2;
/// The exit code when the backend or the server did not start.
pub const EXIT_START_FAILED: u8 = 1;
/// The exit code of a stop by SIGTERM (128 plus the signal's number), and by SIGINT.
pub const EXIT_SIGTERM: u8 = 143;
pub const EXIT_SIGINT: u8 = 130;

/// How long a stop lets the requests in flight, the waiting ones included, run on before it refuses and interrupts them.
pub const DRAIN_WINDOW: Duration = Duration::from_secs(30);
/// How long a stop waits for the interrupted generations to end.
pub const SHUTDOWN_WINDOW: Duration = Duration::from_secs(30);

/// The two windows of a stop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopWindows {
    /// See [`DRAIN_WINDOW`].
    pub drain: Duration,
    /// See [`SHUTDOWN_WINDOW`].
    pub shutdown: Duration,
}

impl Default for StopWindows {
    fn default() -> StopWindows {
        StopWindows {
            drain: DRAIN_WINDOW,
            shutdown: SHUTDOWN_WINDOW,
        }
    }
}

const SETTINGS_HELP: &str = "The settings and their environment variables are listed in docs/OPERATIONS.md.";

/// A started backend and what stops it.
#[must_use = "the backend is running: its shutdown must run"]
pub struct Started {
    /// The lattice the server's frames run on.
    pub lattice: Arc<ControlPlaneLattice>,
    /// What the generating routes use.
    pub backend: Arc<dyn Backend>,
    /// Stops the backend and closes the lattice, once the server is released, within the given time
    /// (`server.shutdown-timeout`). Runs on the main thread.
    pub shutdown: Box<dyn FnOnce(Duration) -> Result<(), String>>,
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

/// The limits of the server the settings state, with the windows of a stop. `server.shutdown-timeout` is not among
/// them: it bounds the backend's own shutdown.
pub fn limits(settings: &Settings, windows: StopWindows) -> Limits {
    let requests = &settings.server.requests;
    Limits {
        max_body_bytes: usize::try_from(requests.max_body_size.bytes()).unwrap_or(usize::MAX),
        max_queued: usize::try_from(requests.max_queued).unwrap_or(usize::MAX),
        request_limit: requests.timeout,
        shutdown_limit: windows.shutdown,
        drain_limit: windows.drain,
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

/// The name of the signal a stop exit code stands for (128 plus its number), for the log.
pub fn signal_name(code: u8) -> String {
    match code {
        EXIT_SIGTERM => "SIGTERM".to_owned(),
        EXIT_SIGINT => "SIGINT".to_owned(),
        other => format!("signal {}", other.saturating_sub(128)),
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
/// backend loads), then starts the backend with `start_backend`, listens, serves the API on the socket, calls `wait_for_stop` with the address the server listens on and,
/// when it returns, stops in order (see the crate documentation). Returns the process's exit
/// code: what `wait_for_stop` returned after a stop, [`EXIT_START_FAILED`] when the address could not be listened on or
/// the backend did not start (the report is on the error stream).
///
/// `wait_for_stop` is where the caller installs its signals and blocks until the first one; it returns the exit code
/// of that stop (128 plus the signal's number).
pub fn serve(
    settings: &Settings,
    windows: StopWindows,
    start_backend: impl FnOnce(&Settings) -> Result<Started, StartError>,
    wait_for_stop: impl FnOnce(SocketAddr) -> u8,
) -> u8 {
    serve_waiting(settings, windows, None, start_backend, wait_for_stop)
}

/// As [`serve`], with how long the stop waits for the server's report that it stopped: `None` is the two windows plus
/// a margin for admission's own timer to report first. A test that must not race that margin gives a long time.
pub fn serve_waiting(
    settings: &Settings,
    windows: StopWindows,
    report_wait: Option<Duration>,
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
        shutdown,
    } = started;
    let model = backend.model_id().to_owned();
    let config = ApiConfig {
        address: SocketAddr::new(host, port),
        limits: limits(settings, windows),
        backend,
        created_at: now_seconds(),
        defaults: defaults(settings),
        io: None,
        clock: None,
    };
    let patience = windows.drain.saturating_add(windows.shutdown);
    let timeout = settings.server.shutdown_timeout;
    let started = listen(socket).and_then(|listener| start_on(&lattice, config, listener));
    let server = match started {
        Ok(server) => server,
        Err(error) => {
            say(&serve_report(host, port, &error));
            stop_backend(shutdown, timeout);
            return EXIT_START_FAILED;
        }
    };
    log::info!("Listening on {}, serving model {model}", server.local_addr());
    if let Some(start) = PROCESS_START.get() {
        log::info!("Started in {:.3} seconds", start.elapsed().as_secs_f64());
    }
    let code = wait_for_stop(server.local_addr());
    log::info!("{}: shutting down", signal_name(code));
    let (stopped, reported) = channel();
    server.stop(once(move || {
        stopped.send(()).ok();
    }));
    // Admission waits for the generations up to the shutdown limit and then tells them to give up; the margin lets its
    // own timer report before this wait gives up first.
    let wait = report_wait.unwrap_or_else(|| patience.saturating_add(patience.max(Duration::from_secs(1))));
    match reported.recv_timeout(wait) {
        Ok(()) => server.release(),
        Err(_) => log::error!("the server did not report that it stopped; closing the backend anyway"),
    }
    stop_backend(shutdown, timeout);
    log::info!("Stopped");
    code
}

fn stop_backend(shutdown: Box<dyn FnOnce(Duration) -> Result<(), String>>, timeout: Duration) {
    if let Err(error) = shutdown(timeout) {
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
    fn a_host_that_cannot_be_bound_is_an_error_not_a_fallback() {
        // 192.0.2.0/24 is reserved for documentation: no interface owns it.
        let unowned = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 1));
        assert!(bind(unowned, 0).is_err());
    }
}
