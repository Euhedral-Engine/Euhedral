//! The built binary as a process: the exit codes and what it prints, and (on Unix) the stop by signal.
#![allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "test fixture: the test thread spawns a process and polls it with a bound"
)]

mod common;

use std::fs::{create_dir, write};
use std::io::{BufRead, BufReader, Read};
#[cfg(unix)]
use std::mem::take;
use std::net::{Ipv6Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio, id};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread::{scope as scope_threads, spawn as spawn_thread};
use std::time::Duration;

use euhedral_inference_runtime::testing::host_settings;
use euhedral_inference_settings::Auto;

use common::{HANG_GUARD, status, try_exchange};
#[cfg(unix)]
use common::{chat, closed_by_server, idle_connection, started_stream};

const SERVER: &str = env!("CARGO_BIN_EXE_euhedral-server");

/// A child that is killed when the test ends, whatever happened. `log` is the reader of its standard output once the
/// test has asked for it, and `announced` what the test read from it up to the record that the server listens.
struct Server {
    child: Child,
    log: Option<BufReader<ChildStdout>>,
    announced: String,
}

impl Server {
    /// Reads the server's log up to its own record that it listens: the port is open from then on. `false` when the
    /// log ends first, that is when the process exited without announcing it.
    fn await_listening(&mut self) -> bool {
        let log = self.log.as_mut().expect("a piped stdout");
        loop {
            let mut line = String::new();
            match log.read_line(&mut line) {
                Ok(0) | Err(_) => return false,
                Ok(_) => {
                    self.announced.push_str(&line);
                    if line.contains("Listening on ") {
                        return true;
                    }
                }
            }
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.child.kill().ok();
        self.child.wait().ok();
    }
}

/// Held while a port is probed and while a child is spawned. A child holds a copy of every descriptor its parent had
/// open between the fork and the exec: a probe socket that another thread opens in that window stays open in the child
/// after the probe closed it, and a connection to the port the probe found lands in that socket and is reset when the
/// child executes.
static FORKS: Mutex<()> = Mutex::new(());

/// A port nothing listens on, below the range the system hands out to the sockets of clients: a port from that range
/// can be taken by a client of another test between the choice and the server's bind, or connect to itself.
fn free_port() -> u16 {
    let _forks = FORKS.lock().expect("the lock");
    static NEXT: AtomicU16 = AtomicU16::new(0);
    let start = u16::try_from(id() % 2000).expect("a small number") * 5;
    loop {
        let port = 20_000 + (start + NEXT.fetch_add(7, Ordering::Relaxed)) % 10_000;
        if TcpListener::bind(("0.0.0.0", port)).is_ok() {
            return port;
        }
    }
}

/// The `host` section line that gives a server of these tests a few CPUs, so that starting and closing one is quick.
fn cpus_line() -> String {
    match host_settings().host.cpus {
        Auto::Value(cpus) => {
            let ids: Vec<String> = cpus.ids().map(|id| id.to_string()).collect();
            format!("  cpus: \"{}\"\n", ids.join(","))
        }
        Auto::Auto => String::new(),
    }
}

fn config(directory: &Path, port: u16, extra: &str) -> PathBuf {
    config_with_host(directory, port, extra, "")
}

/// A configuration whose `host` section has `host_extra` (indented lines) beside the CPUs.
fn config_with_host(directory: &Path, port: u16, extra: &str, host_extra: &str) -> PathBuf {
    let file = directory.join("config.yaml");
    let cpus = cpus_line();
    write(
        &file,
        format!(
            "model:\n  artifact: /m.edrl\n  name: n\nhost:\n{cpus}{host_extra}server:\n  port: {port}\n  requests:\n    max-queued: 1\n{extra}"
        ),
    )
    .expect("a file");
    file
}

/// A server that is not asked to serve: the tests read its exit code and its standard error.
fn spawn(arguments: &[&str]) -> Server {
    spawn_with(arguments, Stdio::null())
}

/// A server whose standard output is `stdout`.
fn spawn_with(arguments: &[&str], stdout: Stdio) -> Server {
    let _forks = FORKS.lock().expect("the lock");
    let mut command = Command::new(SERVER);
    command.args(arguments).env_clear();
    // Winsock cannot start without the system root, so a cleared
    // environment on Windows still carries it.
    #[cfg(windows)]
    {
        use std::env::var_os;

        if let Some(root) = var_os("SYSTEMROOT") {
            command.env("SYSTEMROOT", root);
        }
    }
    let mut child = command
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(Stdio::piped())
        .spawn()
        .expect("the server binary");
    let log = child.stdout.take().map(BufReader::new);
    Server {
        child,
        log,
        announced: String::new(),
    }
}

/// Ends the process `pid` at once. A `Child` cannot be killed while another thread waits on it, so the watchdog that
/// bounds the wait goes through the system's own tool.
fn kill_process(pid: u32) {
    #[cfg(unix)]
    let (tool, flag) = ("kill", "-KILL");
    #[cfg(windows)]
    let (tool, flag) = ("taskkill", "/F /PID");
    let mut command = Command::new(tool);
    command.args(flag.split(' ')).arg(pid.to_string());
    command.status().ok();
}

/// The exit code of the child. A watchdog kills a child that outlasts `limit`, which the wait then reports as a hang.
fn exit_code(server: &mut Server, limit: Duration) -> i32 {
    let (exited, watched) = channel::<()>();
    let pid = server.child.id();
    let watchdog = spawn_thread(move || {
        if watched.recv_timeout(limit) == Err(RecvTimeoutError::Timeout) {
            kill_process(pid);
        }
    });
    let status = server.child.wait().expect("a status");
    drop(exited);
    watchdog.join().expect("the watchdog");
    status
        .code()
        .unwrap_or_else(|| panic!("the process never exited, in {limit:?}: it was killed"))
}

fn stderr_of(server: &mut Server) -> String {
    let mut text = String::new();
    server
        .child
        .stderr
        .take()
        .expect("a piped stderr")
        .read_to_string(&mut text)
        .expect("the error stream");
    text
}

#[test]
fn a_bad_file_exits_with_two_and_lists_every_problem_on_its_own_line() {
    let directory = tempfile::tempdir().expect("a directory");
    let file = directory.path().join("config.yaml");
    write(
        &file,
        "model:\n  artifact: /m.edrl\n  name: n\nserver:\n  port: 0\n  colour: red\ncontext:\n  max-tokens: many\n",
    )
    .expect("a file");
    let mut server = spawn(&["--config", file.to_str().expect("a path")]);
    assert_eq!(exit_code(&mut server, HANG_GUARD), 2);
    let text = stderr_of(&mut server);
    assert_eq!(text.lines().count(), 3, "{text}");
    for key in ["server.port", "server.colour", "context.max-tokens"] {
        assert!(text.contains(key), "{key}: {text}");
    }
}

#[test]
fn settings_that_name_no_model_exit_with_two() {
    let mut server = spawn(&[]);
    assert_eq!(exit_code(&mut server, HANG_GUARD), 2);
    assert!(stderr_of(&mut server).contains("model.artifact"));
}

#[test]
fn a_backend_that_does_not_start_exits_with_one_and_says_why() {
    let directory = tempfile::tempdir().expect("a directory");
    let file = config(directory.path(), free_port(), "");
    let mut server = spawn(&["--config", file.to_str().expect("a path")]);
    assert_eq!(exit_code(&mut server, HANG_GUARD), 1);
    let text = stderr_of(&mut server);
    assert!(text.contains("APPLICATION FAILED TO START"), "{text}");
    assert!(text.contains("Starting the engine failed"), "{text}");
}

#[test]
fn a_missing_cuda_library_exits_with_one_and_gives_the_driver_message() {
    let directory = tempfile::tempdir().expect("a directory");
    let cache = directory.path().join("native");
    let host_extra = format!("  native-cache: {}\n", cache.display());
    let file = config_with_host(directory.path(), free_port(), "", &host_extra);
    let mut server = spawn(&["--config", file.to_str().expect("a path")]);
    assert_eq!(exit_code(&mut server, HANG_GUARD), 1);
    let text = stderr_of(&mut server);
    assert!(
        text.contains("the NVIDIA driver is required, with an NVIDIA Blackwell GPU:"),
        "{text}"
    );
    assert!(
        text.contains("install the driver (nvidia-smi lists the GPU when it works)"),
        "{text}"
    );
    assert!(
        text.contains("libeuhedral_cuda") || text.contains("euhedral_cuda"),
        "{text}"
    );
    assert!(text.contains("check nvidia-smi"), "{text}");
}

#[test]
fn a_port_in_use_exits_with_one_and_names_the_port() {
    let taken = TcpListener::bind("0.0.0.0:0").expect("a listener");
    let port = taken.local_addr().expect("an address").port();
    let directory = tempfile::tempdir().expect("a directory");
    let file = config(directory.path(), port, "");
    let mut server = spawn(&["--config", file.to_str().expect("a path"), "--scripted-backend"]);
    assert_eq!(exit_code(&mut server, HANG_GUARD), 1);
    let text = stderr_of(&mut server);
    assert!(text.contains(&format!("Port {port} was already in use")), "{text}");
}

/// Starts a scripted server and waits until its log says that it listens. `timeout` is the value of
/// `server.shutdown-timeout`.
fn serving(directory: &Path, script: &str, timeout: &str) -> (Server, SocketAddr) {
    let port = free_port();
    let file = config(directory, port, &format!("  shutdown-timeout: {timeout}\n"));
    let backend = format!("--scripted-backend={script}");
    let arguments = vec!["--config", file.to_str().expect("a path"), &backend];
    let mut server = spawn_with(&arguments, Stdio::piped());
    assert!(
        server.await_listening(),
        "the server ended without announcing that it listens: {}",
        server.announced
    );
    (server, SocketAddr::from(([127, 0, 0, 1], port)))
}

#[cfg(unix)]
fn signal(server: &Server, name: &str) {
    let sent = Command::new("kill")
        .arg(format!("-{name}"))
        .arg(server.child.id().to_string())
        .status()
        .expect("kill");
    assert!(sent.success());
}

#[cfg(unix)]
#[test]
fn sigterm_stops_a_serving_process_with_143() {
    let directory = tempfile::tempdir().expect("a directory");
    let (mut server, _) = serving(directory.path(), "hello", "10s");
    signal(&server, "TERM");
    assert_eq!(exit_code(&mut server, HANG_GUARD), 143);
}

#[cfg(unix)]
#[test]
fn sigint_stops_a_serving_process_with_130() {
    let directory = tempfile::tempdir().expect("a directory");
    let (mut server, _) = serving(directory.path(), "hello", "10s");
    signal(&server, "INT");
    assert_eq!(exit_code(&mut server, HANG_GUARD), 130);
}

#[cfg(unix)]
#[test]
fn a_second_signal_ends_the_process_at_once_with_the_code_of_the_signal() {
    let directory = tempfile::tempdir().expect("a directory");
    // A generation that never ends keeps the stop waiting for the whole shutdown timeout.
    let (mut server, addr) = serving(directory.path(), "hung", "1h");
    let _running = started_stream(addr, &chat(true, 10));
    let idle = idle_connection(addr);
    signal(&server, "TERM");
    // The server closes its idle connections as the stop begins: the first signal was taken, and the stop is waiting
    // for the generation.
    assert!(closed_by_server(idle), "the stop did not begin");
    assert!(
        server.child.try_wait().expect("a status").is_none(),
        "the stop ended by itself"
    );
    signal(&server, "INT");
    assert_eq!(exit_code(&mut server, HANG_GUARD), 130);
}

#[cfg(unix)]
#[test]
fn a_stop_by_signal_that_the_requests_outlast_is_forced_at_the_shutdown_timeout() {
    let directory = tempfile::tempdir().expect("a directory");
    let (mut server, addr) = serving(directory.path(), "hung", "1s");
    let mut running = started_stream(addr, &chat(true, 10));
    // Queued, or still being planned when the stop begins: the stop admits it, and the forced close kills its connection.
    let queued = spawn_thread(move || try_exchange(addr, "POST", "/v1/chat/completions", Some(&chat(false, 10))));
    signal(&server, "TERM");
    assert_eq!(exit_code(&mut server, HANG_GUARD), 143);
    // The connections were killed at the timeout: the queued request got no reply, and the running stream never ended.
    assert!(queued.join().expect("a client").is_err());
    let mut rest = String::new();
    running.read_to_string(&mut rest).ok();
    assert!(!rest.contains("[DONE]"), "{rest}");
}

/// RustEE logs through its own `log` dependency: the record only arrives when the whole build links one copy of the crate,
/// the one the server installed its logger on.
#[cfg(unix)]
#[test]
fn the_log_carries_the_records_of_the_runtime_beside_the_servers() {
    let directory = tempfile::tempdir().expect("a directory");
    let (mut server, _) = serving(directory.path(), "hello", "10s");
    signal(&server, "TERM");
    assert_eq!(exit_code(&mut server, HANG_GUARD), 143);
    let mut log = take(&mut server.announced);
    server
        .log
        .take()
        .expect("a piped stdout")
        .read_to_string(&mut log)
        .expect("the log");
    assert!(log.contains("Started in"), "the server's own record is missing: {log}");
    assert!(
        log.contains("startup complete"),
        "the runtime's record is missing: {log}"
    );
}

#[cfg(unix)]
#[test]
fn a_stop_by_signal_still_ends_in_order_when_the_standard_output_is_closed() {
    let directory = tempfile::tempdir().expect("a directory");
    let (mut server, _) = serving(directory.path(), "hello", "10s");
    // The reader goes away: from now on every line of the log fails to be written.
    drop(server.log.take());
    signal(&server, "TERM");
    assert_eq!(exit_code(&mut server, HANG_GUARD), 143);
    let text = stderr_of(&mut server);
    assert!(!text.contains("panicked"), "{text}");
}

#[test]
fn the_server_answers_on_both_loopback_addresses() {
    let directory = tempfile::tempdir().expect("a directory");
    let (_server, addr) = serving(directory.path(), "hello", "10s");
    let v4 = try_exchange(addr, "GET", "/health", None).expect("an answer on 127.0.0.1");
    assert_eq!(status(&v4), 200, "{v4}");
    // A host without IPv6 cannot be asked.
    if TcpListener::bind("[::1]:0").is_ok() {
        let v6 = SocketAddr::from((Ipv6Addr::LOCALHOST, addr.port()));
        let answer = try_exchange(v6, "GET", "/health", None).expect("an answer on ::1");
        assert_eq!(status(&answer), 200, "{answer}");
    }
}

/// How many servers the first-connection test starts together, and how many times.
const WAVE: usize = 16;
const WAVES: usize = 4;

/// Starts one scripted server, waits for its own record that it listens and makes its first connection: the outcome of
/// that one exchange. No retry, and no clock: how long the start takes under load is not what is asked.
fn first_exchange(directory: &Path, start: usize) -> Result<(), String> {
    let port = free_port();
    let file = config(&directory.join(start.to_string()), port, "");
    let mut server = spawn_with(
        &["--config", file.to_str().expect("a path"), "--scripted-backend=hello"],
        Stdio::piped(),
    );
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    // The log stays with `server` until the end, so that the server's log keeps a reader.
    if !server.await_listening() {
        return Err(format!(
            "port {port}: the server ended without announcing that it listens; the process {:?}",
            server.child.wait().expect("a status")
        ));
    }
    let outcome = try_exchange(addr, "GET", "/health", None);
    match outcome {
        Ok(answer) if status(&answer) == 200 => Ok(()),
        other => Err(format!(
            "port {port}: {other:?}; the process {:?}",
            server.child.try_wait().expect("a status")
        )),
    }
}

/// The first connection made as soon as the port accepts is answered: no reset, no empty answer, no retry. Many servers
/// start together, so that the processes compete for the machine as the tests of a suite do.
#[test]
fn the_first_connection_after_the_port_opens_is_answered() {
    let directory = tempfile::tempdir().expect("a directory");
    for index in 0..WAVE {
        create_dir(directory.path().join(index.to_string())).expect("a directory");
    }
    let mut failures = Vec::new();
    for _ in 0..WAVES {
        let wave: Vec<_> = scope_threads(|scope| {
            let started: Vec<_> = (0..WAVE)
                .map(|start| {
                    let path = directory.path();
                    scope.spawn(move || first_exchange(path, start))
                })
                .collect();
            started
                .into_iter()
                .map(|handle| handle.join().expect("a probe"))
                .collect()
        });
        failures.extend(wave.into_iter().filter_map(Result::err));
    }
    assert!(
        failures.is_empty(),
        "{} of {} starts: {failures:#?}",
        failures.len(),
        WAVE * WAVES
    );
}
