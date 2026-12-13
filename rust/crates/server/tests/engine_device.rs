//! The server binary on the real engine: it starts, answers `/health` and a chat request, and stops with 143 on
//! SIGTERM. Ignored by default (it needs the card and the model artifact): run it with `--ignored` under a shared
//! device grant, with `euhedral.cuda.library` and `euhedral.qwen.rco-artifact` set.
#![cfg(unix)]
#![allow(
    clippy::print_stdout,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "test fixture: the test thread spawns a process and polls it with a bound"
)]

mod common;

use std::fs::write;
use std::io::{BufRead, BufReader};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread::spawn;
use std::time::{Duration, Instant};

use common::{status, try_exchange};

const SERVER: &str = env!("CARGO_BIN_EXE_euhedral-server");
/// The longest the engine may take to load, and one answer to come.
const LOAD: Duration = Duration::from_secs(9 * 60);
/// The settings' stop window (`server.shutdown-timeout`) and the margin the process gets to exit within it.
const STOP: Duration = Duration::from_secs(20);

#[test]
#[ignore = "needs the card, the CUDA library and the model artifact"]
fn the_server_serves_the_engine_and_stops_on_sigterm() {
    let Some(library) = test_support::require_property("euhedral.cuda.library") else {
        return;
    };
    let Some(artifact) = test_support::require_property("euhedral.qwen.rco-artifact") else {
        return;
    };
    // The native root holds `lib/<library>`.
    let root = PathBuf::from(library)
        .parent()
        .and_then(|lib| lib.parent())
        .expect("a native root")
        .to_path_buf();
    let port = TcpListener::bind("127.0.0.1:0")
        .expect("a port")
        .local_addr()
        .expect("an address")
        .port();
    let directory = tempfile::tempdir().expect("a directory");
    let file = directory.path().join("config.yaml");
    write(
        &file,
        format!(
            "model:\n  artifact: {artifact}\n  name: m\nserver:\n  port: {port}\n  shutdown-timeout: {}s\nhost:\n  \
             native-cache: {}\n",
            STOP.as_secs(),
            root.display()
        ),
    )
    .expect("a file");
    let began = Instant::now();
    let mut child = Command::new(SERVER)
        .args(["--config", file.to_str().expect("a path")])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("the server binary");
    let addr = SocketAddr::from(([127, 0, 0, 1], port));

    // The log says it when the port opens, once the engine has loaded. A watchdog kills a server that does not say it
    // within the load window, which the read then reports as the process ending.
    let (loaded, watched) = channel::<()>();
    let pid = child.id();
    let watchdog = spawn(move || {
        if watched.recv_timeout(LOAD) == Err(RecvTimeoutError::Timeout) {
            Command::new("kill").arg("-KILL").arg(pid.to_string()).status().ok();
        }
    });
    let mut log = BufReader::new(child.stdout.take().expect("a piped stdout"));
    let mut announced = String::new();
    loop {
        let mut line = String::new();
        let read = log.read_line(&mut line).expect("a log line");
        announced.push_str(&line);
        if read == 0 {
            let code = child.wait().expect("a status");
            panic!("the server exited with {code} or did not serve within {LOAD:?}, before it served: {announced}");
        }
        if line.contains("Listening on ") {
            break;
        }
    }
    drop(loaded);
    watchdog.join().expect("the watchdog");
    println!("serving after {:?}", began.elapsed());

    let body = "{\"model\":\"m\",\"reasoning_effort\":\"none\",\"max_tokens\":24,\"messages\":[{\"role\":\"user\",\
                \"content\":\"What is the capital of France? Answer in one word.\"}]}";
    let asked = Instant::now();
    let answer = try_exchange(addr, "POST", "/v1/chat/completions", Some(body));
    println!("chat answered after {:?}", asked.elapsed());
    let stop = Command::new("kill")
        .arg("-TERM")
        .arg(child.id().to_string())
        .status()
        .expect("kill");
    assert!(stop.success());
    let stopped_at = Instant::now();
    // A watchdog kills a server that outlasts the stop window and its margin: the exit code is then missing.
    let (exited, watched) = channel::<()>();
    let watchdog = spawn(move || {
        if watched.recv_timeout(STOP * 2) == Err(RecvTimeoutError::Timeout) {
            Command::new("kill").arg("-KILL").arg(pid.to_string()).status().ok();
        }
    });
    let code = child.wait().expect("a status").code();
    drop(exited);
    watchdog.join().expect("the watchdog");
    assert!(code.is_some(), "the server did not exit within the stop window");
    println!("SIGTERM to exit {:?}, code {code:?}", stopped_at.elapsed());
    let answer = answer.expect("a chat answer");
    assert_eq!(status(&answer), 200, "{answer}");
    let content = answer.split("\"content\":\"").nth(1).expect("a content field");
    assert!(!content.starts_with('"'), "the answer is empty: {answer}");
    assert_eq!(code, Some(143));
}
