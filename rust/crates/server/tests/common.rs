//! Shared by the tests: a bounded raw HTTP client and the settings of a test server.
#![allow(
    dead_code,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "test fixture: the test thread is not a lattice worker; it reads sockets with a bound"
)]

use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use euhedral_inference_api_server::scripted::MODEL_ID;
use euhedral_inference_api_server::signal::Signal;

/// The bound of a test that waits for something that never happens: a hang guard, not a speed limit. No test passes or
/// fails on how fast the host ran it, so the bound is long enough that a loaded host never reaches it.
pub const HANG_GUARD: Duration = Duration::from_secs(120);

/// The address a client connects to for a server that listens on `addr`: the loopback address where it listens on every
/// address.
pub fn reach(addr: SocketAddr) -> SocketAddr {
    if addr.ip().is_unspecified() {
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), addr.port())
    } else {
        addr
    }
}

/// The whole of one exchange: `request` sent, the answer read until the server closes (`Connection: close`) or the
/// hang guard ends; what was read either way.
pub fn exchange(addr: SocketAddr, method: &str, target: &str, body: Option<&str>) -> String {
    try_exchange(addr, method, target, body).unwrap_or_else(|error| panic!("{method} {target}: {error}"))
}

/// [`exchange`], reporting a connection that fails or an empty answer instead of panicking.
pub fn try_exchange(addr: SocketAddr, method: &str, target: &str, body: Option<&str>) -> Result<String, String> {
    let mut stream =
        TcpStream::connect_timeout(&reach(addr), HANG_GUARD).map_err(|error| format!("connecting: {error}"))?;
    stream
        .set_read_timeout(Some(Duration::from_millis(200)))
        .map_err(|error| error.to_string())?;
    let body = body.unwrap_or("");
    let request = format!(
        "{method} {target} HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("writing: {error}"))?;
    let mut text = Vec::new();
    let deadline = Instant::now() + HANG_GUARD;
    let mut chunk = [0_u8; 4096];
    let mut closed = false;
    while !closed && Instant::now() < deadline {
        match stream.read(&mut chunk) {
            Ok(0) => closed = true,
            Ok(count) => text.extend_from_slice(&chunk[..count]),
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) => {}
            Err(error) => return Err(format!("reading: {error}")),
        }
    }
    if !closed {
        return Err("the server never closed the connection".to_owned());
    }
    if text.is_empty() {
        return Err("no answer".to_owned());
    }
    Ok(String::from_utf8_lossy(&text).into_owned())
}

/// A connection that asked for `/health`, was answered and was left open: the server has accepted it and holds it idle.
pub fn idle_connection(addr: SocketAddr) -> TcpStream {
    let mut stream = TcpStream::connect_timeout(&reach(addr), HANG_GUARD).expect("a connection");
    stream
        .set_read_timeout(Some(Duration::from_millis(200)))
        .expect("a read timeout");
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: t\r\n\r\n")
        .expect("a request");
    let mut head = Vec::new();
    let mut chunk = [0_u8; 4096];
    let deadline = Instant::now() + HANG_GUARD;
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        assert!(
            Instant::now() < deadline,
            "the server never answered on the idle connection"
        );
        match stream.read(&mut chunk) {
            Ok(0) => panic!("the server closed the connection before it answered"),
            Ok(count) => head.extend_from_slice(&chunk[..count]),
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) => {}
            Err(error) => panic!("reading: {error}"),
        }
    }
    stream
}

/// Waits until the server closes `stream`, for at most the hang guard. The server closes an idle connection when it
/// stops, so this is the sign that a stop has begun.
pub fn closed_by_server(mut stream: TcpStream) -> bool {
    let mut chunk = [0_u8; 4096];
    let deadline = Instant::now() + HANG_GUARD;
    while Instant::now() < deadline {
        match stream.read(&mut chunk) {
            Ok(0) => return true,
            Ok(_) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) => {}
            Err(_) => return true,
        }
    }
    false
}

pub fn status(answer: &str) -> u16 {
    answer
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("a status line in {answer:?}"))
}

/// A chat request body for the scripted model.
pub fn chat(stream: bool, max_tokens: u32) -> String {
    format!(
        "{{\"model\":\"{MODEL_ID}\",\"reasoning_effort\":\"none\",\"stream\":{stream},\"max_tokens\":{max_tokens},\
         \"messages\":[{{\"role\":\"user\",\"content\":\"Hi\"}}]}}"
    )
}

/// A streaming chat request sent over a connection that is returned once the server has sent the head of its answer:
/// the generation was opened and the stream is running. The connection stays open for the caller to read on.
pub fn started_stream(addr: SocketAddr, body: &str) -> TcpStream {
    let mut stream = TcpStream::connect_timeout(&reach(addr), HANG_GUARD).expect("a connection");
    stream.set_read_timeout(Some(HANG_GUARD)).expect("a read bound");
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).expect("the request");
    let mut head = Vec::new();
    let mut chunk = [0_u8; 1024];
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        let count = stream
            .read(&mut chunk)
            .expect("the head of the answer, within the hang guard");
        assert!(count > 0, "the server closed before it answered");
        head.extend_from_slice(&chunk[..count]);
    }
    stream
}

/// Blocks until `condition` holds, re-checked each time `signal` reports a change. Fails with `what` when it never
/// does within the hang guard.
pub fn until(what: &str, signal: &Signal, condition: impl FnMut() -> bool) {
    assert!(signal.wait(HANG_GUARD, condition), "never happened: {what}");
}
