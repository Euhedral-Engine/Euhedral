//! `euhedral-health-probe`: the container's health check. The image has no shell and no curl, so the check is this
//! binary: it asks `GET /health` of the server on this machine and exits 0 on `200`, else 1.
//!
//! The address is what the server reads from the same settings: `server.host` and `server.port` from the file named by
//! `--config` (an argument of the probe) or `EUHEDRAL_CONFIG`, then the environment (`EUHEDRAL_SERVER_HOST`,
//! `EUHEDRAL_SERVER_PORT`, `PORT`), else every interface on 1738. The probe connects to that address, or to 127.0.0.1
//! when the server listens on every interface (`::` or `0.0.0.0`). Connecting, writing and reading each give up after
//! two seconds.

#![cfg_attr(not(test), warn(unreachable_pub))]

use std::env::args_os;
use std::ffi::OsString;
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::process::ExitCode;
use std::time::Duration;

use euhedral_inference_settings::{load_for_tool, process_env};

use euhedral_inference_server::say;

/// The bound on connecting, on writing the request and on reading the answer.
const TIMEOUT: Duration = Duration::from_secs(2);

/// The address the probe connects to: the `server.host` and `server.port` that `args` and `env` give, with 127.0.0.1
/// for a host that names every interface (the unspecified address of either family).
fn address_from(args: &[OsString], env: &dyn Fn(&str) -> Option<String>) -> Result<SocketAddr, String> {
    let settings = load_for_tool(args, env).map_err(|errors| errors.to_string())?;
    let host = settings.server.host;
    let host = if host.is_unspecified() {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        host
    };
    Ok(SocketAddr::new(host, settings.server.port))
}

/// Why a connection could not be opened.
enum OpenError {
    Connect(io::Error),
    Timeouts(io::Error),
}

/// Connects to `address` with `timeout` on connecting, writing and reading.
fn open(address: SocketAddr, timeout: Duration) -> Result<TcpStream, OpenError> {
    let stream = TcpStream::connect_timeout(&address, timeout).map_err(OpenError::Connect)?;
    stream.set_read_timeout(Some(timeout)).map_err(OpenError::Timeouts)?;
    stream.set_write_timeout(Some(timeout)).map_err(OpenError::Timeouts)?;
    Ok(stream)
}

/// Asks `GET /health` of `address`; `Ok` only for a `200` answer.
fn check(address: SocketAddr, timeout: Duration) -> Result<(), String> {
    check_over(|| open(address, timeout), address)
}

/// Asks `GET /health` over the stream `connect` opens to `address`; `Ok` only for a `200` answer. A failed connect,
/// timeout setting, write or read is an `Err` naming the step.
fn check_over<S: Read + Write>(
    connect: impl FnOnce() -> Result<S, OpenError>,
    address: SocketAddr,
) -> Result<(), String> {
    let mut stream = connect().map_err(|error| match error {
        OpenError::Connect(error) => format!("cannot connect: {error}"),
        OpenError::Timeouts(error) => format!("cannot set the timeouts: {error}"),
    })?;
    stream
        .write_all(format!("GET /health HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n").as_bytes())
        .map_err(|error| format!("cannot send the request: {error}"))?;
    let mut head = Vec::new();
    let mut chunk = [0_u8; 256];
    while !head.contains(&b'\n') && head.len() < 1024 {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(count) => head.extend_from_slice(&chunk[..count]),
            Err(error) => return Err(format!("cannot read the answer: {error}")),
        }
    }
    let line = String::from_utf8_lossy(&head);
    let line = line.lines().next().unwrap_or("");
    match line.split_whitespace().nth(1) {
        Some("200") => Ok(()),
        _ => Err(format!("unhealthy: {line:?}")),
    }
}

fn main() -> ExitCode {
    let args: Vec<OsString> = args_os().skip(1).collect();
    let result = address_from(&args, &process_env).and_then(|address| check(address, TIMEOUT));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            say(&message);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, reason = "test fixture: a failed setup fails the test")]
#[path = "../tests/unit/health_probe.rs"]
mod tests;
