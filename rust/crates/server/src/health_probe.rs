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
use std::io::{Read, Write};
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

/// Asks `GET /health` of `address`; `Ok` only for a `200` answer.
fn check(address: SocketAddr, timeout: Duration) -> Result<(), String> {
    let mut stream =
        TcpStream::connect_timeout(&address, timeout).map_err(|error| format!("cannot connect: {error}"))?;
    stream
        .set_read_timeout(Some(timeout))
        .map_err(|error| error.to_string())?;
    stream
        .set_write_timeout(Some(timeout))
        .map_err(|error| error.to_string())?;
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
mod tests {
    use super::*;
    use std::fs::write;
    use std::net::TcpListener;
    use std::thread::{JoinHandle, spawn};

    /// Serves one connection: reads the request, writes `reply`, and returns the request.
    fn serve_once(reply: &'static str) -> (SocketAddr, JoinHandle<String>) {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind");
        let address = listener.local_addr().expect("address");
        let handle = spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut request = vec![0_u8; 512];
            let count = stream.read(&mut request).expect("read");
            stream.write_all(reply.as_bytes()).expect("write");
            String::from_utf8_lossy(&request[..count]).into_owned()
        });
        (address, handle)
    }

    #[test]
    fn a_healthy_reply_passes_and_asks_for_health() {
        let (address, server) = serve_once("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}");
        assert_eq!(check(address, TIMEOUT), Ok(()));
        assert!(server.join().expect("server").starts_with("GET /health HTTP/1.1\r\n"));
    }

    #[test]
    fn an_unhealthy_reply_fails() {
        let (address, server) = serve_once("HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n");
        let error = check(address, TIMEOUT).expect_err("503 is unhealthy");
        assert!(error.contains("503"), "{error}");
        server.join().expect("server");
    }

    #[test]
    fn a_reply_that_is_not_http_fails() {
        let (address, server) = serve_once("garbage\r\n");
        assert!(check(address, TIMEOUT).is_err());
        server.join().expect("server");
    }

    #[test]
    fn a_refused_connection_fails() {
        let address = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .expect("bind")
            .local_addr()
            .expect("address");
        // The listener is closed: nothing listens on the port now.
        let error = check(address, TIMEOUT).expect_err("refused");
        assert!(error.contains("cannot connect"), "{error}");
    }

    #[test]
    fn a_silent_server_times_out() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind");
        let address = listener.local_addr().expect("address");
        let error = check(address, Duration::from_millis(200)).expect_err("no answer");
        assert!(error.contains("cannot read"), "{error}");
    }

    /// The environment that has only the variables `pairs` name.
    fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    fn address_with_file(yaml: &str, pairs: &'static [(&'static str, &'static str)]) -> Result<SocketAddr, String> {
        let dir = tempfile::tempdir().expect("directory");
        let file = dir.path().join("config.yaml");
        write(&file, yaml).expect("write");
        let args = [OsString::from("--config"), file.into_os_string()];
        address_from(&args, &env_of(pairs))
    }

    #[test]
    fn a_host_and_port_set_only_in_the_file_are_the_probed_address() {
        let address = address_with_file("server:\n  host: 10.1.2.3\n  port: 2000\n", &[]).expect("address");
        assert_eq!(address, "10.1.2.3:2000".parse().expect("address"));
    }

    #[test]
    fn the_environment_overrides_the_file_and_port_is_read() {
        let address = address_with_file(
            "server:\n  host: 10.1.2.3\n  port: 2000\n",
            &[("EUHEDRAL_SERVER_HOST", "::1"), ("PORT", "3000")],
        )
        .expect("address");
        assert_eq!(address, "[::1]:3000".parse().expect("address"));
    }

    #[test]
    fn every_interface_is_probed_on_loopback_and_nothing_set_is_the_default_port() {
        let empty = env_of(&[]);
        assert_eq!(
            address_from(&[], &empty),
            Ok("127.0.0.1:1738".parse().expect("address"))
        );
        let any = env_of(&[("EUHEDRAL_SERVER_HOST", "0.0.0.0")]);
        assert_eq!(address_from(&[], &any), Ok("127.0.0.1:1738".parse().expect("address")));
    }

    #[test]
    fn a_host_that_is_not_an_address_is_refused() {
        let error = address_from(&[], &env_of(&[("EUHEDRAL_SERVER_HOST", "localhost")])).expect_err("refused");
        assert!(error.contains("server.host"), "{error}");
    }
}
