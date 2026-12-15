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

const PROBED: SocketAddr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 1738);

/// A connection that fails every read with `read` and every write with `write`, when set.
struct FailingRead {
    read: io::ErrorKind,
    write: Option<io::ErrorKind>,
}

impl FailingRead {
    /// Accepts the request, then fails every read with `kind`.
    fn answering(kind: io::ErrorKind) -> FailingRead {
        FailingRead {
            read: kind,
            write: None,
        }
    }
}

impl Read for FailingRead {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Err(self.read.into())
    }
}

impl Write for FailingRead {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if let Some(kind) = self.write {
            return Err(kind.into());
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn an_opened_connection_carries_the_probes_read_and_write_timeouts() {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("bind");
    let timeout = Duration::from_millis(1234);
    let Ok(stream) = open(listener.local_addr().expect("address"), timeout) else {
        panic!("the connection was not opened");
    };
    assert_eq!(stream.read_timeout().expect("read timeout"), Some(timeout));
    assert_eq!(stream.write_timeout().expect("write timeout"), Some(timeout));
}

#[test]
fn a_refused_connection_fails() {
    let error = check_over::<FailingRead>(
        || Err(OpenError::Connect(io::ErrorKind::ConnectionRefused.into())),
        PROBED,
    )
    .expect_err("refused");
    assert!(error.contains("cannot connect"), "{error}");
}

#[test]
fn a_connection_that_fails_the_write_fails_on_the_send() {
    let broken = FailingRead {
        read: io::ErrorKind::TimedOut,
        write: Some(io::ErrorKind::BrokenPipe),
    };
    let error = check_over(|| Ok(broken), PROBED).expect_err("no send");
    assert!(error.contains("cannot send the request"), "{error}");
}

#[test]
fn a_connection_whose_timeouts_cannot_be_set_fails_on_the_timeouts() {
    let error = check_over::<FailingRead>(|| Err(OpenError::Timeouts(io::ErrorKind::InvalidInput.into())), PROBED)
        .expect_err("no timeouts");
    assert!(error.contains("cannot set the timeouts"), "{error}");
}

#[test]
fn a_server_that_never_answers_fails_on_the_read() {
    let error = check_over(|| Ok(FailingRead::answering(io::ErrorKind::TimedOut)), PROBED).expect_err("no answer");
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
