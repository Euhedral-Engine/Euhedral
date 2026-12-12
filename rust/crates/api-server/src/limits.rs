//! The limits of the server: what a request may carry and how long a connection may take. Every field is a setting;
//! none is tied to a machine.

use std::time::Duration;

use euhedral_inference_api_protocol::ApiError;
use euhedral_net::HttpServerConfig;
use euhedral_net::proto::h1::H1Limits;
use euhedral_net::proto::h2::H2Config;

/// Limits on requests, connections and streams.
///
/// The transport answers some requests by itself, before the router runs; its answers carry the API's JSON error of
/// the surface the request addressed (the server's error formatter): 400 (a malformed request), 408 (a request body
/// that took longer than `read_limit`), 411, 413 for a body declared longer than `max_body_bytes +
/// over_limit_read_bytes`, 414, 431 (header lines over `max_header_bytes`) and 505. Everything else reaches the
/// router, which answers a body over `max_body_bytes` with the same 413.
///
/// The transport's body limit is `max_body_bytes + over_limit_read_bytes` and not `max_body_bytes`, so that a body
/// between the two limits is read in full and the connection stays usable after the 413.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The longest body of a generation request, in bytes. Longer is answered 413 with the API's error.
    pub max_body_bytes: usize,
    /// How many bytes beyond `max_body_bytes` the transport still reads so that the API can answer the JSON 413.
    pub over_limit_read_bytes: usize,
    /// The most connections open at once.
    pub max_connections: usize,
    /// The most bytes of a request's header lines; more is the transport's 431. The default, 8 KiB, is the limit of
    /// common HTTP servers.
    pub max_header_bytes: usize,
    /// How long a request's head and its body may each take to arrive (the transport answers 408 after it). It
    /// ends when the request has arrived: a generation that runs longer is not cut by it.
    pub read_limit: Option<Duration>,
    /// How long a connection may wait for the first byte of a request; it is closed without an answer after it.
    pub idle_limit: Option<Duration>,
    /// How long one write to a peer may take.
    pub write_limit: Option<Duration>,
    /// How many generation requests may wait for a free slot; a request that finds the queue full is refused. Zero
    /// refuses every request that cannot start at once.
    pub max_queued: usize,
    /// How long a request may wait for a slot before it is refused with the timeout error. `None`: as long as the
    /// request limit allows.
    pub queue_limit: Option<Duration>,
    /// How long a request may take from its arrival, waiting and generating together; after it a waiting request is
    /// refused and a running one is interrupted, both with the timeout error.
    pub request_limit: Duration,
    /// The most bytes of a streamed reply the transport holds unsent for one client. `None`: no cap, and only the
    /// client's own flow control limits what a stream queues. With a cap, a client whose stream fills it is dropped:
    /// its generation is cancelled and its stream reset. A cap below [`MIN_STREAM_TX_BYTES`] is refused by
    /// [`Limits::validate`], before a server is built on it; one event larger than the cap drops its stream.
    pub max_stream_tx_bytes: Option<usize>,
}

/// The least cap on a stream's unsent bytes (the settings' 16KiB floor): room for an event's envelope and an ordinary
/// piece of text, so that a
/// client that reads is never dropped for one event.
pub const MIN_STREAM_TX_BYTES: usize = 16 * 1024;

impl Default for Limits {
    fn default() -> Limits {
        let transport = HttpServerConfig::default();
        Limits {
            max_body_bytes: 1024 * 1024,
            over_limit_read_bytes: 1024 * 1024,
            max_connections: transport.max_connections,
            max_header_bytes: 8 * 1024,
            read_limit: transport.body_read_limit,
            idle_limit: transport.idle_limit,
            write_limit: transport.write_limit,
            max_queued: 16,
            queue_limit: None,
            request_limit: Duration::from_secs(30 * 60),
            max_stream_tx_bytes: None,
        }
    }
}

impl Limits {
    /// Refuses the limits the server cannot honor: a stream cap below [`MIN_STREAM_TX_BYTES`].
    pub fn validate(&self) -> Result<(), String> {
        match self.max_stream_tx_bytes {
            Some(cap) if cap < MIN_STREAM_TX_BYTES => Err(format!(
                "max_stream_tx_bytes is {cap}, below the least a stream holds for one event, {MIN_STREAM_TX_BYTES} bytes"
            )),
            _ => Ok(()),
        }
    }

    /// The transport's body limit: the largest body the transport reads, which the router answers with the JSON 413
    /// when it is over `max_body_bytes`.
    pub(crate) fn transport_body_bytes(&self) -> usize {
        self.max_body_bytes.saturating_add(self.over_limit_read_bytes)
    }

    /// The transport's configuration for these limits; the caller sets its address, its stop policy and its error
    /// formatter.
    pub(crate) fn transport(&self) -> HttpServerConfig {
        let defaults = HttpServerConfig::default();
        HttpServerConfig {
            max_connections: self.max_connections,
            max_stream_tx_bytes: self.max_stream_tx_bytes,
            header_read_limit: self.read_limit,
            body_read_limit: self.read_limit,
            idle_limit: self.idle_limit,
            write_limit: self.write_limit,
            h1: H1Limits {
                max_header_bytes: self.max_header_bytes,
                max_body_bytes: self.transport_body_bytes() as u64,
                ..defaults.h1
            },
            // The port is cleartext: a client that speaks HTTP/2 does so with prior knowledge.
            h2: H2Config {
                enable_h2c_prior_knowledge: true,
                max_body_bytes: self.transport_body_bytes() as u64,
                ..defaults.h2
            },
            ..defaults
        }
    }

    /// Whether a generation request body of `length` bytes is within the limit.
    pub fn check_body(&self, length: usize) -> Result<(), ApiError> {
        if length > self.max_body_bytes {
            Err(ApiError::request_too_large())
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capped(cap: Option<usize>) -> Limits {
        Limits {
            max_stream_tx_bytes: cap,
            ..Limits::default()
        }
    }

    #[test]
    fn a_cap_below_one_event_is_refused_naming_the_value_and_the_minimum() {
        let error = capped(Some(MIN_STREAM_TX_BYTES - 1)).validate().expect_err("a refusal");
        assert!(error.contains(&(MIN_STREAM_TX_BYTES - 1).to_string()), "{error}");
        assert!(error.contains(&MIN_STREAM_TX_BYTES.to_string()), "{error}");
    }

    #[test]
    fn no_cap_and_a_cap_of_one_event_or_more_are_accepted() {
        assert_eq!(capped(None).validate(), Ok(()));
        assert_eq!(capped(Some(MIN_STREAM_TX_BYTES)).validate(), Ok(()));
    }

    #[test]
    fn the_cap_reaches_the_transport_as_it_was_given() {
        assert_eq!(capped(None).transport().max_stream_tx_bytes, None);
        assert_eq!(capped(Some(1 << 20)).transport().max_stream_tx_bytes, Some(1 << 20));
    }
}
