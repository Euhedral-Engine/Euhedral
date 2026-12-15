//! What the transport's edge does to the API's replies: unary and refused requests on one connection and on HTTP/2,
//! a generation that outlives the request's read limit, a peer that closes its half, and a graceful stop.
//!
//! The transport's own behavior is tested in its crate: `h1_peer_eof_notifies_detached_preserves_half_closed_stream_and_fires_on_pipelined`
//! (what a peer's FIN does to a detached request and to a half-closed stream) and
//! `server_stream_tx_backpressure_h1_h2_and_h3_bound_unsent_and_wake_on_writable` (the bound on a stream's unsent bytes).
//! Here only what the API makes of them is checked.
#![allow(
    clippy::expect_used,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "test fixture: the test thread is not a lattice worker; it waits with a bound"
)]

mod common;

use std::io::ErrorKind;
use std::sync::mpsc::channel;
use std::thread::scope;
use std::time::Duration;

use common::{Fixture, HANG_GUARD, Raw, Request, once, small_limits, text};
use euhedral_inference_api_server::scripted::{MODEL_ID, Script};
use euhedral_inference_api_server::{Generation, Limits, MIN_STREAM_TX_BYTES};
use euhedral_net::{AlpnPreference, Method};

const CHAT: &str = "/v1/chat/completions";
const MESSAGES: &str = "/v1/messages";
const RESPONSES: &str = "/v1/responses";
const BIG: &str = r#","max_tokens":100000000"#;
const LIMIT: Duration = Duration::from_millis(500);

fn limits() -> Limits {
    let mut limits = common::small_limits();
    limits.max_body_bytes = 1 << 20;
    limits
}

/// A unary request body for `target`, with `extra` after the model (it starts with a comma).
fn body(target: &str, extra: &str) -> String {
    match target {
        MESSAGES => {
            format!(r#"{{"model":"{MODEL_ID}","max_tokens":64{extra},"messages":[{{"role":"user","content":"Hi"}}]}}"#)
        }
        RESPONSES => format!(r#"{{"model":"{MODEL_ID}"{extra},"input":"Hi"}}"#),
        _ => format!(r#"{{"model":"{MODEL_ID}"{extra},"messages":[{{"role":"user","content":"Hi"}}]}}"#),
    }
}

fn post(target: &str, body: &str) -> Request {
    Request::new(Method::Post, target)
        .header("Content-Type", "application/json")
        .with_body(body)
}

fn raw_post(target: &str, body: &str) -> String {
    format!(
        "POST {target} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}

/// The status and the body of the next response on `raw`, which carries a content length.
fn read_response(raw: &mut Raw) -> (u16, String) {
    let mut seen = raw.read_until("\r\n\r\n");
    let (head, rest) = seen.split_once("\r\n\r\n").expect("a head");
    let status = head
        .split(' ')
        .nth(1)
        .and_then(|code| code.parse().ok())
        .expect("a status");
    let length: usize = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().ok())?
        })
        .expect("a content length");
    let mut body = rest.to_owned();
    while body.len() < length {
        match raw.read_for(Duration::from_millis(200)) {
            Some(more) => body.push_str(&more),
            None => panic!("the server closed inside a body: {seen:?}"),
        }
    }
    seen.clear();
    (status, body)
}

#[test]
fn unary_and_refused_requests_complete_on_one_http1_connection() {
    let fx = Fixture::with(limits(), Some(2));
    let mut raw = Raw::connect(fx.addr);
    for target in [CHAT, RESPONSES, MESSAGES] {
        raw.send(&raw_post(target, &body(target, "")));
        let (status, answer) = read_response(&mut raw);
        assert_eq!(status, 200, "{target}: {answer}");
        raw.send(&raw_post(target, "{"));
        let (status, answer) = read_response(&mut raw);
        assert_eq!(status, 400, "{target}: {answer}");
        // A body that is JSON, and no request.
        raw.send(&raw_post(target, "{}"));
        let (status, answer) = read_response(&mut raw);
        assert_eq!(status, 400, "{target}: {answer}");
    }
    fx.backend.set_available(false);
    for (target, refused) in [(CHAT, 503), (RESPONSES, 503), (MESSAGES, 529)] {
        raw.send(&raw_post(target, &body(target, "")));
        let (status, answer) = read_response(&mut raw);
        assert_eq!(status, refused, "{target}: {answer}");
    }
    fx.backend.set_available(true);
    // The connection is still usable after all of them.
    raw.send("GET /health HTTP/1.1\r\nHost: t\r\n\r\n");
    assert_eq!(read_response(&mut raw).0, 200);
    fx.finish();
}

#[test]
fn unary_and_refused_requests_complete_on_http2() {
    let fx = Fixture::with(limits(), Some(2));
    for target in [CHAT, RESPONSES, MESSAGES] {
        let answer = fx
            .try_call_over(&post(target, &body(target, "")), AlpnPreference::Http2Only)
            .expect("an answer");
        assert_eq!(answer.status, 200, "{target}: {}", text(&answer));
        let answer = fx
            .try_call_over(&post(target, "{"), AlpnPreference::Http2Only)
            .expect("an answer");
        assert_eq!(answer.status, 400, "{target}: {}", text(&answer));
    }
    fx.backend.set_available(false);
    for (target, refused) in [(CHAT, 503), (RESPONSES, 503), (MESSAGES, 529)] {
        let answer = fx
            .try_call_over(&post(target, &body(target, "")), AlpnPreference::Http2Only)
            .expect("an answer");
        assert_eq!(answer.status, refused, "{target}: {}", text(&answer));
    }
    fx.backend.set_available(true);
    fx.finish();
}

#[test]
fn a_generation_that_outlives_the_read_limit_after_its_request_ended_is_not_aborted() {
    let mut limits = limits();
    limits.read_limit = Some(LIMIT);
    let (fx, clock) = Fixture::timed(limits);
    fx.backend.set_script(Script::Hung);
    let mut raw = Raw::connect(fx.addr);
    raw.send(&raw_post(CHAT, &body(CHAT, "")));
    fx.until("launched", || {
        fx.backend.generations().first().is_some_and(|g| g.started().is_some())
    });
    // The request was read in full long ago, by the limit's clock.
    clock.advance(LIMIT * 10);
    // A request on another connection is served after that, so the transport has run its timers.
    assert_eq!(fx.get("/health").status, 200);
    assert!(!fx.backend.generations()[0].is_cancelled());
    assert!(fx.backend.generations()[0].emit_held("Hi"));
    assert!(fx.backend.generations()[0].finish_held_ok(1, true));
    let (status, answer) = read_response(&mut raw);
    assert_eq!(status, 200, "{answer}");
    assert!(answer.contains("Hi"), "{answer}");
    fx.finish();
}

#[test]
fn a_peer_that_closes_its_half_cancels_its_running_and_its_queued_unary_requests() {
    let fx = Fixture::with(limits(), Some(2));
    fx.backend.set_max_active(1);
    fx.backend.set_context_length(1 << 30);
    fx.backend.set_script(Script::Endless);
    let mut running = Raw::connect(fx.addr);
    running.send(&raw_post(CHAT, &body(CHAT, BIG)));
    fx.until("the first generation emits", || {
        fx.backend.generations().first().is_some_and(|g| g.emitted() > 0)
    });
    let mut queued = Raw::connect(fx.addr);
    queued.send(&raw_post(CHAT, &body(CHAT, BIG)));
    fx.until("the second request waits", || {
        fx.server.admission().counts().waiting == 1
    });
    queued.half_close();
    fx.until("the queued request left the queue", || {
        fx.server.admission().counts().waiting == 0
    });
    assert_eq!(fx.backend.generations().len(), 1);
    running.half_close();
    fx.until("the running generation was cancelled", || {
        fx.backend.generations()[0].is_cancelled()
    });
    fx.until("the slot is free", || fx.server.admission().counts().active == 0);
    fx.finish();
}

#[test]
fn a_queued_streaming_request_that_half_closes_keeps_its_stream() {
    let fx = Fixture::with(limits(), Some(2));
    fx.backend.set_max_active(1);
    fx.backend.set_script(Script::Hung);
    let streaming = raw_post(CHAT, &body(CHAT, r#","stream":true"#));
    let mut running = Raw::connect(fx.addr);
    running.send(&streaming);
    fx.until("the first generation launched", || {
        fx.backend.generations().first().is_some_and(|g| g.started().is_some())
    });
    let mut queued = Raw::connect(fx.addr);
    queued.send(&streaming);
    fx.until("the second request waits", || {
        fx.server.admission().counts().waiting == 1
    });
    queued.half_close();
    fx.until("the server acted on the half close", || {
        fx.backend.signal().peer_eofs() == 1
    });
    // The first ends and the queued one starts, its client half-closed, and it still gets its whole stream.
    assert!(fx.backend.generations()[0].finish_held_ok(0, true));
    fx.until("the second generation launched", || {
        fx.backend.generations().get(1).is_some_and(|g| g.started().is_some())
    });
    let second = fx.backend.generations()[1].clone();
    assert!(!second.is_cancelled());
    assert!(second.emit_held("Hi"));
    assert!(second.finish_held_ok(1, true));
    let seen = queued.read_until("0\r\n\r\n");
    assert!(seen.contains("[DONE]") && seen.contains("Hi"), "{seen}");
    assert!(!second.is_cancelled());
    drop(running);
    fx.finish();
}

#[test]
fn a_graceful_stop_over_http2_waits_for_the_stream_in_flight_and_finishes_it() {
    let fx = Fixture::with(limits(), Some(2));
    fx.backend.set_script(Script::Hung);
    let (stopped, reported) = channel();
    let streamed = scope(|threads| {
        let stream = threads
            .spawn(|| fx.try_call_over(&post(CHAT, &body(CHAT, r#","stream":true"#)), AlpnPreference::Http2Only));
        fx.until("launched", || {
            fx.backend.generations().first().is_some_and(|g| g.started().is_some())
        });
        fx.server.stop(once(move || {
            stopped.send(()).ok();
        }));
        // The stream was not cut and the stop waits for it.
        assert!(reported.try_recv().is_err());
        assert!(fx.backend.generations()[0].emit_held("Hi"));
        assert!(fx.backend.generations()[0].finish_held_ok(1, true));
        stream.join()
    });
    let answer = streamed
        .expect("the client thread ended")
        .expect("the stream was answered");
    assert_eq!(answer.status, 200, "{}", text(&answer));
    assert!(
        text(&answer).contains("[DONE]") && text(&answer).contains("Hi"),
        "{}",
        text(&answer)
    );
    reported
        .recv_timeout(HANG_GUARD)
        .expect("the server did not report that it stopped");
    fx.finish_after_stop();
}

#[test]
fn a_graceful_stop_finishes_the_stream_in_flight_and_refuses_new_requests() {
    let fx = Fixture::with(limits(), Some(2));
    // A free slot, so a request served wrongly after the stop would run at once instead of queueing.
    fx.backend.set_max_active(2);
    fx.backend.set_script(Script::Hung);
    let mut stream = Raw::connect(fx.addr);
    stream.send(&raw_post(CHAT, &body(CHAT, r#","stream":true"#)));
    stream.read_until("\r\n\r\n");
    fx.until("launched", || {
        fx.backend.generations().first().is_some_and(|g| g.started().is_some())
    });
    let mut idle = Raw::connect(fx.addr);
    let (stopped, reported) = channel();
    fx.server.stop(once(move || {
        stopped.send(()).ok();
    }));
    // No new connection is served, and a new request on a connection that was open is not run.
    // The stream in flight stays held; a request served wrongly from here on answers at once instead of hanging.
    fx.backend.set_script(Script::hello());
    // A connect or a write the server refused or reset is the refusal; a request that went through must be answered
    // by a close with no 200. `Connection: close` makes a wrongly served request close at once.
    let request = raw_post(CHAT, &body(CHAT, "")).replacen("\r\nHost: t", "\r\nConnection: close\r\nHost: t", 1);
    let refused = |raw: &mut Raw| match raw.try_send(&request) {
        Err(error) => {
            assert!(
                Raw::is_refusal(error.kind()),
                "the write failed other than by a refusal: {error}"
            );
            true
        }
        Ok(()) => {
            let seen = raw
                .read_to_close()
                .expect("the server neither answered nor closed the connection");
            !seen.starts_with("HTTP/1.1 200")
        }
    };
    let late_refused = match Raw::try_connect(fx.addr) {
        Ok(mut late) => refused(&mut late),
        Err(error) => {
            assert!(
                Raw::is_refusal(error.kind()),
                "the connect failed other than by a refusal: {error}"
            );
            true
        }
    };
    assert!(late_refused, "a request after the stop was served on a new connection");
    assert!(
        refused(&mut idle),
        "a request after the stop was served on a connection that was open"
    );
    assert_eq!(fx.backend.generations().len(), 1);
    // The stream was not cut and the stop waits for it.
    assert!(reported.try_recv().is_err());
    assert!(fx.backend.generations()[0].emit_held("Hi"));
    assert!(fx.backend.generations()[0].finish_held_ok(1, true));
    let seen = stream.read_until("0\r\n\r\n");
    assert!(seen.contains("[DONE]") && seen.contains("Hi"), "{seen}");
    reported
        .recv_timeout(HANG_GUARD)
        .expect("the server did not report that it stopped");
    fx.finish_after_stop();
}

#[test]
fn a_graceful_stop_serves_a_request_whose_head_was_accepted_before_it_and_whose_body_arrives_after_it() {
    let fx = Fixture::with(limits(), Some(2));
    let payload = body(CHAT, "");
    let (first, rest) = payload.split_at(payload.len() - 10);
    let mut slow = Raw::connect(fx.addr);
    // The transport answers `100 Continue` once it accepted the head: the request is begun, its body still to come.
    slow.send(&format!(
        "POST {CHAT} HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n{first}",
        payload.len()
    ));
    slow.read_until("100 Continue");
    let (stopped, reported) = channel();
    fx.server.stop(once(move || {
        stopped.send(()).ok();
    }));
    slow.send(rest);
    let (status, answer) = read_response(&mut slow);
    assert_eq!(status, 200, "{answer}");
    reported
        .recv_timeout(HANG_GUARD)
        .expect("the server did not report that it stopped");
    fx.finish_after_stop();
}

#[test]
fn a_stream_cap_below_one_event_is_refused_at_start_and_the_error_names_the_value_and_the_minimum() {
    let cap = MIN_STREAM_TX_BYTES - 1;
    let error = Fixture::refused(Limits {
        max_stream_tx_bytes: Some(cap),
        ..small_limits()
    });
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let text = error.to_string();
    assert!(
        text.contains(&cap.to_string()) && text.contains(&MIN_STREAM_TX_BYTES.to_string()),
        "{text}"
    );
}
