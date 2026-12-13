//! The server's life through [`serve`], with a scripted backend and a closure for the stop request: that the routes
//! answer and the model is listed, and how a stop treats the requests in flight. Each test starts a lattice of its own.
#![allow(
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "test fixture: the test thread is not a lattice worker; it waits with a bound"
)]

mod common;

use std::cell::Cell;
use std::fs::write;
use std::io;
use std::net::{TcpListener, TcpStream};
use std::rc::Rc;
use std::sync::mpsc::{Receiver, channel};
use std::thread::spawn;
use std::time::{Duration, Instant};

use common::{HANG_GUARD, chat, closed_by_server, exchange, idle_connection, status, try_exchange, until};
use euhedral_inference_api_server::Generation;
use euhedral_inference_api_server::scripted::{MODEL_ID, Script};
use euhedral_inference_server::exit_codes::{EXIT_SIGINT, EXIT_SIGTERM, EXIT_START_FAILED};
use euhedral_inference_server::scripted::{start, start_scripted};
use euhedral_inference_server::{Close, StartError, defaults, limits, load_settings, serve};
use euhedral_inference_settings::{Auto, ByteSize, ModelSettings, Settings};

const CHAT: &str = "/v1/chat/completions";

/// A timeout no test waits out: a stop that has to wait for it never returns.
const FOR_EVER: Duration = Duration::from_secs(3600);

/// Runs `body`, which calls `serve`, on a thread of its own and returns what it returned. A `serve` that does not
/// return within the hang guard is a stop that waits for something that does not end: the test fails, saying so.
fn returns<T: Send + 'static>(body: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, returned) = channel();
    spawn(move || done.send(body()).ok());
    returned
        .recv_timeout(HANG_GUARD)
        .expect("serve never returned: the stop is waiting for something that does not end")
}

fn settings() -> Settings {
    let mut settings = Settings::with_model(ModelSettings {
        artifact: "/m.edrl".into(),
        name: "n".to_owned(),
    });
    settings.server.port = 0;
    settings.server.requests.max_queued = 1;
    settings
}

#[test]
fn the_routes_answer_and_the_model_is_listed() {
    let code = serve(&settings(), start, |addr| {
        let health = exchange(addr, "GET", "/health", None);
        assert_eq!(status(&health), 200, "{health}");
        let models = exchange(addr, "GET", "/v1/models", None);
        assert_eq!(status(&models), 200, "{models}");
        assert!(models.contains(MODEL_ID), "{models}");
        let reply = exchange(addr, "POST", CHAT, Some(&chat(false, 20)));
        assert_eq!(status(&reply), 200, "{reply}");
        assert!(reply.contains("Hello, world"), "{reply}");
        EXIT_SIGINT
    });
    assert_eq!(code, EXIT_SIGINT);
}

#[test]
fn a_stop_with_nothing_running_returns_without_waiting_for_the_timeout() {
    let mut settings = settings();
    settings.server.shutdown_timeout = FOR_EVER;
    let code = returns(move || serve(&settings, start, |_| EXIT_SIGTERM));
    assert_eq!(code, EXIT_SIGTERM);
}

/// The answers of the clients of a test that ended: the running request's and the queued one's, each when it came.
fn answered(
    answers: &Receiver<(&'static str, Result<String, String>)>,
) -> (Result<String, String>, Result<String, String>) {
    let mut running = None;
    let mut queued = None;
    while let Ok((which, answer)) = answers.recv_timeout(HANG_GUARD) {
        if which == "running" {
            running = Some(answer);
        } else {
            queued = Some(answer);
        }
        if running.is_some() && queued.is_some() {
            break;
        }
    }
    (
        running.expect("the running request's client reported"),
        queued.expect("the queued request's client reported"),
    )
}

#[test]
fn a_stop_that_a_hung_generation_outlasts_is_forced_at_the_timeout() {
    let (clients, answers) = channel();
    let mut settings = settings();
    // The generation never ends, so the graceful stop cannot finish: the timeout forces it. It is the only deadline,
    // and what it forces is the connections and the backend.
    settings.server.shutdown_timeout = Duration::from_millis(1);
    let (code, generations) = returns({
        let clients = clients.clone();
        move || {
            let (started, backend) = start_scripted(&settings, Script::Hung).expect("a scripted backend");
            let code = serve(
                &settings,
                |_| Ok(started),
                |addr| {
                    let running = clients.clone();
                    spawn(move || {
                        running
                            .send(("running", try_exchange(addr, "POST", CHAT, Some(&chat(true, 3000)))))
                            .ok()
                    });
                    until("the first request to run", backend.signal(), || {
                        backend.signal().queue().0 == 1
                    });
                    let queued = clients.clone();
                    spawn(move || {
                        queued
                            .send(("queued", try_exchange(addr, "POST", CHAT, Some(&chat(false, 3000)))))
                            .ok()
                    });
                    until("the second request to wait", backend.signal(), || {
                        backend.signal().queue().1 == 1
                    });
                    EXIT_SIGTERM
                },
            );
            (code, backend.generations())
        }
    });
    assert_eq!(code, EXIT_SIGTERM);
    // The generation that ignored the interruption was ended by the backend's close.
    assert_eq!(generations.len(), 1);
    assert!(generations[0].is_cancelled());
    drop(clients);
    let (running, queued) = answered(&answers);
    // The connections were killed: the queued request got no reply and the running one's stream never ended.
    assert!(queued.is_err(), "{queued:?}");
    if let Ok(partial) = running {
        assert!(!partial.contains("[DONE]"), "{partial}");
    }
}

#[test]
fn a_backend_that_does_not_start_is_a_failed_start_and_nothing_waits_for_a_stop() {
    let code = serve(
        &settings(),
        |_| Err(StartError::new("Loading the model", ["no such file"])),
        |_| panic!("nothing is serving"),
    );
    assert_eq!(code, EXIT_START_FAILED);
}

#[test]
fn a_port_in_use_is_a_failed_start_before_the_backend_loads() {
    let taken = TcpListener::bind("0.0.0.0:0").expect("a listener");
    let mut settings = settings();
    settings.server.port = taken.local_addr().expect("an address").port();
    let loaded = Rc::new(Cell::new(false));
    let seen = loaded.clone();
    let code = serve(
        &settings,
        move |settings| {
            seen.set(true);
            start(settings)
        },
        |_| panic!("nothing is serving"),
    );
    assert_eq!(code, EXIT_START_FAILED);
    assert!(
        !loaded.get(),
        "the backend was loaded for an address that cannot be bound"
    );
}

#[test]
fn a_connection_during_the_backend_load_is_refused_and_the_server_then_serves_on_that_address() {
    // A free port, read from a listener that is dropped: the load closure needs the address before `serve` returns it.
    let port = TcpListener::bind("127.0.0.1:0")
        .expect("a listener")
        .local_addr()
        .expect("an address")
        .port();
    let mut settings = settings();
    settings.server.host = "127.0.0.1".parse().expect("an address");
    settings.server.port = port;
    let refused = Rc::new(Cell::new(false));
    let seen = refused.clone();
    let code = serve(
        &settings,
        move |settings| {
            let attempt = TcpStream::connect(("127.0.0.1", port));
            seen.set(attempt.is_err_and(|error| error.kind() == io::ErrorKind::ConnectionRefused));
            start(settings)
        },
        |addr| {
            assert_eq!(status(&exchange(addr, "GET", "/health", None)), 200);
            EXIT_SIGTERM
        },
    );
    assert_eq!(code, EXIT_SIGTERM);
    assert!(
        refused.get(),
        "the server accepted a connection while the backend loaded"
    );
}

#[test]
fn a_server_that_cannot_start_serving_shuts_the_backend_down() {
    let mut settings = settings();
    settings.sampling.top_p = 0.0;
    let closed = Rc::new(Cell::new(false));
    let seen = closed.clone();
    let code = serve(
        &settings,
        move |settings| {
            let mut started = start(settings)?;
            let shutdown = started.shutdown;
            started.shutdown = Box::new(move |close| {
                seen.set(true);
                shutdown(close)
            });
            Ok(started)
        },
        |_| panic!("nothing is serving"),
    );
    assert_eq!(code, EXIT_START_FAILED);
    assert!(closed.get(), "the backend was left running");
}

#[test]
fn the_report_of_a_failed_start_names_the_step_the_causes_and_the_action() {
    let mut error = StartError::new("Loading the model", ["cannot open", "no such file"]);
    let report = error.report();
    assert!(report.contains("APPLICATION FAILED TO START"), "{report}");
    assert!(
        report.contains("Loading the model failed:\n\n    cannot open\n    caused by: no such file"),
        "{report}"
    );
    assert!(
        report.contains("Action:\n\nCorrect what the message names."),
        "{report}"
    );
    error.device = true;
    assert!(error.report().contains("nvidia-smi"));
}

#[test]
fn the_limits_and_defaults_come_from_the_settings() {
    let mut settings = settings();
    settings.server.requests.max_body_size = ByteSize(2048);
    settings.server.requests.timeout = Duration::from_secs(300);
    settings.server.requests.default_max_tokens = 99;
    let capped = {
        let mut capped = settings.clone();
        capped.server.requests.max_stream_buffer = Auto::Value(ByteSize(64 * 1024));
        limits(&capped)
    };
    assert_eq!(capped.max_stream_tx_bytes, Some(64 * 1024));
    let limits = limits(&settings);
    assert_eq!(limits.max_body_bytes, 2048);
    assert_eq!(limits.max_queued, 1);
    assert_eq!(limits.request_limit, Duration::from_secs(300));
    assert_eq!(limits.max_stream_tx_bytes, None);
    assert_eq!(defaults(&settings).max_tokens, 99);
}

#[test]
fn a_bad_file_lists_every_problem_on_its_own_line() {
    let directory = tempfile::tempdir().expect("a directory");
    let file = directory.path().join("config.yaml");
    write(
        &file,
        "model:\n  artifact: /m.edrl\n  name: n\nserver:\n  port: 0\n  colour: red\ncontext:\n  max-tokens: many\n",
    )
    .expect("a file");
    let problems = load_settings(&["--config".into(), file.into_os_string()], &|_| None).expect_err("a bad file");
    assert_eq!(problems.len(), 3, "{problems:?}");
    for key in ["server.port", "server.colour", "context.max-tokens"] {
        assert!(problems.iter().any(|line| line.contains(key)), "{key}: {problems:?}");
    }
    let missing = load_settings(&[], &|_| None).expect_err("no model");
    assert!(
        missing.iter().any(|line| line.contains("model.artifact")),
        "{missing:?}"
    );
}

#[test]
fn a_graceful_close_of_the_backend_carries_the_one_deadline_of_the_settings() {
    let mut settings = settings();
    settings.server.shutdown_timeout = FOR_EVER;
    let given = Rc::new(Cell::new(None));
    let seen = given.clone();
    let requested = Rc::new(Cell::new(None));
    let asked = requested.clone();
    let code = serve(
        &settings,
        move |settings| {
            let mut started = start(settings)?;
            let shutdown = started.shutdown;
            started.shutdown = Box::new(move |close| {
                seen.set(Some(close));
                shutdown(close)
            });
            Ok(started)
        },
        move |_| {
            asked.set(Some(Instant::now()));
            EXIT_SIGTERM
        },
    );
    assert_eq!(code, EXIT_SIGTERM);
    let Some(Close::Graceful(deadline)) = given.get() else {
        panic!("the backend was not closed gracefully: {:?}", given.get());
    };
    // The deadline is the stop request plus the one timeout: neither before it, nor another timeout after it (the
    // timeout is an hour, so that no host is slow enough to tell the two apart by the time the stop took).
    let requested = requested.get().expect("the stop was requested");
    assert!(
        deadline >= requested + FOR_EVER,
        "the deadline is shorter than the timeout"
    );
    assert!(
        deadline < requested + 2 * FOR_EVER,
        "the deadline is longer than the timeout"
    );
}

#[test]
fn running_and_queued_requests_finish_before_the_timeout() {
    // The timeout is not waited out: the stop returns as soon as both requests finished, and a stop that did not
    // wait for them would answer the queued one with a refusal.
    let mut settings = settings();
    settings.server.shutdown_timeout = FOR_EVER;
    let (clients, answers) = channel();
    let generations = returns({
        let clients = clients.clone();
        move || {
            let (started, backend) = start_scripted(&settings, Script::Hung).expect("a scripted backend");
            let code = serve(
                &settings,
                |_| Ok(started),
                |addr| {
                    let running = clients.clone();
                    spawn(move || {
                        running
                            .send(("running", Ok(exchange(addr, "POST", CHAT, Some(&chat(true, 20))))))
                            .ok()
                    });
                    until("the first request to run", backend.signal(), || {
                        backend.signal().queue().0 == 1
                    });
                    until("the first token", backend.signal(), || {
                        backend
                            .generations()
                            .first()
                            .is_some_and(|generation| generation.emit_held("tok0 "))
                    });
                    // What the queued request will get once it runs: the running generation holds its script already.
                    backend.set_script(Script::hello());
                    let queued = clients.clone();
                    spawn(move || {
                        queued
                            .send(("queued", Ok(exchange(addr, "POST", CHAT, Some(&chat(false, 20))))))
                            .ok()
                    });
                    until("the second request to wait", backend.signal(), || {
                        backend.signal().queue().1 == 1
                    });
                    // The running generation ends on its own, once the stop has begun: the stop closes the idle
                    // connection.
                    let running = backend.generations().remove(0);
                    let idle = idle_connection(addr);
                    spawn(move || {
                        assert!(closed_by_server(idle), "the stop did not begin");
                        assert!(running.finish_held_ok(20, false), "the generation was not held");
                    });
                    EXIT_SIGTERM
                },
            );
            assert_eq!(code, EXIT_SIGTERM);
            backend.generations().len()
        }
    });
    drop(clients);
    let (running, queued) = answered(&answers);
    let (running, queued) = (running.expect("an answer"), queued.expect("an answer"));
    assert_eq!(status(&running), 200, "{running}");
    assert!(running.contains("\"finish_reason\":\"length\""), "{running}");
    assert!(running.contains("[DONE]"), "{running}");
    assert_eq!(status(&queued), 200, "{queued}");
    assert!(queued.contains("Hello, world"), "{queued}");
    assert_eq!(generations, 2);
}
