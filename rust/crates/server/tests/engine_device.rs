//! The server binary on the real engine: it starts, answers a chat request, a JSON-schema chat request and a
//! `/v1/messages` request with a thinking budget and a JSON-schema output (the grammar applies after the reasoning ends),
//! and stops with 143 on SIGTERM. The artifact's tokenizer section must be the pinned upstream files' (a stale pin fails
//! first). Ignored by default (it needs the card
//! and the model artifact): run it with `--ignored` under a shared device grant, with `euhedral.cuda.library` and
//! `euhedral.qwen.rco-artifact` set.
#![cfg(unix)]
#![allow(
    clippy::print_stdout,
    clippy::expect_used,
    clippy::disallowed_methods,
    clippy::disallowed_types,
    reason = "test fixture: the test thread spawns a process and polls it with a bound"
)]

mod common;

use std::fs::{File, write};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::thread::spawn;
use std::time::{Duration, Instant};

use common::{status, try_exchange};
use serde_json::{Value, from_str};

const SERVER: &str = env!("CARGO_BIN_EXE_euhedral-server");
/// The longest the engine may take to load, and one answer to come.
const LOAD: Duration = Duration::from_secs(9 * 60);
/// The schema both constrained requests carry: an object with a city and a whole number of millions.
macro_rules! city_schema {
    () => {
        "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"population_millions\":{\"type\":\"integer\"}},\
         \"required\":[\"city\",\"population_millions\"],\"additionalProperties\":false}"
    };
}
/// A chat request whose answer must be an object with a city and a whole number of millions.
const SCHEMA_CHAT: &str = concat!(
    "{\"model\":\"m\",\"reasoning_effort\":\"none\",\"max_tokens\":300,\"temperature\":0,\"messages\":[{\"role\":\"user\",\
     \"content\":\"Name one large city in France and its population in millions.\"}],\"response_format\":{\"type\":\
     \"json_schema\",\"json_schema\":{\"name\":\"city\",\"strict\":true,\"schema\":",
    city_schema!(),
    "}}}"
);
/// The tokens the reasoning of [`THINKING_MESSAGE`] may take.
const THINKING_BUDGET: i64 = 8;
/// A `/v1/messages` request that thinks for at most [`THINKING_BUDGET`] tokens and then answers in the schema.
const THINKING_MESSAGE: &str = concat!(
    "{\"model\":\"m\",\"max_tokens\":300,\"temperature\":0,\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":8},\
     \"messages\":[{\"role\":\"user\",\"content\":\"Name one large city in France and its population in millions.\"}],\
     \"output_config\":{\"format\":{\"type\":\"json_schema\",\"schema\":",
    city_schema!(),
    "}}}"
);
/// The settings' stop window (`server.shutdown-timeout`) and the margin the process gets to exit within it.
const STOP: Duration = Duration::from_secs(20);

#[test]
#[ignore = "needs the card, the CUDA library and the model artifact"]
fn the_server_serves_a_chat_and_a_schema_answer_and_stops_on_sigterm() {
    let Some(library) = test_support::require_property("euhedral.cuda.library") else {
        return;
    };
    let Some(artifact) = test_support::require_property("euhedral.qwen.rco-artifact") else {
        return;
    };
    assert_pinned_tokenizer(&artifact);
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
    let asked = Instant::now();
    let constrained = try_exchange(addr, "POST", "/v1/chat/completions", Some(SCHEMA_CHAT));
    println!("schema chat answered after {:?}", asked.elapsed());
    let asked = Instant::now();
    let thought = try_exchange(addr, "POST", "/v1/messages", Some(THINKING_MESSAGE));
    println!("thinking message answered after {:?}", asked.elapsed());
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
    let constrained = constrained.expect("a schema chat answer");
    assert_eq!(status(&constrained), 200, "{constrained}");
    let reply = reply_of(&constrained);
    assert_matches_the_schema(reply["choices"][0]["message"]["content"].as_str(), &reply);
    let thought = thought.expect("a thinking message answer");
    assert_eq!(status(&thought), 200, "{thought}");
    assert_thinks_then_matches_the_schema(&reply_of(&thought));
}

/// The JSON body of an HTTP answer.
fn reply_of(answer: &str) -> Value {
    let (_, body) = answer.split_once("\r\n\r\n").expect("a head and a body");
    from_str(body).unwrap_or_else(|error| panic!("the body is JSON ({error}): {body}"))
}

/// `content` must parse as an object of the schema's two members; `reply` is shown when it does not.
fn assert_matches_the_schema(content: Option<&str>, reply: &Value) {
    let content = content.unwrap_or_else(|| panic!("no content: {reply}"));
    let document: Value = from_str(content).unwrap_or_else(|error| panic!("the content is JSON ({error}): {content}"));
    let members = document
        .as_object()
        .unwrap_or_else(|| panic!("not an object: {content}"));
    assert_eq!(members.len(), 2, "no member beyond the schema's: {content}");
    assert!(
        document["city"].as_str().is_some_and(|city| !city.is_empty()),
        "a city: {content}"
    );
    assert!(document["population_millions"].is_i64(), "an integer: {content}");
}

/// A messages answer has a thinking block that ends within the budget, then a text block in the schema. The answer
/// does not count the reasoning tokens, so the bound is on the output tokens: the budget, the token that ends the
/// reasoning, and at most one token per byte of the answer and one that ends it.
fn assert_thinks_then_matches_the_schema(reply: &Value) {
    let blocks = reply["content"]
        .as_array()
        .unwrap_or_else(|| panic!("no content blocks: {reply}"));
    let [thinking, answer] = blocks.as_slice() else {
        panic!("a thinking block and a text block: {reply}");
    };
    assert_eq!(thinking["type"], "thinking", "{reply}");
    assert!(
        thinking["thinking"].as_str().is_some_and(|text| !text.is_empty()),
        "it thought: {reply}"
    );
    assert_eq!(answer["type"], "text", "{reply}");
    let text = answer["text"].as_str();
    assert_matches_the_schema(text, reply);
    let output = reply["usage"]["output_tokens"]
        .as_i64()
        .unwrap_or_else(|| panic!("no usage: {reply}"));
    let bound = THINKING_BUDGET + 1 + text.map_or(0, |text| text.len() as i64) + 1;
    assert!(
        output <= bound,
        "{output} output tokens exceed {bound}: the reasoning outran its budget: {reply}"
    );
}

/// The artifact carries the tokenizer files the tests build their tokenizer from (the pinned upstream files): a
/// failure means the pins in `MODULE.bazel` (the `qwen_*` `http_file` rules) name another commit than the artifact's
/// files, and are to be updated to the commit whose files the artifact carries. Skips, as the tests do, on a Cargo run
/// without the files.
fn assert_pinned_tokenizer(artifact: &str) {
    let Some(files) = test_support::qwen_tokenizer_files().expect("the tokenizer files") else {
        return;
    };
    let pinned = [
        ("tokenizer.json", files.tokenizer.as_str()),
        ("tokenizer_config.json", files.tokenizer_config.as_str()),
        ("chat_template.jinja", files.chat_template.as_str()),
        ("special_tokens.json", test_support::QWEN_SPECIAL_TOKENS),
    ];
    let entries = artifact_tokenizer_entries(artifact);
    assert_eq!(
        entries.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(),
        pinned.map(|(name, _)| name),
        "the artifact's tokenizer section holds other files"
    );
    for ((name, carried), (_, expected)) in entries.iter().zip(pinned) {
        assert!(
            carried == expected,
            "the artifact's {name} is not the pinned file: update the pins in MODULE.bazel (the qwen_* http_file rules) \
             to the upstream commit whose files the artifact carries"
        );
    }
}

/// The entries of the tokenizer section at the end of an artifact: the body, then a 24-byte footer of the body's
/// length (big-endian, 8 bytes), a CRC-32, a version and the magic. The body is a count, then per entry a name and a
/// text, each with a big-endian 4-byte length.
fn artifact_tokenizer_entries(artifact: &str) -> Vec<(String, String)> {
    let mut file = File::open(artifact).expect("the artifact");
    file.seek(SeekFrom::End(-24)).expect("a footer");
    let mut footer = [0_u8; 24];
    file.read_exact(&mut footer).expect("a footer");
    assert_eq!(&footer[16..], b"EDRLTOKN", "the artifact ends with a tokenizer section");
    let length = i64::from_be_bytes(footer[..8].try_into().expect("8 bytes"));
    file.seek(SeekFrom::End(-24 - length)).expect("the body");
    let mut body = vec![0_u8; usize::try_from(length).expect("a length")];
    file.read_exact(&mut body).expect("the body");
    let count = u32::from_be_bytes(body[..4].try_into().expect("4 bytes")) as usize;
    let mut at = 4;
    let mut entries = Vec::new();
    for _ in 0..count {
        let mut pair = Vec::new();
        for _ in 0..2 {
            let size_end = at + 4;
            let size = u32::from_be_bytes(body[at..size_end].try_into().expect("4 bytes")) as usize;
            at = size_end + size;
            pair.push(String::from_utf8(body[size_end..at].to_vec()).expect("UTF-8"));
        }
        let text = pair.pop().expect("a text");
        entries.push((pair.pop().expect("a name"), text));
    }
    entries
}
