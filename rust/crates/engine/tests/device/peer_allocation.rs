//! The process's own device accounting against another process's allocation. The tests are `#[ignore]`d and run
//! locally in a memory-capped scope. The library comes from `euhedral.cuda.library`.
//!
//! The helper is this executable run again on [`HELPER`], with `HELPER_VARIABLE` set: it allocates a gibibyte, reports it
//! on its standard output, and holds it until its standard input closes.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]
#![allow(clippy::print_stdout, reason = "a test reports what it measured")]
#![allow(
    clippy::disallowed_methods,
    reason = "no-wait, blocking I/O and waiting calls: a test waits on the helper process and the device"
)]

use crate::common;

use std::env;
use std::io::{BufRead, BufReader, Read, stdin};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use euhedral_inference_cuda::{CudaLibrary, DeviceBuffer};

const HELPER: &str = "peer_allocation::the_helper_holds_a_gibibyte_until_its_input_closes";
const HELPER_VARIABLE: &str = "EUHEDRAL_PEER_ALLOCATION_HELPER";
const ALLOCATED: &str = "peer allocated";
const GIB: usize = 1 << 30;

/// The longest the test waits for the helper to report; past it the helper never allocated.
const HANG_GUARD: Duration = Duration::from_secs(120);

/// Kills the helper when the test ends or fails, so a failed assertion leaves no process holding the card.
struct Helper(Child);

impl Drop for Helper {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The helper's side: runs only when the test below started it.
#[test]
#[ignore = "started by the test of the process's own accounting"]
fn the_helper_holds_a_gibibyte_until_its_input_closes() {
    if env::var_os(HELPER_VARIABLE).is_none() {
        return;
    }
    let library = PathBuf::from(test_support::require_property("euhedral.cuda.library").expect("the library"));
    let library = CudaLibrary::load(&library).expect("the CUDA library loads");
    let held = DeviceBuffer::alloc(&library, GIB).expect("the helper allocates");
    println!("{ALLOCATED}");
    let mut input = Vec::new();
    stdin().read_to_end(&mut input).unwrap();
    drop(held);
}

#[test]
#[ignore = "needs a GPU and the native library"]
fn another_process_allocating_leaves_the_process_accounting_unmoved() {
    let Some(library) = test_support::require_property("euhedral.cuda.library").map(PathBuf::from) else {
        return;
    };
    // The exclusive card: `live_bytes` counts the whole process, so no other test of this binary may allocate or free a
    // device buffer between the readings.
    let _card = common::card();
    let library = CudaLibrary::load(&library).unwrap();

    let live_before = DeviceBuffer::live_bytes();
    let free_before = library.free_bytes().unwrap();
    let mut command = Command::new(env::current_exe().unwrap());
    command
        .args(["--exact", HELPER, "--ignored", "--nocapture", "--test-threads=1"])
        .env(HELPER_VARIABLE, "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut helper = Helper(command.spawn().expect("the helper starts"));
    let output = helper.0.stdout.take().unwrap();
    let (reported, allocated) = mpsc::channel();
    // The helper's line follows the test harness's own text on that line; the reader drains the output to its end.
    thread::spawn(move || {
        let mut found = false;
        for line in BufReader::new(output).lines().map_while(Result::ok) {
            if !found && line.contains(ALLOCATED) {
                found = true;
                let _ = reported.send(());
            }
        }
    });
    // The helper reports after its allocation returned: the gate is the line, never a time.
    allocated
        .recv_timeout(HANG_GUARD)
        .expect("the helper never reported its allocation");

    let free_after = library.free_bytes().unwrap();
    println!(
        "the helper holds {GIB} bytes: the card's free memory moved by {} bytes, the process's live bytes by {}",
        free_before as i64 - free_after as i64,
        DeviceBuffer::live_bytes() as i64 - live_before as i64
    );
    assert_eq!(
        DeviceBuffer::live_bytes(),
        live_before,
        "another process's allocation moved this process's live bytes"
    );

    // The count is not constant: this process's own allocation moves it by exactly its size.
    let own = DeviceBuffer::alloc(&library, 64 << 20).unwrap();
    assert_eq!(DeviceBuffer::live_bytes(), live_before + own.bytes() as u64);
    drop(own);
    assert_eq!(DeviceBuffer::live_bytes(), live_before);
}
