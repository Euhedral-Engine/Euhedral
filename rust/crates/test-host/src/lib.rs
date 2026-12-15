//! Host settings for tests: a host runtime that starts and closes in milliseconds.
//!
//! A runtime started with default settings runs one worker for every CPU the process may use, and starting and closing
//! them all costs seconds of CPU on a large machine. A test of what a runtime does for its caller needs a few workers.

#![cfg_attr(not(test), warn(unreachable_pub))]

use std::collections::hash_map::DefaultHasher;
use std::env;
use std::hash::{Hash, Hasher};
use std::process;

use euhedral_hardware_utils::affinity;
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};

/// The most CPUs a test's host runtime uses.
const TEST_HOST_CPUS: usize = 4;

/// Settings of a model-less test whose host runtime uses [`TEST_HOST_CPUS`] of the CPUs this process may run on.
///
/// The CPUs are a window of the allowed ones whose start is a hash of the test target (Bazel's `TEST_TARGET`, and
/// `TEST_SHARD_INDEX` when set), so test targets that run at the same time spread over the machine and a target gets
/// the same window every run. Without Bazel the start comes from the process id. (Bazel's sandbox gives every test a
/// process id namespace of its own, so the process id alone would be the same in each.)
///
/// # Panics
///
/// When the process may run on no CPU, or the chosen list does not parse; the message names the value.
pub fn host_settings() -> Settings {
    let mut settings = Settings::with_model(ModelSettings::default());
    let allowed = affinity::base_mask();
    let ids: Vec<u32> = (0..allowed.span())
        .filter(|cpu| allowed.contains(*cpu))
        .filter_map(|cpu| u32::try_from(cpu).ok())
        .collect();
    settings.host.cpus = Auto::Value(host_cpu_list(&ids, salt(environment, process::id())));
    settings
}

#[allow(
    clippy::disallowed_methods,
    reason = "single reader of the environment: this test helper reads which test target it runs in"
)]
fn environment(name: &str) -> Option<String> {
    env::var(name).ok()
}

/// A number that differs between test targets: a hash of `TEST_TARGET` and `TEST_SHARD_INDEX`, else `process`.
fn salt(environment: impl Fn(&str) -> Option<String>, process: u32) -> u64 {
    let Some(target) = environment("TEST_TARGET") else {
        return u64::from(process);
    };
    let mut hasher = DefaultHasher::new();
    target.hash(&mut hasher);
    environment("TEST_SHARD_INDEX").hash(&mut hasher);
    hasher.finish()
}

/// The list of [`TEST_HOST_CPUS`] of `allowed` (all of them when there are fewer), a window that starts at `salt`
/// windows from the first and wraps around the end.
fn host_cpu_list(allowed: &[u32], salt: u64) -> CpuList {
    let count = allowed.len().min(TEST_HOST_CPUS);
    let start = if allowed.is_empty() {
        0
    } else {
        (salt % allowed.len() as u64) as usize
    };
    let text = (0..count)
        .map(|offset| allowed[(start + offset) % allowed.len()].to_string())
        .collect::<Vec<_>>()
        .join(",");
    CpuList::parse(&text).unwrap_or_else(|why| panic!("the test host CPU list {text:?} from {allowed:?}: {why}"))
}

#[cfg(test)]
#[path = "../tests/unit/crate_root.rs"]
mod tests;
