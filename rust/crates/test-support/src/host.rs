//! Host settings for tests: a host runtime that starts and closes in milliseconds.
//!
//! A runtime started with default settings runs one worker for every CPU the process may use, and starting and closing
//! them all costs seconds of CPU on a large machine. A test of what a runtime does for its caller needs a few workers.

use std::process;

use euhedral_hardware_utils::affinity;
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};

/// The most CPUs a test's host runtime uses.
pub const TEST_HOST_CPUS: usize = 4;

/// Limits the host runtime of `settings` to [`TEST_HOST_CPUS`] of the CPUs this process may run on. Settings that
/// already name their CPUs are left as they are.
///
/// The CPUs are a window of the allowed ones that starts at a place set by the process id, so test processes that run
/// at the same time spread over the machine and do not all share its first CPUs.
///
/// # Panics
///
/// When the process may run on no CPU, or the chosen list does not parse; the message names the value.
pub fn limit_host_cpus(settings: &mut Settings) {
    if matches!(settings.host.cpus, Auto::Value(_)) {
        return;
    }
    let allowed = affinity::base_mask();
    let ids: Vec<u32> = (0..allowed.span())
        .filter(|cpu| allowed.contains(*cpu))
        .filter_map(|cpu| u32::try_from(cpu).ok())
        .collect();
    settings.host.cpus = Auto::Value(host_cpu_list(&ids, process::id()));
}

/// Settings of a model-less test with the host runtime limited as [`limit_host_cpus`] says.
pub fn host_settings() -> Settings {
    let mut settings = Settings::with_model(ModelSettings::default());
    limit_host_cpus(&mut settings);
    settings
}

/// The list of [`TEST_HOST_CPUS`] of `allowed` (all of them when there are fewer), a window that starts at `salt`
/// windows from the first and wraps around the end.
fn host_cpu_list(allowed: &[u32], salt: u32) -> CpuList {
    let count = allowed.len().min(TEST_HOST_CPUS);
    let start = if allowed.is_empty() {
        0
    } else {
        (salt as usize).wrapping_mul(TEST_HOST_CPUS) % allowed.len()
    };
    let text = (0..count)
        .map(|offset| allowed[(start + offset) % allowed.len()].to_string())
        .collect::<Vec<_>>()
        .join(",");
    CpuList::parse(&text).unwrap_or_else(|why| panic!("the test host CPU list {text:?} from {allowed:?}: {why}"))
}

#[cfg(test)]
#[path = "../tests/unit/host.rs"]
mod tests;
