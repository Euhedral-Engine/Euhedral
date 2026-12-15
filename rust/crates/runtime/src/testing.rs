//! Host settings for tests: a host runtime that starts and closes in milliseconds.
//!
//! A runtime started with default settings runs one worker for every CPU the process may use, and starting and closing
//! them all costs seconds of CPU on a large machine. A test of what a runtime does for its caller needs a few workers.

use euhedral_hardware_utils::affinity;
use euhedral_inference_settings::{Auto, CpuList, ModelSettings, Settings};

/// The most CPUs a test's host runtime uses.
pub const TEST_HOST_CPUS: usize = 4;

/// Limits the host runtime of `settings` to the first [`TEST_HOST_CPUS`] CPUs this process may run on. Settings that
/// already name their CPUs are left as they are; so are the settings of a process that reports no CPU.
pub fn limit_host_cpus(settings: &mut Settings) {
    if matches!(settings.host.cpus, Auto::Value(_)) {
        return;
    }
    let allowed = affinity::base_mask();
    let ids: Vec<String> = (0..allowed.span())
        .filter(|cpu| allowed.contains(*cpu))
        .take(TEST_HOST_CPUS)
        .map(|cpu| cpu.to_string())
        .collect();
    if let Ok(list) = CpuList::parse(&ids.join(",")) {
        settings.host.cpus = Auto::Value(list);
    }
}

/// Settings of a model-less test with the host runtime limited as [`limit_host_cpus`] says.
pub fn host_settings() -> Settings {
    let mut settings = Settings::with_model(ModelSettings::default());
    limit_host_cpus(&mut settings);
    settings
}
