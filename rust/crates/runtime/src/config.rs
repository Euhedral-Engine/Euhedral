//! The lattice's configuration from the settings.

use std::num::NonZeroU64;
use std::sync::Arc;

use euhedral_core::config::{FragmentConfig, IdlePolicy, LatticeConfig};
use euhedral_core::impls::{BaseCloneableObject, DefaultExecutor};
use euhedral_hardware_utils::util::CpuSet;
use euhedral_inference_settings::{Auto, Settings};

/// The fragment configuration of a host lattice: RustEE's default, except that the idle policy has fixed timing, and
/// with the most frames a worker takes at once from `host.max-batch-size` when that is stated. The policy parks a worker
/// that sits out for [`IdlePolicy::DEFAULT_IDLE_PARK`] (15 us) and keeps the contention history for
/// [`IdlePolicy::DEFAULT_CONTENTION_HALF_LIFE`] (1 ms) whatever the worker's history; the unproductive park and the
/// probe interval stay RustEE's. So a frame handed on by another frame waits at most the fixed park for a worker.
pub fn fragment_config(settings: &Settings) -> FragmentConfig {
    let policy = match IdlePolicy::fixed(IdlePolicy::DEFAULT_IDLE_PARK, IdlePolicy::DEFAULT_CONTENTION_HALF_LIFE) {
        Ok(policy) => policy,
        Err(_) => unreachable!("the default contention half-life is not zero"),
    };
    let fragment = FragmentConfig::default().with_idle_policy(policy);
    let stated = match settings.host.max_batch_size {
        Auto::Value(size) => NonZeroU64::new(u64::from(size)),
        Auto::Auto => None,
    };
    match stated {
        Some(size) => fragment.with_max_batch_size(size),
        None => fragment,
    }
}

/// The host lattice: [`fragment_config`], frames run by RustEE's default executor, and the workers on the CPUs of
/// `host.cpus` (`auto` is all of them). Nothing is pinned or restricted beyond that list.
pub fn lattice_config(settings: &Settings) -> LatticeConfig {
    let cloneable = BaseCloneableObject::new(fragment_config(settings), DefaultExecutor::new());
    let mut config = LatticeConfig::new(Arc::new(cloneable));
    if let Auto::Value(cpus) = &settings.host.cpus {
        config.allowed_cpus = cpus.ids().map(|cpu| cpu as usize).collect::<CpuSet>();
    }
    config
}
