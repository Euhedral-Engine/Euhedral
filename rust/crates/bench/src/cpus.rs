//! The benchmark's worker CPU selection: the configuration's `cpus` (`all`, `one-per-core`, `performance`,
//! `performance-one-per-core`, or processor ids and ranges such as `2-5,8`), then `excludeCpus` and `excludeCores`,
//! resolved to the explicit list the engine's `host.cpus` takes. It is the set the engine may run workers on, not a
//! pin.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::RangeInclusive;

use euhedral_hardware_utils::affinity;
use euhedral_hardware_utils::topology::Topology;
use euhedral_inference_settings::{Auto, CpuList, Settings};

use crate::error::ConfigError;

/// A named selection of the configuration's `cpus`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CpuSelection {
    All,
    OnePerCore,
    Performance,
    PerformanceOnePerCore,
    /// Explicit ids and inclusive ranges, as written (the same CPU named twice is selected once).
    Ids(Vec<RangeInclusive<u32>>),
}

impl CpuSelection {
    /// Parses the `cpus` text: a keyword, or ids and ranges. Each item is trimmed and empty items are skipped.
    pub fn parse(text: &str) -> Result<CpuSelection, ConfigError> {
        match text.trim() {
            "all" => Ok(CpuSelection::All),
            "one-per-core" => Ok(CpuSelection::OnePerCore),
            "performance" => Ok(CpuSelection::Performance),
            "performance-one-per-core" => Ok(CpuSelection::PerformanceOnePerCore),
            ids => {
                let items: Vec<String> = ids
                    .split(',')
                    .map(|item| item.chars().filter(|c| !c.is_whitespace()).collect::<String>())
                    .filter(|item| !item.is_empty())
                    .collect();
                if items.is_empty() {
                    return invalid("cpus selects no processors");
                }
                let list = CpuList::parse(&items.join(",")).map_err(|_| {
                    ConfigError::Invalid(format!(
                        "cpus must be all, one-per-core, performance, performance-one-per-core or processor ids and \
                         ranges such as 2-5,8 (got \"{ids}\")"
                    ))
                })?;
                Ok(CpuSelection::Ids(list.ranges().to_vec()))
            }
        }
    }
}

/// One logical CPU: the core it belongs to and whether that core is a performance core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuEntry {
    pub cpu: u32,
    pub core: u32,
    pub performance: bool,
}

/// The host's CPUs with their cores, and which of them the process may use.
///
/// `known` is every CPU of the topology: the exclusions are checked against it. `available` (the online CPUs inside
/// the process's affinity mask) is what a selection draws from. A platform that does not tell performance cores from
/// efficiency cores marks every CPU as performance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    entries: BTreeMap<u32, CpuEntry>,
    available: BTreeSet<u32>,
}

impl CpuTopology {
    /// The topology of `entries`, of which the CPUs in `available` may be used (CPUs not among the entries are
    /// ignored).
    pub fn new(entries: impl IntoIterator<Item = CpuEntry>, available: impl IntoIterator<Item = u32>) -> CpuTopology {
        let entries: BTreeMap<u32, CpuEntry> = entries.into_iter().map(|entry| (entry.cpu, entry)).collect();
        let available = available.into_iter().filter(|cpu| entries.contains_key(cpu)).collect();
        CpuTopology { entries, available }
    }

    /// A topology whose every CPU is available.
    pub fn unrestricted(entries: impl IntoIterator<Item = CpuEntry>) -> CpuTopology {
        let entries: Vec<CpuEntry> = entries.into_iter().collect();
        let available = entries.iter().map(|entry| entry.cpu).collect::<Vec<_>>();
        CpuTopology::new(entries, available)
    }

    /// The host's topology; the available CPUs are those of the process's base affinity mask.
    pub fn system() -> CpuTopology {
        let topology = Topology::system();
        let mask = affinity::base_mask();
        CpuTopology::new(
            topology.cpu_infos().map(|info| CpuEntry {
                cpu: info.cpu as u32,
                core: info.core as u32,
                performance: topology.p_cpu_set().contains(info.cpu) || !topology.e_cpu_set().contains(info.cpu),
            }),
            topology
                .cpu_infos()
                .filter(|info| mask.contains(info.cpu))
                .map(|info| info.cpu as u32),
        )
    }

    fn one_per_core(&self, cpus: &BTreeSet<u32>) -> BTreeSet<u32> {
        let mut cores = BTreeSet::new();
        // Ascending ids: the first CPU met of a core is its lowest.
        cpus.iter()
            .copied()
            .filter(|cpu| cores.insert(self.entries[cpu].core))
            .collect()
    }

    fn performance(&self) -> BTreeSet<u32> {
        self.entries
            .values()
            .filter(|entry| entry.performance && self.available.contains(&entry.cpu))
            .map(|entry| entry.cpu)
            .collect()
    }

    fn outside<T>(&self, cpu: u32) -> Result<T, ConfigError> {
        invalid(format!(
            "cpus names processor {cpu}, which is not available to the process (available: {})",
            ResolvedCpus(self.available.iter().copied().collect())
        ))
    }

    /// The CPUs `selection` names, less `exclude_cpus` and every CPU of `exclude_cores`, ascending.
    pub fn resolve(
        &self,
        selection: &CpuSelection,
        exclude_cpus: &[u32],
        exclude_cores: &[u32],
    ) -> Result<ResolvedCpus, ConfigError> {
        let all = &self.available;
        let mut chosen = match selection {
            CpuSelection::All => all.clone(),
            CpuSelection::OnePerCore => self.one_per_core(all),
            CpuSelection::Performance => self.performance(),
            CpuSelection::PerformanceOnePerCore => self.one_per_core(&self.performance()),
            CpuSelection::Ids(ranges) => {
                let mut ids = BTreeSet::new();
                for range in ranges {
                    // Bounds first: a huge range is refused without being expanded.
                    if all.last().is_none_or(|last| range.end() > last) {
                        return self.outside(*range.end());
                    }
                    for cpu in range.clone() {
                        if !all.contains(&cpu) {
                            return self.outside(cpu);
                        }
                        ids.insert(cpu);
                    }
                }
                ids
            }
        };
        if chosen.is_empty() {
            return invalid("cpus selects no processors");
        }
        if let Some(unknown) = exclude_cpus.iter().find(|cpu| !self.entries.contains_key(cpu)) {
            return invalid(format!("excludeCpus names unknown processor {unknown}"));
        }
        let cores: BTreeSet<u32> = self.entries.values().map(|entry| entry.core).collect();
        if let Some(unknown) = exclude_cores.iter().find(|core| !cores.contains(core)) {
            return invalid(format!("excludeCores names unknown core {unknown}"));
        }
        for cpu in exclude_cpus {
            chosen.remove(cpu);
        }
        chosen.retain(|cpu| !exclude_cores.contains(&self.entries[cpu].core));
        if chosen.is_empty() {
            return invalid("excludeCpus and excludeCores leave no processors");
        }
        Ok(ResolvedCpus(chosen.into_iter().collect()))
    }
}

fn invalid<T>(message: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError::Invalid(message.into()))
}

/// The resolved worker CPUs, ascending.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedCpus(Vec<u32>);

impl ResolvedCpus {
    pub fn ids(&self) -> &[u32] {
        &self.0
    }

    /// The list in the form `host.cpus` takes.
    pub fn to_list(&self) -> CpuList {
        // The text is built from ascending ids and ranges, which `CpuList::parse` accepts.
        CpuList::parse(&self.to_string()).unwrap_or_else(|_| unreachable!("ids and ranges are a valid CPU list"))
    }
}

/// Hands the resolved CPUs to the engine as `host.cpus`, the set its workers may run on.
pub fn apply(settings: &mut Settings, cpus: &ResolvedCpus) {
    settings.host.cpus = Auto::Value(cpus.to_list());
}

impl fmt::Display for ResolvedCpus {
    /// Ids and ranges such as `2-5,8`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        let mut ids = self.0.iter().copied().peekable();
        while let Some(start) = ids.next() {
            let mut end = start;
            while ids.next_if_eq(&(end + 1)).is_some() {
                end += 1;
            }
            if !first {
                f.write_str(",")?;
            }
            first = false;
            if end == start {
                write!(f, "{start}")?;
            } else {
                write!(f, "{start}-{end}")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "../tests/unit/cpus.rs"]
mod tests;
