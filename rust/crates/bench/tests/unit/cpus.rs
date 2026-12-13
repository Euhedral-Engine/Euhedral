use euhedral_inference_settings::ModelSettings;

use super::*;

/// Cores 0-3 are performance cores with two CPUs each (CPUs c and c+8, as Intel numbers SMT siblings), cores
/// 4-7 are efficiency cores with one CPU each.
fn hybrid() -> CpuTopology {
    let performance = (0..4).flat_map(|core| [(core, core), (core + 8, core)]);
    let efficiency = (4..8).map(|core| (core, core));
    CpuTopology::unrestricted(performance.chain(efficiency).map(|(cpu, core)| CpuEntry {
        cpu,
        core,
        performance: core < 4,
    }))
}

fn flat(cpus: u32, smt: bool) -> CpuTopology {
    CpuTopology::unrestricted((0..cpus).map(|cpu| CpuEntry {
        cpu,
        core: if smt { cpu / 2 } else { cpu },
        performance: true,
    }))
}

fn resolve(topology: &CpuTopology, cpus: &str, cpu: &[u32], core: &[u32]) -> Result<String, String> {
    let selection = CpuSelection::parse(cpus).map_err(|ConfigError::Invalid(m)| m)?;
    topology
        .resolve(&selection, cpu, core)
        .map(|resolved| resolved.to_string())
        .map_err(|ConfigError::Invalid(m)| m)
}

#[test]
fn keywords_on_a_hybrid_host() {
    let host = hybrid();
    assert_eq!(resolve(&host, "all", &[], &[]).unwrap(), "0-11");
    assert_eq!(resolve(&host, "one-per-core", &[], &[]).unwrap(), "0-7");
    assert_eq!(resolve(&host, "performance", &[], &[]).unwrap(), "0-3,8-11");
    assert_eq!(resolve(&host, "performance-one-per-core", &[], &[]).unwrap(), "0-3");
}

#[test]
fn smt_on_and_off() {
    assert_eq!(resolve(&flat(8, true), "one-per-core", &[], &[]).unwrap(), "0,2,4,6");
    assert_eq!(resolve(&flat(8, false), "one-per-core", &[], &[]).unwrap(), "0-7");
    // Without a distinction every CPU is a performance CPU.
    assert_eq!(resolve(&flat(8, true), "performance", &[], &[]).unwrap(), "0-7");
    assert_eq!(
        resolve(&flat(8, true), "performance-one-per-core", &[], &[]).unwrap(),
        "0,2,4,6"
    );
}

#[test]
fn explicit_ids_and_ranges() {
    let host = flat(12, false);
    assert_eq!(resolve(&host, "2-5,8", &[], &[]).unwrap(), "2-5,8");
    assert_eq!(resolve(&host, " 8,2-3,3 ", &[], &[]).unwrap(), "2-3,8");
    for lenient in ["2-5, 8", "2 - 5,8", "2-5,,8,"] {
        assert_eq!(resolve(&host, lenient, &[], &[]).unwrap(), "2-5,8", "{lenient:?}");
    }
    assert!(resolve(&host, ",", &[], &[]).unwrap_err().contains("selects no"));
    assert!(resolve(&host, "2-12", &[], &[]).unwrap_err().contains("processor 12"));
    for bad in ["", " , ", "a", "5-2", "-1", "0-4000000000"] {
        assert!(resolve(&host, bad, &[], &[]).is_err(), "{bad:?}");
    }
}

#[test]
fn exclusions() {
    let host = hybrid();
    assert_eq!(resolve(&host, "performance-one-per-core", &[], &[0]).unwrap(), "1-3");
    // Excluding a core removes both of its SMT CPUs.
    assert_eq!(resolve(&host, "all", &[], &[0, 4]).unwrap(), "1-3,5-7,9-11");
    assert_eq!(
        resolve(&host, "all", &[0, 8, 15], &[]).unwrap_err(),
        "excludeCpus names unknown processor 15"
    );
    assert_eq!(resolve(&host, "all", &[1, 9], &[7]).unwrap(), "0,2-6,8,10-11");
    // A CPU outside the selection is still a known one.
    assert_eq!(resolve(&host, "performance-one-per-core", &[5], &[]).unwrap(), "0-3");
    assert!(resolve(&host, "all", &[], &[8]).unwrap_err().contains("unknown core 8"));
}

#[test]
fn an_empty_result_is_refused() {
    let host = hybrid();
    assert!(
        resolve(&host, "performance-one-per-core", &[], &[0, 1, 2, 3])
            .unwrap_err()
            .contains("leave no")
    );
    assert!(resolve(&host, "2", &[2], &[]).unwrap_err().contains("leave no"));
    let efficiency_only = CpuTopology::unrestricted((0..2).map(|cpu| CpuEntry {
        cpu,
        core: cpu,
        performance: false,
    }));
    assert!(
        resolve(&efficiency_only, "performance", &[], &[])
            .unwrap_err()
            .contains("selects no")
    );
}

#[test]
fn the_list_round_trips_into_host_cpus() {
    let resolved = hybrid().resolve(&CpuSelection::Performance, &[], &[]).unwrap();
    assert_eq!(resolved.to_list().ids().collect::<Vec<_>>(), resolved.ids());
    assert_eq!(resolved.to_string(), "0-3,8-11");
}

/// Eight CPUs, two per core; the process may use only 2-5.
fn masked() -> CpuTopology {
    let entries = (0..8).map(|cpu| CpuEntry {
        cpu,
        core: cpu / 2,
        performance: cpu < 6,
    });
    CpuTopology::new(entries, 2..6)
}

#[test]
fn the_process_mask_bounds_the_selection_but_not_the_exclusions() {
    let host = masked();
    assert_eq!(resolve(&host, "all", &[], &[]).unwrap(), "2-5");
    assert_eq!(resolve(&host, "one-per-core", &[], &[]).unwrap(), "2,4");
    assert_eq!(resolve(&host, "performance", &[], &[]).unwrap(), "2-5");
    assert_eq!(resolve(&host, "performance-one-per-core", &[], &[]).unwrap(), "2,4");
    assert!(resolve(&host, "1-3", &[], &[]).unwrap_err().contains("processor 1"));
    assert!(resolve(&host, "5-6", &[], &[]).unwrap_err().contains("processor 6"));
    assert_eq!(resolve(&host, "2-5", &[], &[]).unwrap(), "2-5");
    // Known CPUs and cores outside the mask may be excluded; ones the host does not have may not.
    assert_eq!(resolve(&host, "all", &[0, 7], &[2]).unwrap(), "2-3");
    assert_eq!(resolve(&host, "all", &[], &[0]).unwrap(), "2-5");
    assert!(resolve(&host, "all", &[8], &[]).is_err());
    assert!(resolve(&host, "all", &[], &[4]).is_err());
}

#[test]
fn the_host_topology_is_consistent() {
    let host = CpuTopology::system();
    let all = host.resolve(&CpuSelection::All, &[], &[]).unwrap();
    for selection in [
        CpuSelection::OnePerCore,
        CpuSelection::Performance,
        CpuSelection::PerformanceOnePerCore,
    ] {
        let chosen = host.resolve(&selection, &[], &[]).unwrap();
        assert!(chosen.ids().iter().all(|cpu| all.ids().contains(cpu)), "{selection:?}");
    }
}

#[test]
fn apply_sets_host_cpus() {
    let mut settings = Settings::with_model(ModelSettings {
        artifact: "a.edrl".into(),
        name: "a".into(),
    });
    let resolved = hybrid().resolve(&CpuSelection::Performance, &[], &[0]).unwrap();
    apply(&mut settings, &resolved);
    assert_eq!(settings.host.cpus, Auto::Value(CpuList::parse("1-3,9-11").unwrap()));
}
