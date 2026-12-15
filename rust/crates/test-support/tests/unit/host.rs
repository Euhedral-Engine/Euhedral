use super::*;

fn ids(list: &CpuList) -> Vec<u32> {
    list.ids().collect()
}

#[test]
fn a_window_of_the_allowed_cpus_wraps_around_the_end_and_moves_with_the_salt() {
    let allowed: Vec<u32> = (10..20).collect();
    assert_eq!(ids(&host_cpu_list(&allowed, 0)), [10, 11, 12, 13]);
    assert_eq!(ids(&host_cpu_list(&allowed, 1)), [14, 15, 16, 17]);
    assert_eq!(ids(&host_cpu_list(&allowed, 2)), [18, 19, 10, 11]);
}

#[test]
fn a_process_that_may_use_fewer_cpus_than_the_limit_gets_them_all() {
    assert_eq!(ids(&host_cpu_list(&[3, 5], 7)), [3, 5]);
}

#[test]
#[should_panic(expected = "the test host CPU list \"\" from []")]
fn a_process_that_may_run_on_no_cpu_is_refused_naming_the_empty_list() {
    host_cpu_list(&[], 0);
}

#[test]
fn settings_that_name_their_cpus_are_left_as_they_are() {
    let mut settings = Settings::with_model(ModelSettings::default());
    let named = CpuList::parse("2-3").unwrap();
    settings.host.cpus = Auto::Value(named.clone());
    limit_host_cpus(&mut settings);
    assert_eq!(settings.host.cpus, Auto::Value(named));
}
