use super::*;

fn ids(list: &CpuList) -> Vec<u32> {
    list.ids().collect()
}

fn bazel(target: &'static str, shard: Option<&'static str>) -> impl Fn(&str) -> Option<String> {
    move |name| match name {
        "TEST_TARGET" => Some(target.to_string()),
        "TEST_SHARD_INDEX" => shard.map(str::to_string),
        _ => None,
    }
}

#[test]
fn a_window_of_the_allowed_cpus_wraps_around_the_end_and_moves_with_the_salt() {
    let allowed: Vec<u32> = (10..20).collect();
    assert_eq!(ids(&host_cpu_list(&allowed, 0)), [10, 11, 12, 13]);
    assert_eq!(ids(&host_cpu_list(&allowed, 3)), [13, 14, 15, 16]);
    assert_eq!(ids(&host_cpu_list(&allowed, 8)), [18, 19, 10, 11]);
}

#[test]
fn a_process_that_may_use_fewer_cpus_than_the_limit_gets_them_all() {
    assert_eq!(ids(&host_cpu_list(&[3, 5], 0)), [3, 5]);
}

#[test]
#[should_panic(expected = "the test host CPU list \"\" from []")]
fn a_process_that_may_run_on_no_cpu_is_refused_naming_the_empty_list() {
    host_cpu_list(&[], 0);
}

#[test]
fn the_salt_differs_between_test_targets_and_shards_and_is_the_same_on_every_run() {
    let engine = salt(bazel("//rust/crates/engine:plan_test", None), 3);
    let server = salt(bazel("//rust/crates/server:process_test", None), 3);
    assert_ne!(engine, server);
    assert_eq!(engine, salt(bazel("//rust/crates/engine:plan_test", None), 3));
    assert_ne!(engine, salt(bazel("//rust/crates/engine:plan_test", Some("1")), 3));
}

#[test]
fn without_bazel_the_salt_is_the_process_id() {
    assert_eq!(salt(|_| None, 41), 41);
}
