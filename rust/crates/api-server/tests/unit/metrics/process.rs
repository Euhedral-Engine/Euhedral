use super::*;

#[test]
fn the_stat_fields_follow_a_command_name_with_spaces_and_parentheses() {
    let stat = "42 (a b) c) S 1 2 3";
    assert_eq!(stat_fields(stat), Some(vec!["S", "1", "2", "3"]));
    assert_eq!(stat_fields("no name"), None);
}

#[test]
fn the_usage_is_that_of_the_time_since_the_last_scrape() {
    let window = UsageWindow::default();
    let second = 1_000_000_000;
    // One CPU second in ten, on two processors: the whole life is the first window.
    assert!((window.take(second, 10 * second, 2) - 0.05).abs() < 1e-9);
    // Nothing used in the next ten seconds: the usage is 0, not the 0.025 of the whole life.
    assert!(window.take(second, 20 * second, 2).abs() < 1e-9);
    // Four CPU seconds in the next ten on two processors.
    assert!((window.take(5 * second, 30 * second, 2) - 0.2).abs() < 1e-9);
    // A clock or counter that went back is not a negative usage.
    assert_eq!(window.take(0, 10 * second, 2), 0.0);
}

#[test]
fn the_boot_time_is_the_btime_line() {
    assert_eq!(
        boot_time("cpu  1 2 3\nbtime 1700000000\nprocesses 5\n"),
        Some(1_700_000_000.0)
    );
    assert_eq!(boot_time("cpu  1 2 3\n"), None);
}

#[test]
fn the_soft_limit_is_the_first_number_and_unlimited_is_none() {
    let text = "Limit Soft Limit Hard Limit Units\nMax open files            1024                 4096                 files\n";
    assert_eq!(soft_open_files_limit(text), Some(1024));
    let text = "Max open files            unlimited            unlimited            files\n";
    assert_eq!(soft_open_files_limit(text), None);
}

#[cfg(any(target_os = "linux", windows))]
#[test]
fn this_process_answers() {
    let reading = read();
    assert!(reading.cpu_seconds.is_some_and(|cpu| cpu >= 0.0));
    assert!(reading.open_files.is_some_and(|files| files > 0));
    assert!(reading.start_time_seconds.is_some_and(|start| start > 1.0e9));
}

#[cfg(any(target_os = "linux", windows))]
#[test]
fn the_start_time_is_the_same_at_every_reading_and_the_uptime_is_there() {
    let first = read();
    let second = read();
    assert_eq!(first.start_time_seconds, second.start_time_seconds);
    assert!(first.uptime_seconds.is_some());
}

#[cfg(target_os = "linux")]
#[test]
fn the_uptime_and_the_cpu_time_do_not_go_back() {
    let first = read();
    let mut spin = 0u64;
    for each in 0..2_000_000u64 {
        spin = spin.wrapping_add(each);
    }
    assert!(spin > 0);
    let second = read();
    assert!(second.uptime_seconds >= first.uptime_seconds);
    assert!(second.cpu_seconds >= first.cpu_seconds);
}
