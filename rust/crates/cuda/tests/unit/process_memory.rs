#![allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]

use super::{ATTEMPTS, CudaError, INSUFFICIENT_SIZE, NOT_AVAILABLE, ProcessInfo, held_bytes, read_list};

fn entry(pid: u32, used_gpu_memory: u64) -> ProcessInfo {
    ProcessInfo {
        pid,
        used_gpu_memory,
        gpu_instance_id: 0,
        compute_instance_id: 0,
    }
}

#[test]
fn the_entries_of_the_pid_are_summed_and_other_pids_are_ignored() {
    let entries = [entry(7, 100), entry(8, 1000), entry(7, 20)];
    assert_eq!(held_bytes(&entries, 7).unwrap(), 120);
}

#[test]
fn a_pid_with_no_entry_is_refused_not_zero() {
    let entries = [entry(8, 1000)];
    assert!(matches!(
        held_bytes(&entries, 7),
        Err(CudaError::ProcessNotListed { pid: 7 })
    ));
    assert!(matches!(
        held_bytes(&[], 7),
        Err(CudaError::ProcessNotListed { pid: 7 })
    ));
}

#[test]
fn an_entry_without_a_figure_is_refused() {
    let entries = [entry(7, 100), entry(7, NOT_AVAILABLE)];
    assert!(matches!(
        held_bytes(&entries, 7),
        Err(CudaError::ProcessMemoryUnavailable { pid: 7 })
    ));
}

#[test]
fn a_list_longer_than_the_buffer_is_read_again_with_room() {
    let mut calls = 0;
    let listed = read_list(|count, entries| {
        calls += 1;
        let total = 40;
        if (*count as usize) < total {
            *count = total as u32;
            return INSUFFICIENT_SIZE;
        }
        for index in 0..total {
            // SAFETY: the buffer holds `*count >= total` records.
            unsafe { *entries.add(index) = entry(index as u32, 1) };
        }
        *count = total as u32;
        0
    })
    .unwrap();
    assert_eq!(calls, 2);
    assert_eq!(listed.len(), 40);
    assert_eq!(listed[39].pid, 39);
}

#[test]
fn a_list_that_keeps_growing_is_refused_after_the_bound() {
    let mut calls = 0;
    let result = read_list(|count, _| {
        calls += 1;
        *count += 100;
        INSUFFICIENT_SIZE
    });
    assert_eq!(calls, ATTEMPTS);
    assert!(matches!(
        result,
        Err(CudaError::Library {
            status: INSUFFICIENT_SIZE,
            ..
        })
    ));
}
