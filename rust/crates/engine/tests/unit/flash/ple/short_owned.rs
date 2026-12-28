use super::*;

#[test]
fn first_scored_linux_prefill_uses_the_largest_ordinary_loan_class() {
    for rows in [2049, 3963, 3964, 3965, 4095, 4096] {
        assert!(first_prefill_uses_owned_reads(true, true, rows));
    }
    for rows in [0, 1, 511, 512, 2048, 4097, 7936] {
        assert!(!first_prefill_uses_owned_reads(true, true, rows));
    }
}

#[test]
fn unsupported_hosts_and_later_prefill_keep_the_existing_transport() {
    for rows in [3964, 4096] {
        assert!(!first_prefill_uses_owned_reads(false, true, rows));
        assert!(!first_prefill_uses_owned_reads(true, false, rows));
    }
}

#[test]
fn short_prefill_requires_the_exact_number_of_records_and_disjoint_part_lengths() {
    for rows in [3964, 4096] {
        let records = rows * 16;
        assert!(direct::fits(rows, records));
        assert!(!direct::fits(rows, records - 1));
        assert!(!direct::fits(rows, records + 1));
        let mut end = 0;
        for part in 0..8 {
            let range = part_range(records, part);
            assert_eq!(range.start, end);
            assert_eq!(range.len() * 128, rows * 256);
            end = range.end;
        }
        assert_eq!(end, records);
    }
}
