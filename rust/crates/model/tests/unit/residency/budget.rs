use euhedral_io::MAX_PIECE;

use super::*;
use crate::error::PlanError;

const GIB: u64 = 1 << 30;
const BLOCK: u64 = HOST_ALIGNMENT;

#[test]
fn available_memory_keeps_ten_percent_and_never_less_than_four_gib() {
    // 100 GiB available: the 10% margin (10 GiB) is above the floor.
    assert_eq!(HostBudget::of_available(100 * GIB, Auto::Auto).resident_bytes, 90 * GIB);
    // 20 GiB: 10% is 2 GiB, the 4 GiB floor applies.
    assert_eq!(HostBudget::of_available(20 * GIB, Auto::Auto).resident_bytes, 16 * GIB);
    // 10% of 123 GiB + 1 byte rounds down; the margin is 12.3 GiB, above the floor.
    let odd = 123 * GIB + 1;
    assert_eq!(HostBudget::of_available(odd, Auto::Auto).resident_bytes, odd - odd / 10);
    // Under the floor nothing is left.
    assert_eq!(HostBudget::of_available(3 * GIB, Auto::Auto).resident_bytes, 0);
}

#[test]
fn a_stated_margin_replaces_the_rule() {
    let margin = |bytes| Auto::Value(ByteSize(bytes));
    assert_eq!(
        HostBudget::of_available(100 * GIB, margin(GIB)).resident_bytes,
        99 * GIB
    );
    assert_eq!(HostBudget::of_available(100 * GIB, margin(0)).resident_bytes, 100 * GIB);
    assert_eq!(HostBudget::of_available(20 * GIB, margin(30 * GIB)).resident_bytes, 0);
    let of = HostBudget::of(None, Some(100 * GIB), margin(2 * GIB), GIB);
    assert_eq!(of.pinned_bytes(), Some(97 * GIB));
}

#[test]
fn a_stated_budget_is_used_as_stated_and_an_automatic_one_leaves_the_runtime_its_reserve() {
    let automatic = HostBudget::of(None, Some(100 * GIB), Auto::Auto, GIB);
    assert_eq!(automatic.source, BudgetSource::Automatic);
    assert_eq!(automatic.pinned_bytes(), Some(89 * GIB));

    let stated = HostBudget::of(Some(200 * GIB), Some(100 * GIB), Auto::Auto, GIB);
    assert_eq!(stated.source, BudgetSource::Explicit);
    assert_eq!(
        stated.pinned_bytes(),
        Some(200 * GIB),
        "larger than the machine can spare, used as stated"
    );

    assert_eq!(
        HostBudget::of(Some(0), Some(100 * GIB), Auto::Auto, 0).pinned_bytes(),
        Some(0)
    );
    assert_eq!(
        HostBudget::of(Some(8 * GIB), None, Auto::Auto, 0).pinned_bytes(),
        Some(8 * GIB),
        "a stated budget needs no figure from the machine"
    );
}

fn host(available: u64) -> Option<HostMemory> {
    Some(HostMemory {
        total: 2 * available,
        available,
    })
}

#[test]
fn a_stated_figure_above_the_headroom_is_refused_naming_both_values() {
    let error = HostBudget::from_probe(host(16 * GIB), Some(24 * GIB), Auto::Auto, 0).expect_err("refused");
    assert_eq!(
        error,
        PlanError::HostLimitBeyondAvailable {
            setting: "memory.host-limit",
            stated: 24 * GIB,
            available: 16 * GIB
        }
    );
    let message = error.to_string();
    assert!(message.contains("memory.host-limit"), "{message}");
    assert!(message.contains(&(24 * GIB).to_string()), "{message}");
    assert!(message.contains(&(16 * GIB).to_string()), "{message}");
}

#[test]
fn a_stated_figure_up_to_the_headroom_or_with_no_known_headroom_is_admitted() {
    for (probed, stated) in [(host(16 * GIB), 16 * GIB), (host(16 * GIB), 0), (None, 200 * GIB)] {
        let budget = HostBudget::from_probe(probed, Some(stated), Auto::Auto, 0).unwrap();
        assert_eq!(budget.source, BudgetSource::Explicit);
        assert_eq!(budget.pinned_bytes(), Some(stated));
    }
}

#[test]
fn an_unstated_budget_is_derived_from_the_probe_and_unknown_without_one() {
    let derived = HostBudget::from_probe(host(100 * GIB), None, Auto::Auto, GIB).unwrap();
    assert_eq!(derived, HostBudget::of(None, Some(100 * GIB), Auto::Auto, GIB));
    assert_eq!(derived.source, BudgetSource::Automatic);
    let unknown = HostBudget::from_probe(None, None, Auto::Auto, 0).unwrap();
    assert_eq!(unknown, HostBudget::unknown());
}

#[test]
fn nothing_stated_and_nothing_known_is_an_unknown_budget() {
    let unknown = HostBudget::of(None, None, Auto::Auto, 0);
    assert_eq!(unknown.source, BudgetSource::Unknown);
    assert_eq!(unknown.pinned_bytes(), None);
}

#[test]
fn auto_pinned_pool_is_a_256th_of_memory_and_at_least_64_mib() {
    assert_eq!(default_pinned_pool_bytes(Some(64 * GIB)), 256 << 20);
    assert_eq!(default_pinned_pool_bytes(Some(8 * GIB)), 64 << 20);
    assert_eq!(default_pinned_pool_bytes(None), 64 << 20);
}

#[test]
fn an_unset_read_piece_is_the_most_the_ring_allows() {
    let piece = DiskReadPiece::from_setting(Auto::Auto).expect("auto is valid");
    assert_eq!(piece.bytes(), MAX_PIECE);
}

#[test]
fn a_stated_read_piece_of_whole_blocks_is_kept() {
    let piece = DiskReadPiece::from_setting(Auto::Value(ByteSize::mib(8))).expect("8 MiB is whole blocks");
    assert_eq!(piece.bytes(), 8 << 20);
    let limit = DiskReadPiece::from_setting(Auto::Value(ByteSize(MAX_PIECE as u64))).expect("the limit");
    assert_eq!(limit.bytes(), MAX_PIECE);
}

#[test]
fn a_read_piece_that_is_zero_unaligned_or_over_the_limit_is_refused_naming_the_value() {
    for bytes in [0, 1, BLOCK + 1, MAX_PIECE as u64 + BLOCK] {
        let refusal = DiskReadPiece::from_setting(Auto::Value(ByteSize(bytes))).expect_err("refused");
        assert!(refusal.contains(&format!("is {bytes} bytes")), "{refusal}");
        assert!(refusal.contains(&MAX_PIECE.to_string()), "{refusal}");
    }
}

#[test]
fn a_read_piece_is_the_option_every_read_of_the_port_carries() {
    let piece = DiskReadPiece::from_setting(Auto::Value(ByteSize(BLOCK))).expect("a block");
    assert_eq!(piece.options().piece, Some(BLOCK as usize));
}

#[test]
fn a_weights_limit_above_the_headroom_is_refused_naming_the_setting_and_both_values() {
    let error = refuse_weights_limit_against(host(16 * GIB), 24 * GIB).expect_err("refused");
    assert_eq!(
        error,
        PlanError::HostLimitBeyondAvailable {
            setting: "memory.host-weights-limit",
            stated: 24 * GIB,
            available: 16 * GIB
        }
    );
    let message = error.to_string();
    assert!(message.contains("memory.host-weights-limit"), "{message}");
    assert!(message.contains(&(24 * GIB).to_string()), "{message}");
    assert!(message.contains(&(16 * GIB).to_string()), "{message}");
}

#[test]
fn a_weights_limit_equal_to_the_headroom_or_with_no_known_headroom_is_admitted() {
    assert_eq!(refuse_weights_limit_against(host(16 * GIB), 16 * GIB), Ok(()));
    assert_eq!(refuse_weights_limit_against(host(16 * GIB), 0), Ok(()));
    assert_eq!(refuse_weights_limit_against(None, 200 * GIB), Ok(()));
}

#[test]
fn flash_rechecks_both_limits_after_the_machine_loses_headroom() {
    let probe = |available, stated, weights| HostBudget::flash_from_probe(host(available), stated, weights, Auto::Auto);
    let initial = 20 * GIB;
    let fresh = initial - GIB / 2;
    for (stated, weights, setting) in [
        (Some(initial), None, HOST_LIMIT),
        (None, Some(initial), HOST_WEIGHTS_LIMIT),
    ] {
        assert!(probe(initial, stated, weights).is_ok());
        let refusal = probe(fresh, stated, weights).unwrap_err();
        assert!(
            matches!(refusal, PlanError::HostLimitBeyondAvailable {setting: name, available, stated} if name == setting && available == fresh && stated == initial)
        );
    }
    for stated in [None, Some(18 * GIB)] {
        let budget = probe(fresh, stated, Some(17 * GIB)).unwrap();
        assert_eq!(budget.pinnable_bytes, fresh - 4 * GIB);
        assert_eq!(budget.resident_bytes, stated.unwrap_or(fresh - 4 * GIB));
    }
    let transport = probe(fresh, Some(0), Some(GIB)).unwrap();
    assert_eq!(
        (transport.pinnable_bytes, transport.resident_bytes),
        (GIB, fresh - 4 * GIB)
    );
}

#[test]
fn dense_and_flash_rechecks_use_the_current_headroom_for_both_stated_limits() {
    let probe = |available, stated, weights| HostBudget::dense_from_probe(host(available), stated, weights, Auto::Auto);
    let initial = 20 * GIB;
    let fresh = initial - GIB / 2;
    for (stated, weights, setting) in [
        (Some(initial), None, HOST_LIMIT),
        (None, Some(initial), HOST_WEIGHTS_LIMIT),
        (Some(GIB), Some(initial), HOST_WEIGHTS_LIMIT),
    ] {
        assert_eq!(probe(initial, stated, weights), Ok(Some(initial)));
        assert_eq!(
            probe(fresh, stated, weights),
            Err(PlanError::HostLimitBeyondAvailable {
                setting,
                available: fresh,
                stated: initial
            })
        );
        assert!(HostBudget::flash_from_probe(host(initial), stated, weights, Auto::Auto).is_ok());
        assert!(HostBudget::flash_from_probe(host(fresh), stated, weights, Auto::Auto).is_err());
    }
    assert_eq!(probe(initial, None, None), Ok(Some(initial - 4 * GIB)));
    assert_eq!(probe(fresh, None, None), Ok(Some(fresh - 4 * GIB)));
    assert_eq!(probe(fresh, Some(fresh), None), Ok(Some(fresh)));
    assert_eq!(probe(fresh, None, Some(fresh)), Ok(Some(fresh)));
    assert_eq!(probe(fresh, Some(fresh), Some(GIB)), Ok(Some(GIB)));
    assert_eq!(probe(fresh, Some(0), Some(fresh)), Ok(Some(fresh)));
    assert_eq!(HostBudget::dense_from_probe(None, None, None, Auto::Auto), Ok(None));
}
