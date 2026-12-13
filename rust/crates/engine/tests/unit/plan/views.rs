use super::*;

#[test]
fn a_quantum_runs_the_view_java_selects() {
    assert_eq!(View::of(QuantumKind::Prefill, 512, true), View::PrefillChunk);
    assert_eq!(View::of(QuantumKind::Prefill, 3, true), View::PrefillChunk);
    assert_eq!(View::of(QuantumKind::Decode, 1, false), View::Decode);
    assert_eq!(View::of(QuantumKind::Verify, 5, false), View::Verify { rows: 5 });
    assert_eq!(View::of(QuantumKind::Draft, 8, false), View::Draft { rows: 8 });
    assert_eq!(View::of(QuantumKind::Draft, 9, false), View::CatchUp { rows: 9 });
}

#[test]
fn a_draft_quantum_over_a_prompts_rows_is_a_catch_up_at_any_rows() {
    for rows in [1, 2, 8, 9] {
        assert_eq!(View::of(QuantumKind::Draft, rows, true), View::CatchUp { rows });
    }
}

#[test]
fn verification_up_to_eight_rows_runs_the_decode_topology() {
    assert_eq!(View::Verify { rows: 2 }.variant(), Variant::Verify);
    assert_eq!(View::Verify { rows: 8 }.variant(), Variant::Verify);
    assert_eq!(View::Verify { rows: 9 }.variant(), Variant::VerifyWide);
    assert!(!Variant::Decode.multi_row() && !Variant::Verify.multi_row() && !Variant::Draft.multi_row());
    assert!(Variant::VerifyWide.multi_row() && Variant::Prefill.multi_row() && Variant::CatchUp.multi_row());
}

#[test]
fn only_decode_verification_small_drafts_and_the_drafters_views_are_capturable() {
    assert!(View::Decode.capturable());
    assert!(View::Verify { rows: 8 }.capturable());
    assert!(!View::Verify { rows: 9 }.capturable());
    assert!(View::Draft { rows: 1 }.capturable());
    assert!(!View::CatchUp { rows: 9 }.capturable());
    assert!(View::Context { rows: 1 }.capturable());
    assert!(View::Context { rows: 8 }.capturable());
    assert!(!View::Context { rows: 9 }.capturable());
    assert!(View::Block.capturable());
    assert!(!View::PrefillChunk.capturable());
}
