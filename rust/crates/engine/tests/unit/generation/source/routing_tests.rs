use super::*;
use crate::prefix::Speculation as CheckpointKind;

const DEPTH: usize = 6;

#[test]
fn a_greedy_request_on_a_dflash2_artifact_drafts_with_the_drafter() {
    let route = route(&Speculation::Artifact, false, false, Some(3), Some(DEPTH)).unwrap();
    assert_eq!(route, Route::Dflash2(DEPTH));
    let state = speculating(route, 4096, 30, 128).unwrap();
    assert!(state.drafter().is_some());
    assert_eq!(
        state.draft_kind().caching(),
        Some(CheckpointKind::Dflash2),
        "the drafter's rings are in the checkpoints"
    );
}

#[test]
fn a_sampled_or_constrained_request_on_a_dflash2_artifact_decodes_plainly() {
    // `host_selects`: a sampled request, a constrained one and a hidden-row one.
    for constrained in [false, true] {
        let route = route(&Speculation::Artifact, true, constrained, None, Some(DEPTH)).unwrap();
        assert_eq!(route, Route::Plain, "constrained: {constrained}");
        assert!(speculating(route, 4096, 30, 128).is_none());
    }
    let greedy_constrained = route(&Speculation::Artifact, false, true, None, Some(DEPTH)).unwrap();
    assert_eq!(greedy_constrained, Route::Plain);
    assert_eq!(
        route(&Speculation::Off, false, false, None, Some(DEPTH)).unwrap(),
        Route::Plain
    );
}

#[test]
fn an_mtp_artifact_keeps_its_drafts_for_a_sampled_request_but_not_a_constrained_one() {
    assert_eq!(
        route(&Speculation::Artifact, true, false, Some(3), None).unwrap(),
        Route::Mtp(3)
    );
    assert_eq!(
        route(&Speculation::Artifact, false, false, Some(3), None).unwrap(),
        Route::Mtp(3)
    );
    assert_eq!(
        route(&Speculation::Artifact, true, true, Some(3), None).unwrap(),
        Route::Plain
    );
    let state = speculating(Route::Mtp(3), 4096, 30, 128).unwrap();
    assert!(state.drafter().is_none());
    assert_eq!(state.draft_kind().caching(), Some(CheckpointKind::Mtp));
}

#[test]
fn a_request_for_drafts_an_artifact_cannot_make_is_refused() {
    assert!(matches!(
        route(&Speculation::Artifact, false, false, None, None),
        Err(AdmissionError::SpeculationUnavailable)
    ));
}

#[test]
fn a_forced_step_that_scores_copies_its_row_in_the_quantum() {
    for rows in [1, 4] {
        assert!(forced_copies_rows(rows, Role::Prefill { last: true }), "{rows} rows");
        assert!(forced_copies_rows(rows, Role::Decode), "{rows} rows");
    }
    assert!(forced_copies_rows(4, Role::Verify));
}

#[test]
fn a_forced_quantum_that_scores_nothing_copies_nothing() {
    assert!(!forced_copies_rows(1, Role::Prefill { last: false }));
    assert!(!forced_copies_rows(1, Role::Settle));
    assert!(!forced_copies_rows(1, Role::Verify));
}

#[test]
fn the_frames_of_two_sequences_are_never_on_one_chain() {
    let hash = |frame: Task| frame.header().id_hash();
    for kind in [Kind::Reaped, Kind::Logits] {
        assert_ne!(hash(step(kind, 0, || {})), hash(step(kind, 1, || {})), "{kind:?}");
    }
    assert_ne!(
        hash(step_frame(0, || {})),
        hash(step_frame(1, || {})),
        "the control frame"
    );
    assert_eq!(
        hash(step_frame(2, || {})),
        hash(step_frame(2, || {})),
        "one sequence keeps its chain"
    );
}

#[test]
fn hidden_states_are_refused_with_speculation_or_without_a_draft_layer() {
    assert_eq!(hidden_refusal(false, &Speculation::Artifact, false), None);
    assert_eq!(hidden_refusal(true, &Speculation::Off, true), None);
    assert_eq!(
        hidden_refusal(true, &Speculation::Artifact, true),
        Some(AdmissionError::HiddenWithSpeculation)
    );
    assert_eq!(
        hidden_refusal(true, &Speculation::Off, false),
        Some(AdmissionError::HiddenUnavailable)
    );
}
