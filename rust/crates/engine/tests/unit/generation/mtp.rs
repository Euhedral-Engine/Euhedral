use super::{DraftKind, Resume, Speculating};

fn state() -> Speculating {
    Speculating::new(3, 4096, 3000, 64)
}

#[test]
fn a_restore_of_the_drafter_starts_its_context_at_the_position_and_leaves_the_mtp_state() {
    let mut state = Speculating::new(3, 4096, 3000, 64).with_drafter();
    state.restored(2560, Resume::Drafter);
    let drafter = state.drafter_mut().unwrap();
    drafter.tapped(512).unwrap();
    assert_eq!(drafter.take_context(), Some((2560, 512)));
    assert_eq!(
        (state.mtp_position, state.prompt_catch_up, state.resuming),
        (0, None, false)
    );
}

#[test]
fn a_restore_of_the_mtp_layer_sets_the_catch_up_state_and_not_the_drafters() {
    let mut state = state();
    state.restored(2560, Resume::Mtp { whole: false });
    assert_eq!(
        (state.mtp_position, state.prompt_catch_up, state.resuming),
        (2559, Some(1), true)
    );
    state.restored(2560, Resume::Mtp { whole: true });
    assert_eq!(
        (state.mtp_position, state.prompt_catch_up, state.resuming),
        (2560, None, false)
    );
    assert!(state.drafter().is_none());
}

#[test]
fn a_catch_up_pairs_the_prompt_while_its_first_row_is_a_prompt_row() {
    let mut state = state();
    // A prompt of 3000 tokens whose last chunk is one row: the first step's catch-up is that one row.
    state.mtp_position = 2999;
    assert!(state.catch_up_pairs_prompt(3000));
    state.mtp_position = 2048;
    assert!(state.catch_up_pairs_prompt(3000));
    // Past the prompt, a catch-up pairs generated rows alone.
    state.mtp_position = 3000;
    assert!(!state.catch_up_pairs_prompt(3000));
}

#[test]
fn a_restore_with_nothing_to_set_leaves_the_state_as_it_was() {
    let mut state = state();
    state.restored(2560, Resume::Nothing);
    assert_eq!(
        (state.mtp_position, state.prompt_catch_up, state.resuming),
        (0, None, false)
    );
}

#[test]
fn the_kind_of_a_request_follows_its_drafter_and_whether_it_drafts() {
    assert_eq!(Speculating::new(3, 4096, 3000, 64).draft_kind(), DraftKind::Mtp);
    assert_eq!(Speculating::new(3, 4096, 3000, 1).draft_kind(), DraftKind::Idle);
    assert_eq!(Speculating::new(3, 4096, 4096, 64).draft_kind(), DraftKind::Idle);
    let with = |prompt, max_tokens| {
        Speculating::new(3, 4096, prompt, max_tokens)
            .with_drafter()
            .draft_kind()
    };
    assert_eq!(with(3000, 64), DraftKind::Dflash2 { drafting: true });
    assert_eq!(with(3000, 1), DraftKind::Dflash2 { drafting: false });
}

#[test]
fn a_whole_restore_goes_on_from_the_checkpoint_with_no_catch_up_to_re_pair() {
    let mut state = state();
    state.resumed_at(2560, true);
    assert_eq!(
        state.prompt_catch_up, None,
        "no one-row catch-up precedes the first chunk"
    );
    assert_eq!(state.mtp_position, 2560);
    assert!(!state.resuming);
}

#[test]
fn a_restore_with_another_token_re_pairs_the_last_row_first() {
    let mut state = state();
    state.resumed_at(2560, false);
    assert_eq!(state.prompt_catch_up, Some(1));
    assert_eq!(state.mtp_position, 2559);
    assert!(state.resuming);
}

#[test]
fn a_refused_restore_starts_the_drafters_context_over_too() {
    let mut state = state().with_drafter();
    state.drafter_mut().unwrap().resumed_at(2560);
    state.start_over();
    state.drafter_mut().unwrap().tapped(40).unwrap();
    assert_eq!(state.drafter_mut().unwrap().begin_step(40, 6).unwrap(), Some((0, 40)));
}
