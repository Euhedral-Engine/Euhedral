use super::*;

/// A fake of the owner's bookkeeping across a request: `prompt` rows in chunks, then steps that each commit `commits`.
fn run(prompt: &[usize], commits: &[usize]) -> (Drafter, u64) {
    let mut drafter = Drafter::default();
    let mut position = 0u64;
    for (index, rows) in prompt.iter().enumerate() {
        drafter.tapped(*rows).unwrap();
        position += *rows as u64;
        if index + 1 < prompt.len() {
            let (start, taken) = drafter.take_context().unwrap();
            assert_eq!((start + taken as u64), position);
        }
    }
    for count in commits {
        let context = drafter.begin_step(position, 6).unwrap();
        if let Some((start, rows)) = context {
            assert_eq!(start + rows as u64, position);
        }
        drafter.committed(position, *count).unwrap();
        position += *count as u64;
        assert_eq!(drafter.position(), position);
    }
    (drafter, position)
}

#[test]
fn the_context_ends_at_the_anchor_through_every_step() {
    let (drafter, position) = run(&[512, 512, 37], &[1, 7, 3, 2, 7]);
    assert_eq!(drafter.position(), position);
    assert_eq!(position, 1061 + 20);
}

#[test]
fn the_first_step_takes_the_last_prompt_chunk_and_later_steps_the_committed_rows() {
    let mut drafter = Drafter::default();
    drafter.tapped(40).unwrap();
    assert_eq!(drafter.begin_step(40, 6).unwrap(), Some((0, 40)));
    drafter.committed(40, 4).unwrap();
    assert_eq!(drafter.begin_step(44, 6).unwrap(), Some((40, 4)));
}

#[test]
fn a_step_at_another_position_than_the_context_ends_at_is_refused() {
    let mut drafter = Drafter::default();
    drafter.tapped(40).unwrap();
    let why = drafter.begin_step(41, 6).unwrap_err();
    assert!(why.contains("40") && why.contains("41"), "{why}");
}

#[test]
fn a_verification_that_commits_over_pending_rows_is_refused() {
    let mut drafter = Drafter::default();
    drafter.tapped(40).unwrap();
    assert!(drafter.committed(0, 3).is_err());
    assert!(drafter.tapped(5).is_err());
}

#[test]
fn a_prompt_resumed_from_a_checkpoint_has_its_context_end_there() {
    let mut drafter = Drafter::default();
    drafter.resumed_at(1024);
    // The prompt's last chunk after the checkpoint is the first step's context, from the checkpoint's position.
    drafter.tapped(40).unwrap();
    assert_eq!(drafter.begin_step(1064, 6).unwrap(), Some((1024, 40)));
    assert!(
        Drafter::default().begin_step(1064, 6).is_err(),
        "a cold context does not end there"
    );
}

#[test]
fn a_step_with_nothing_pending_has_no_context_update() {
    let mut drafter = Drafter::default();
    assert_eq!(drafter.begin_step(0, 6).unwrap(), None);
}
