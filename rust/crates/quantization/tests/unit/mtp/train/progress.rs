use super::*;

fn identity(corpus: &str) -> Identity {
    Identity::new(corpus.to_owned(), "m".to_owned(), "a".to_owned(), &settings(), 3)
}

/// The decision for a state `found`, of the run `identity("a")`.
fn decide(found: Found<'_>, best_exists: bool, fresh: bool) -> Result<Resume, StateError> {
    Progress::resume(
        settings(),
        vec![1, 2, 4],
        5,
        &identity("a"),
        found,
        if best_exists { Best::Unread } else { Best::Missing },
        fresh,
    )
}

/// The best a state of the run `identity("a")` continues with when `best.bin` holds `file`.
fn continued_with(state: &Header, file: &Header) -> Progress {
    let resume = Progress::resume(
        settings(),
        vec![1, 2, 4],
        5,
        &identity("a"),
        Found::Header(state),
        Best::Header(file),
        false,
    );
    match resume {
        Ok(Resume::Continue(progress)) => progress,
        other => panic!("not a state to continue: {other:?}"),
    }
}

/// A state that knows the best of step 10 with 1.5 accepted drafts, and the best file of a run at `step` with
/// `accepted` drafts, of the identity `corpus`.
fn state_and_best(step: u32, accepted: f64, corpus: &str) -> (Header, Header) {
    let mut state = progress();
    state.step = 12;
    state.best = 1.5;
    state.best_step = 10;
    let mut file = progress();
    file.step = step;
    file.best = accepted;
    (saved(&state), file.best_header(&identity(corpus)))
}

fn settings() -> Settings {
    Settings {
        depths: 2,
        rows: 4,
        keys: 8,
        tokens: 3,
        epochs: 2,
        warmup: 2,
        evaluate_every: 2,
        ..Settings::default()
    }
}

fn progress() -> Progress {
    Progress::new(settings(), vec![1, 2, 4], 5)
}

/// A trained window of `count` lineages whose depth-1 targets are `first` and depth-2 are all answers.
fn window(first: &[i32], predicted_first: &[i32]) -> (Vec<i32>, Vec<i32>) {
    let count = first.len();
    let mut checked = first.to_vec();
    checked.extend(vec![5; count]);
    let mut predicted = predicted_first.to_vec();
    predicted.extend(vec![5; count]);
    (checked, predicted)
}

fn train(progress: &mut Progress, checked: &[i32], predicted: &[i32]) -> Option<Update> {
    let count = checked.len() / 2;
    progress.trained(&Trained {
        labelled: true,
        count,
        checked,
        predicted,
        losses: &[1.0, 2.0],
    })
}

#[test]
fn an_epoch_visits_every_training_sequence_once_then_reshuffles_and_the_last_ends_in_the_final_evaluation() {
    let mut progress = progress();
    let mut seen = Vec::new();
    for _ in 0..3 {
        let Next::Sequence(sequence) = progress.advance() else {
            panic!("the epoch ended early")
        };
        seen.push(sequence);
    }
    assert_eq!(seen, shuffled(&[1, 2, 4], 0));
    let Next::Sequence(first) = progress.advance() else {
        panic!("the second epoch did not start")
    };
    assert_eq!((progress.epoch(), first), (1, shuffled(&[1, 2, 4], 1)[0]));
    progress.advance();
    progress.advance();
    assert_eq!(progress.advance(), Next::Final);
    assert_eq!(progress.epoch(), 2);
}

#[test]
fn lineages_wait_for_tokens_then_an_update_at_the_scheduled_rate_is_owed() {
    let mut progress = progress();
    let (checked, predicted) = window(&[5, 5], &[5, 5]);
    assert_eq!(train(&mut progress, &checked, &predicted), None);
    let update = train(&mut progress, &checked, &predicted).unwrap();
    assert_eq!(update.step, 1);
    // Warm-up of two updates: the first is half the set rate.
    assert_eq!(update.projection_rate, 1e-5);
    assert_eq!(progress.pending, 0);
}

#[test]
fn a_lineage_with_no_depth_one_target_is_not_waiting_for_an_update() {
    let mut progress = progress();
    let (checked, predicted) = window(&[NO_TARGET, OUTSIDE_HEAD, 5], &[0, 0, 5]);
    assert_eq!(train(&mut progress, &checked, &predicted), None);
    assert_eq!(progress.pending, 2);
}

#[test]
fn an_unlabelled_window_trains_nothing() {
    let mut progress = progress();
    let update = progress.trained(&Trained {
        labelled: false,
        count: 4,
        checked: &[],
        predicted: &[],
        losses: &[],
    });
    assert_eq!((update, progress.pending), (None, 0));
}

#[test]
fn an_evaluation_falls_due_every_evaluate_every_updates_and_is_taken_once() {
    let mut progress = progress();
    let (checked, predicted) = window(&[5, 5, 5], &[5, 5, 5]);
    assert!(train(&mut progress, &checked, &predicted).is_some());
    assert!(!progress.take_evaluation_due());
    assert!(train(&mut progress, &checked, &predicted).is_some());
    assert!(progress.take_evaluation_due());
    assert!(!progress.take_evaluation_due());
}

#[test]
fn no_evaluate_every_means_no_evaluation_between_updates() {
    let mut progress = Progress::new(
        Settings {
            evaluate_every: 0,
            ..settings()
        },
        vec![1],
        5,
    );
    let (checked, predicted) = window(&[5, 5, 5], &[5, 5, 5]);
    assert!(train(&mut progress, &checked, &predicted).is_some());
    assert!(!progress.take_evaluation_due());
}

#[test]
fn every_tenth_update_reports_the_mean_loss_and_top_1_of_the_labelled_drafts_and_starts_over() {
    let mut progress = Progress::new(
        Settings {
            tokens: 1,
            ..settings()
        },
        vec![1],
        5,
    );
    // Ten windows: summed losses 1 and 2 over 20 and 30 labelled drafts; depth 1 is right for half of them. A draft without a target is not counted.
    let (checked, predicted) = window(&[5, 6, NO_TARGET], &[5, 0, 0]);
    let mut reports = Vec::new();
    for _ in 0..10 {
        let update = train(&mut progress, &checked, &predicted).unwrap();
        reports.extend(progress.report(&update));
    }
    assert_eq!(reports.len(), 1);
    assert_eq!(
        reports[0],
        "step 10 (epoch 0, 0/1): d1 loss 0.500 top-1 0.500 d2 loss 0.667 top-1 1.000"
    );
    let update = train(&mut progress, &checked, &predicted).unwrap();
    assert_eq!(progress.report(&update), None);
    assert_eq!(progress.tally.count[0], 2);
}

#[test]
fn the_first_evaluation_is_not_saved_as_state_and_a_better_one_replaces_the_best() {
    let mut progress = progress();
    let mut evaluation = Evaluation::new(2);
    evaluation.add(false, 1, &[5, 5], &[5, 5]);
    let initial = progress.evaluated(&evaluation, true, false);
    assert_eq!(
        (initial.mean, initial.improved, initial.save_state, initial.finished),
        (2.0, true, false, false)
    );
    assert!(
        initial
            .line
            .starts_with("before training: held-out accepted drafts 2.0000 per lineage (1 lineages)")
    );
    let worse = Evaluation::new(2);
    let later = progress.evaluated(&worse, false, true);
    assert_eq!(
        (later.mean, later.improved, later.save_state, later.finished),
        (0.0, false, true, true)
    );
    assert_eq!(progress.best(), 2.0);
}

#[test]
fn an_evaluation_counts_leading_accepted_drafts_of_lineages_whose_every_draft_has_a_target() {
    let mut evaluation = Evaluation::new(2);
    // Lineage 0: both accepted. 1: the first only. 2: a rejected token outside the head. 3: no target at depth 2.
    evaluation.add(
        false,
        4,
        &[5, 6, OUTSIDE_HEAD, 7, 5, 6, 6, NO_TARGET],
        &[5, 6, 5, 7, 5, 0, 6, 0],
    );
    evaluation.add(true, 1, &[3, 3], &[3, 4]);
    assert_eq!(evaluation.lineages(), 4);
    assert_eq!(evaluation.mean(), (2.0 + 1.0 + 0.0 + 1.0) / 4.0);
    assert_eq!(evaluation.kind_lineages, [3, 1]);
    assert_eq!(evaluation.kind_accepted, [3, 1]);
    assert_eq!(evaluation.reached[..2], [3, 1]);
}

#[test]
fn an_evaluation_of_no_lineages_is_zero() {
    let evaluation = Evaluation::new(3);
    assert_eq!((evaluation.lineages(), evaluation.mean()), (0, 0.0));
}

fn saved(progress: &Progress) -> Header {
    progress.header(&identity("a"))
}

#[test]
fn a_state_resumes_where_it_was_with_the_waiting_lineages_and_the_order_of_its_epoch() {
    let mut progress = progress();
    for _ in 0..4 {
        progress.advance();
    }
    progress.pending = 2;
    progress.step = 7;
    progress.best = 1.25;
    let resumed = decide(Found::Header(&saved(&progress)), true, false).unwrap();
    let Resume::Continue(mut resumed) = resumed else {
        panic!("not a state to continue")
    };
    assert_eq!(
        (
            resumed.epoch(),
            resumed.position(),
            resumed.step(),
            resumed.pending,
            resumed.best()
        ),
        (1, (1, 3), 7, 2, 1.25)
    );
    assert_eq!(resumed.advance(), progress.advance());
}

#[test]
fn a_state_of_another_run_is_refused_naming_the_parts_that_differ() {
    let other = Progress::new(settings(), vec![1, 2, 4], 5).header(&identity("b"));
    assert_eq!(
        decide(Found::Header(&other), true, false).err(),
        Some(StateError::Foreign {
            differs: vec!["corpus"]
        })
    );
    let moved = Identity::new("a".to_owned(), "m2".to_owned(), "a".to_owned(), &settings(), 4);
    let other = Progress::new(settings(), vec![1, 2, 4], 5).header(&moved);
    assert_eq!(
        decide(Found::Header(&other), true, false).err(),
        Some(StateError::Foreign {
            differs: vec!["model", "settings"]
        })
    );
}

#[test]
fn a_header_with_no_identity_is_a_torn_state_and_is_refused() {
    assert_eq!(
        decide(Found::Header(&Header::new()), true, false).err(),
        Some(StateError::Torn)
    );
    assert_eq!(
        decide(Found::Header(&Header::new()), false, false).err(),
        Some(StateError::Torn)
    );
}

#[test]
fn nothing_saved_starts_fresh_but_best_parameters_without_a_state_are_refused() {
    assert!(matches!(decide(Found::Missing, false, false), Ok(Resume::Fresh)));
    assert_eq!(decide(Found::Missing, true, false).err(), Some(StateError::Leftover));
}

#[test]
fn a_fresh_start_is_taken_over_whatever_is_saved_and_only_when_asked() {
    let torn = Header::new();
    let foreign = Progress::new(settings(), vec![1, 2, 4], 5).header(&identity("b"));
    for found in [Found::Missing, Found::Header(&torn), Found::Header(&foreign)] {
        assert!(matches!(decide(found, true, true), Ok(Resume::Fresh)));
    }
    assert!(decide(Found::Header(&foreign), true, false).is_err());
}

#[test]
fn the_identity_is_the_digests_and_settings_not_where_the_files_lie() {
    let settings = settings();
    let same = Identity::new("c".to_owned(), "m".to_owned(), "a".to_owned(), &settings, 3);
    assert_eq!(
        same,
        Identity::new("c".to_owned(), "m".to_owned(), "a".to_owned(), &settings, 3)
    );
    let mut other = settings;
    other.tokens += 1;
    assert_ne!(
        same,
        Identity::new("c".to_owned(), "m".to_owned(), "a".to_owned(), &other, 3)
    );
    assert_ne!(
        same,
        Identity::new("c".to_owned(), "m".to_owned(), "a".to_owned(), &settings, 4)
    );
}

#[test]
fn a_state_of_a_finished_run_is_complete_and_trains_nothing() {
    let mut progress = progress();
    progress.epoch = 2;
    let resumed = decide(Found::Header(&saved(&progress)), true, false).unwrap();
    assert!(matches!(resumed, Resume::Complete(ref done) if done.epoch() == 2));
}

#[test]
fn a_state_the_run_cannot_have_reached_or_cannot_read_is_refused() {
    let mut header = saved(&progress());
    header.set("cursor", "4");
    assert!(matches!(
        decide(Found::Header(&header), true, false),
        Err(StateError::Past { cursor: 4, .. })
    ));
    let mut header = saved(&progress());
    header.set("epoch", "3");
    assert!(matches!(
        decide(Found::Header(&header), true, false),
        Err(StateError::Past { .. })
    ));
    let mut header = saved(&progress());
    header.set("epoch", "2");
    header.set("cursor", "1");
    assert!(matches!(
        decide(Found::Header(&header), true, false),
        Err(StateError::Past { .. })
    ));
    for key in ["epoch", "cursor", "step", "best", "pending"] {
        let mut header = saved(&progress());
        header.set(key, "x");
        assert_eq!(
            decide(Found::Header(&header), true, false).err(),
            Some(StateError::Field(match key {
                "epoch" => EPOCH,
                "cursor" => CURSOR,
                "step" => STEP,
                "best" => BEST,
                _ => PENDING,
            })),
            "{key}"
        );
        header.remove(key);
        assert!(decide(Found::Header(&header), true, false).is_err(), "{key} missing");
    }
}

#[test]
fn the_best_header_names_the_step_and_the_accepted_drafts() {
    let mut progress = progress();
    progress.step = 4;
    progress.best = 0.5;
    let header = progress.best_header(&identity("a"));
    assert_eq!((header.get("step"), header.get("accepted")), (Some("4"), Some("0.5")));
}

#[test]
fn a_best_file_found_after_the_state_and_better_is_the_best_to_beat() {
    let (state, file) = state_and_best(14, 1.75, "a");
    let mut resumed = continued_with(&state, &file);
    assert_eq!((resumed.best(), resumed.best_step), (1.75, 14));
    // Between the state's best and the file's: not an improvement, so best.bin is not replaced.
    let between = Evaluation::new(2);
    assert!(!resumed.evaluated(&between, false, false).improved);
    assert_eq!(resumed.best(), 1.75);
}

#[test]
fn an_evaluation_strictly_better_than_the_newer_best_file_still_improves_and_is_recorded_in_the_next_state() {
    let (state, file) = state_and_best(14, 1.75, "a");
    let mut resumed = continued_with(&state, &file);
    let mut better = Evaluation::new(2);
    better.add(false, 1, &[5, 6], &[5, 6]);
    resumed.step = 20;
    let verdict = resumed.evaluated(&better, false, false);
    assert!(verdict.improved);
    let header = resumed.header(&identity("a"));
    assert_eq!(header.get(BEST_STEP), Some("20"));
}

#[test]
fn a_best_file_not_newer_or_not_better_or_not_the_runs_own_is_not_taken() {
    for (step, accepted, corpus) in [
        (10, 1.75, "a"),
        (9, 1.75, "a"),
        (14, 1.5, "a"),
        (14, 1.25, "a"),
        (14, 1.75, "b"),
    ] {
        let (state, file) = state_and_best(step, accepted, corpus);
        let resumed = continued_with(&state, &file);
        assert_eq!(
            (resumed.best(), resumed.best_step),
            (1.5, 10),
            "{step} {accepted} {corpus}"
        );
    }
    let (state, mut file) = state_and_best(14, 1.75, "a");
    file.remove(ACCEPTED);
    assert_eq!(continued_with(&state, &file).best(), 1.5);
    file.set(ACCEPTED, "nan");
    file.set(STEP, "14");
    assert_eq!(continued_with(&state, &file).best(), 1.5);
    assert_eq!(continued_with(&state, &Header::new()).best(), 1.5);
}

#[test]
fn a_state_without_the_record_of_its_best_step_knows_of_no_newer_best() {
    let (mut state, file) = state_and_best(14, 1.75, "a");
    state.remove(BEST_STEP);
    let resumed = continued_with(&state, &file);
    assert_eq!((resumed.best(), resumed.best_step), (1.5, 0));
}
