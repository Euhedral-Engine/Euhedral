use std::iter::empty;

use super::*;

fn small(rows: u32, keys: u32, depths: u32) -> Settings {
    Settings {
        rows,
        keys,
        depths,
        ..Settings::default()
    }
}

#[test]
fn defaults_pass_their_own_check() {
    assert_eq!(Settings::default().check(), Ok(()));
}

#[test]
fn refuses_each_setting_java_met_as_a_crash_or_a_loop() {
    let base = Settings::default();
    let refused = [
        Settings { depths: 0, ..base },
        Settings { depths: 17, ..base },
        Settings { rows: 0, ..base },
        Settings { keys: 1023, ..base },
        Settings { keys: 16385, ..base },
        Settings { tokens: 0, ..base },
        Settings { epochs: 0, ..base },
        Settings { holdout: 0, ..base },
        Settings {
            projection_rate: 0.0,
            ..base
        },
        Settings {
            projection_rate: f32::NAN,
            ..base
        },
        Settings {
            norm_rate: -1.0,
            ..base
        },
        Settings {
            norm_rate: f32::INFINITY,
            ..base
        },
    ];
    for settings in refused {
        assert!(settings.check().is_err(), "{settings:?} was accepted");
    }
    for settings in [
        Settings { depths: 16, ..base },
        Settings { keys: 16384, ..base },
        Settings { warmup: 0, ..base },
    ] {
        assert_eq!(settings.check(), Ok(()), "{settings:?} was refused");
    }
}

#[test]
fn holds_out_every_holdout_th_sequence_from_the_first() {
    let settings = Settings {
        holdout: 3,
        ..Settings::default()
    };
    let held: Vec<usize> = (0..7).filter(|&s| settings.held_out(s)).collect();
    assert_eq!(held, [0, 3, 6]);
}

#[test]
fn a_sequence_of_fewer_than_two_tokens_has_no_window() {
    let settings = small(4, 8, 2);
    assert!(windows(0, 0, &settings).is_empty());
    assert!(windows(1, 0, &settings).is_empty());
}

#[test]
fn windows_tile_the_lineages_and_the_last_is_short() {
    let windows = windows(11, 4, &small(4, 8, 2));
    let tiles: Vec<(u32, u32)> = windows.iter().map(|w| (w.a, w.count)).collect();
    assert_eq!(tiles, [(0, 4), (4, 4), (8, 2)]);
}

#[test]
fn keys_start_late_only_once_the_window_ends_past_the_key_count() {
    let windows = windows(21, 4, &small(4, 8, 2));
    let firsts: Vec<u32> = windows.iter().map(|w| w.first_key).collect();
    assert_eq!(firsts, [0, 0, 4, 8, 12]);
}

#[test]
fn a_window_is_labelled_when_its_last_target_is_an_answer_token() {
    // 3 + 2 >= 5 labels the window ending at 3; the one ending at 2 has its deepest target at token 4 < 5.
    let windows = windows(12, 5, &small(1, 4, 2));
    let first_labelled = windows.iter().position(|w| w.labelled);
    assert_eq!(first_labelled, Some(2));
    assert!(windows[2..].iter().all(|w| w.labelled));
}

#[test]
fn shuffle_follows_the_java_generator() {
    let items: Vec<usize> = (0..10).map(|i| i * 3 + 1).collect();
    assert_eq!(shuffled(&items, 0), [4, 13, 7, 19, 25, 1, 22, 28, 10, 16]);
    assert_eq!(shuffled(&items, 1), [4, 25, 22, 1, 16, 28, 10, 13, 19, 7]);
}

#[test]
fn shuffle_of_none_and_one_is_itself() {
    assert!(shuffled(&[], 3).is_empty());
    assert_eq!(shuffled(&[1], 0), [1]);
    assert_eq!(shuffled(&[1, 4], 5), [1, 4]);
}

#[test]
fn expected_steps_count_answer_lineages_and_never_fall_below_one() {
    // (10 - 1 - 4) + (20 - 1 - 4) = 20 lineages; 20 / 8 = 2.
    assert_eq!(expected_steps([(10, 4), (20, 4)].into_iter(), 8), 2);
    // A sequence that is all prompt counts none.
    assert_eq!(expected_steps([(4, 4), (0, 0)].into_iter(), 8), 1);
    assert_eq!(expected_steps(empty(), 8), 1);
}

#[test]
fn rates_warm_up_linearly_then_decay_to_a_tenth() {
    let settings = Settings {
        warmup: 4,
        epochs: 1,
        projection_rate: 1e-3,
        norm_rate: 2e-3,
        ..Settings::default()
    };
    let at = |step| rates(&settings, step, 10);
    assert_eq!(at(2), (5e-4, 1e-3));
    assert_eq!(at(4), (1e-3, 2e-3));
    // Half way through the decay the cosine is 0 and the rate is 0.55 of the set one.
    let half = at(9).0 as f64;
    assert!((half - 0.55e-3).abs() < 1e-9, "{half}");
    // At and past the end the rate stays at a tenth.
    assert_eq!(at(14), at(1000));
    assert!(((at(14).0 as f64) - 1e-4).abs() < 1e-9);
}

#[test]
fn rates_without_warm_up_start_at_the_full_rate() {
    let settings = Settings {
        warmup: 0,
        projection_rate: 1e-3,
        norm_rate: 1e-3,
        ..Settings::default()
    };
    assert_eq!(
        rates(&settings, 1, 10).0,
        1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + (PI * 0.1).cos())) as f32
    );
}
