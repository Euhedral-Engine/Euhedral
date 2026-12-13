use super::*;

fn entry(id: &str, token: u64, row: u64, length: u64, prompt: u64) -> Entry {
    Entry {
        id: id.to_owned(),
        token,
        row,
        length,
        prompt,
        sampled: false,
    }
}

/// `count` sequences of 5 tokens (2 of them the prompt), back to back.
fn files(count: u64) -> Files {
    Files {
        entries: (0..count)
            .map(|i| entry(&format!("s{i}"), 5 * i, 4 * i, 5, 2))
            .collect(),
        tokens: (0..5 * count as i32).map(|token| token % 7).collect(),
        labels: (0..5 * count as i32).map(|token| (token + 1) % 7).collect(),
        hidden_rows: 4 * count,
        vocabulary: 8,
    }
}

fn settings(holdout: u32) -> Settings {
    Settings {
        holdout,
        ..Settings::default()
    }
}

#[test]
fn every_holdout_th_sequence_is_held_out_and_the_rest_train() {
    let data = Data::new(files(7), &settings(3)).unwrap();
    assert_eq!(data.held_out(), [0, 3, 6]);
    assert_eq!(data.training(), [1, 2, 4, 5]);
}

#[test]
fn a_sequence_gives_its_own_tokens_and_choices() {
    let data = Data::new(files(3), &settings(2)).unwrap();
    let second = data.sequence(1).unwrap();
    assert_eq!(second.tokens, [5, 6, 0, 1, 2]);
    assert_eq!(second.labels, [6, 0, 1, 2, 3]);
    assert_eq!(second.prompt, 2);
    assert!(data.sequence(3).is_err());
}

#[test]
fn a_windows_hidden_rows_start_at_its_sequence_row_plus_its_first_lineage() {
    let data = Data::new(files(3), &settings(2)).unwrap();
    // Sequence 1's rows start at row 4; a window from lineage 1 of 2 rows of width 8 is bytes 5 * 16 .. + 32.
    assert_eq!(data.hidden_range(1, 1, 2, 8).unwrap(), (80, 32));
    // A sequence of 5 tokens has 4 rows: a window may end at the fourth and no later.
    assert!(data.hidden_range(1, 2, 2, 8).is_ok());
    assert!(data.hidden_range(1, 2, 3, 8).is_err());
}

#[test]
fn a_corpus_the_run_cannot_use_is_refused() {
    let long = |length: u64| {
        let mut files = files(2);
        files.entries[1] = entry("long", 5, 4, length, 2);
        files.tokens = vec![0; 5 + length as usize];
        files.labels = vec![0; 5 + length as usize];
        files.hidden_rows = 4 + length;
        files
    };
    let cases: Vec<(Files, &str)> = vec![
        (long(u64::from(MAX_POSITIONS) + 1), "too long"),
        (
            Files {
                entries: Vec::new(),
                ..files(1)
            },
            "no sequences",
        ),
        (
            Files {
                labels: vec![0; 3],
                ..files(2)
            },
            "labels.bin",
        ),
        (
            Files {
                tokens: vec![8; 10],
                ..files(2)
            },
            "outside the vocabulary",
        ),
        (
            Files {
                hidden_rows: 7,
                ..files(2)
            },
            "past the end",
        ),
        (
            Files {
                tokens: vec![0; 9],
                labels: vec![0; 9],
                ..files(2)
            },
            "past the end",
        ),
    ];
    for (case, wanted) in cases {
        let message = Data::new(case, &settings(2)).unwrap_err().to_string();
        assert!(message.contains(wanted), "{message}");
    }
    let mut negative = files(2);
    negative.tokens[3] = -1;
    assert!(Data::new(negative, &settings(2)).is_err());
    let mut short = files(2);
    short.entries[0] = entry("short", 0, 0, 1, 0);
    assert!(Data::new(short, &settings(2)).is_err());
}

#[test]
fn a_split_with_nothing_to_train_or_nothing_to_evaluate_is_refused() {
    // One sequence is held out and leaves nothing to train on; a holdout of 1 holds out all.
    assert!(
        Data::new(files(1), &settings(50))
            .unwrap_err()
            .to_string()
            .contains("both are needed")
    );
    assert!(
        Data::new(files(4), &settings(1))
            .unwrap_err()
            .to_string()
            .contains("both are needed")
    );
    assert!(Data::new(files(2), &settings(2)).is_ok());
}

#[test]
fn the_schedule_counts_the_training_sequences_lengths_and_prompts() {
    let data = Data::new(files(3), &settings(3)).unwrap();
    assert_eq!(data.lengths().collect::<Vec<_>>(), [(5, 2), (5, 2)]);
}
