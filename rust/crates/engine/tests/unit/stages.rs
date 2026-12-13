use super::*;

#[test]
fn the_first_segment_without_a_place_is_named() {
    assert_eq!(first_unplaced([true, true]), None);
    assert_eq!(first_unplaced([true, false, false]), Some(1));
    assert_eq!(first_unplaced([false]), Some(0));
}

#[test]
fn the_position_follows_the_token_ids_padded_to_eight_bytes() {
    assert_eq!(InputRecordRef::position_offset(1), 8);
    assert_eq!(InputRecordRef::position_offset(2), 8);
    assert_eq!(InputRecordRef::position_offset(3), 16);
    assert_eq!(InputRecordRef::position_offset(512), 2048);
}

fn shape(sequence: usize, rows: usize) -> Shape {
    Shape {
        sequence: SequenceId(sequence),
        rows,
        kv_format: Some(KvFormat::Nvfp4),
        logits: LogitsUse::Device,
        selection: Some(0x1000 + sequence),
        readback: None,
    }
}

const RECORD: u64 = 4096;

#[test]
fn the_segments_of_a_batch_follow_one_another_in_row_order() {
    let (offsets, total, scored) = lay_out(&[shape(0, 5), shape(1, 8), shape(2, 3)], RECORD).unwrap();
    assert_eq!((offsets, total, scored), (vec![0, 5, 13], 16, true));
    let (offsets, total, _) = lay_out(&[shape(4, 1)], RECORD).unwrap();
    assert_eq!((offsets, total), (vec![0], 1), "one part is a single segment");
}

#[test]
fn a_batch_of_unscored_parts_scores_no_rows() {
    let unscored = |sequence, rows| Shape {
        logits: LogitsUse::None,
        selection: None,
        ..shape(sequence, rows)
    };
    assert!(!lay_out(&[unscored(0, 2), unscored(1, 2)], RECORD).unwrap().2);
}

#[test]
fn a_batch_refuses_what_cannot_be_laid_out() {
    let bf16 = Shape {
        kv_format: Some(KvFormat::Bf16),
        ..shape(1, 2)
    };
    let same_buffer = Shape {
        selection: shape(0, 2).selection,
        ..shape(1, 2)
    };
    let refusals = [
        (vec![], QuantumError::EmptyBatch),
        (vec![shape(0, 2), shape(1, 0)], QuantumError::EmptyPart { part: 1 }),
        (
            vec![shape(3, 2), shape(5, 2), shape(3, 1)],
            QuantumError::DuplicateSequence {
                sequence: SequenceId(3),
                first: 0,
                second: 2,
            },
        ),
        (
            vec![shape(0, 2), bf16],
            QuantumError::KvFormatMismatch { first: 0, other: 1 },
        ),
        (
            vec![shape(0, 2), same_buffer],
            QuantumError::SharedLogitsBuffer { first: 0, second: 1 },
        ),
    ];
    for (parts, refusal) in refusals {
        assert_eq!(lay_out(&parts, RECORD), Err(refusal));
    }
}

#[test]
fn a_batch_refuses_parts_that_score_differently() {
    let host = |sequence, rows| Shape {
        logits: LogitsUse::Host,
        selection: None,
        readback: Some(0x2000 + sequence),
        ..shape(sequence, rows)
    };
    assert_eq!(
        lay_out(&[shape(0, 2), host(1, 2)], RECORD),
        Err(QuantumError::MixedLogits { first: 0, other: 1 })
    );
    let unscored = Shape {
        logits: LogitsUse::None,
        selection: None,
        ..shape(2, 2)
    };
    assert_eq!(
        lay_out(&[host(0, 2), host(1, 2), unscored], RECORD),
        Err(QuantumError::MixedLogits { first: 0, other: 2 })
    );
    assert!(lay_out(&[host(0, 2), host(1, 2)], RECORD).is_ok());
}

#[test]
fn a_batch_refuses_rows_whose_positions_do_not_fit_the_input_record() {
    // 24 ids are 96 bytes, then three positions: 120 bytes.
    let parts = [shape(0, 8), shape(1, 8), shape(2, 8)];
    assert!(lay_out(&parts, 120).is_ok());
    assert_eq!(
        lay_out(&parts, 119),
        Err(QuantumError::InputRecord { need: 120, have: 119 })
    );
}

#[test]
fn a_cancelled_member_concludes_cancelled_and_the_others_complete() {
    let flags = [false, true, false];
    let conclusions: Vec<Outcome> = flags
        .iter()
        .map(|cancelled| conclude(&QuantumOutcome::Completed, *cancelled))
        .collect();
    assert_eq!(
        conclusions,
        vec![Outcome::Completed, Outcome::Cancelled, Outcome::Completed]
    );
}

#[test]
fn a_failed_or_killed_quantum_concludes_every_segment_alike() {
    let killed = QuantumOutcome::Killed;
    assert!(
        matches!(conclude(&killed, false), Outcome::Failed(_)),
        "a member that still wanted its rows"
    );
    assert_eq!(conclude(&killed, true), Outcome::Cancelled);
    let failed = QuantumOutcome::TimelineFailed { cause: "lost".into() };
    for cancelled in [false, true] {
        assert!(matches!(conclude(&failed, cancelled), Outcome::Failed(why) if why.contains("lost")));
    }
}

#[test]
fn a_chain_launches_its_busy_stages_in_order_and_stops_at_a_failure() {
    let stages: Vec<Arc<u32>> = (0..6).map(Arc::new).collect();
    let mut seen = Vec::new();
    for_each_busy(
        &stages,
        |stage| stage % 2 == 1,
        |stage| {
            seen.push(*stage);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen, vec![0, 2, 4], "idle stages queue nothing, the rest in order");
    let mut seen = Vec::new();
    let failed = for_each_busy(
        &stages,
        |_| false,
        |stage| {
            seen.push(*stage);
            if *stage == 2 { Err(fatal("refused")) } else { Ok(()) }
        },
    );
    assert!(matches!(failed, Err(StageError::Fatal(_))));
    assert_eq!(seen, vec![0, 1, 2], "nothing after the failing stage is launched");
}

#[test]
fn a_quantum_is_what_a_stage_graph_runs() {
    fn runs_in_a_graph<Q: Send + Sync + 'static>() {}
    runs_in_a_graph::<DenseQuantum>();
}
