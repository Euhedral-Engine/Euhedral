use super::*;
use crate::mtp::{Config, Shape};
use crate::training::Step;

const BASE: u64 = 0x10_0000;
const HIDDEN: u32 = 64;
const DRAFT_ROWS: u32 = 300;

fn drafter(depths: u32) -> Drafter {
    let config = Config {
        shape: Shape {
            hidden: HIDDEN,
            intermediate: 96,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            rotary_dim: 16,
            theta: 1e7,
            eps: 1e-6,
        },
        depths,
        rows: 300,
        max_keys: 300,
        max_positions: 600,
    };
    let mut drafter = Drafter::new(&config, BASE).unwrap();
    drafter.initialise().unwrap();
    drafter.measure().unwrap();
    drafter
}

fn addresses(depths: u32) -> Addresses {
    let at = |index: u64| 0x4000_0000 + index * 0x100_0000;
    Addresses {
        hidden: HIDDEN,
        draft_rows: DRAFT_ROWS,
        depths,
        scale: 0.25,
        head: at(0),
        table: at(1),
        scale_offset: 4096,
        hidden_bf16: at(2),
        hidden_input: at(3),
        ids: at(4),
        labels: at(5),
        predicted: at(6),
        label_log_probabilities: at(7),
        loss: at(8),
        embedded: (0..u64::from(depths)).map(|depth| at(10 + depth)).collect(),
        head_input: at(20),
        logits: at(21),
        logits_bf16: at(22),
    }
}

fn window(count: u32, labelled: bool) -> Window {
    Window {
        a: 0,
        count,
        first_key: 0,
        labelled,
    }
}

fn kernels(work: &[Work]) -> Vec<&'static str> {
    work.iter()
        .flat_map(|piece| match piece {
            Work::Steps(steps) => steps.iter().map(Step::kernel).collect(),
            Work::Product(_) | Work::Head(_) => vec!["gemm"],
        })
        .collect()
}

fn count(work: &[Work], name: &str) -> usize {
    kernels(work).iter().filter(|kernel| **kernel == name).count()
}

fn heads(work: &[Work]) -> usize {
    work.iter().filter(|piece| matches!(piece, Work::Head(_))).count()
}

#[test]
fn an_unlabelled_window_runs_only_the_first_depths_forward() {
    let mut drafter = drafter(3);
    let work = plan(&mut drafter, &addresses(3), &window(5, false), Mode::Train).unwrap();
    assert_eq!(heads(&work), 0);
    assert_eq!(count(&work, "draft_cross_entropy"), 0);
    // The embeddings of every depth are staged, but only depth 1 is run.
    assert_eq!(count(&work, "q3_embedding_rows"), 3);
    let one = plan(&mut drafter, &addresses(3), &window(5, true), Mode::Evaluate).unwrap();
    assert!(one.len() > work.len());
}

#[test]
fn an_evaluation_window_takes_losses_and_argmaxes_but_sends_no_gradient() {
    let mut drafter = drafter(2);
    let work = plan(&mut drafter, &addresses(2), &window(5, true), Mode::Evaluate).unwrap();
    assert_eq!(count(&work, "draft_cross_entropy"), 2);
    assert_eq!(heads(&work), 2, "one logits product per depth and no gradient product");
}

#[test]
fn a_training_window_sends_the_head_gradient_back_and_runs_the_backward_passes() {
    let mut drafter = drafter(2);
    let evaluation = plan(&mut drafter, &addresses(2), &window(5, true), Mode::Evaluate).unwrap();
    let training = plan(&mut drafter, &addresses(2), &window(5, true), Mode::Train).unwrap();
    assert_eq!(heads(&training), 4, "a logits and a gradient product per depth");
    assert_eq!(count(&training, "draft_cross_entropy"), 2);
    assert!(training.len() > evaluation.len());
}

#[test]
fn the_head_works_in_chunks_of_at_most_the_head_rows() {
    let mut drafter = drafter(1);
    let count_rows = 2 * HEAD_ROWS + 1;
    let work = plan(&mut drafter, &addresses(1), &window(count_rows, true), Mode::Train).unwrap();
    assert_eq!(count(&work, "draft_cross_entropy"), 3);
    assert_eq!(heads(&work), 6);
    let mut one = drafter;
    let single = plan(&mut one, &addresses(1), &window(HEAD_ROWS, true), Mode::Train).unwrap();
    assert_eq!(count(&single, "draft_cross_entropy"), 1);
}

/// The labels, argmaxes and label log-probabilities of depth `d`'s chunk starting at row `first` lie
/// `4 * ((d - 1) * count + first)` bytes into their `[depths, count]` buffers, and its loss in the depth's own double.
#[test]
fn each_depths_head_chunk_reads_and_writes_its_own_rows_of_the_depth_major_buffers() {
    let (depths, count_rows) = (3, HEAD_ROWS + 5);
    let at = addresses(depths);
    let mut drafter = drafter(depths);
    let work = plan(&mut drafter, &at, &window(count_rows, true), Mode::Train).unwrap();
    let seen: Vec<_> = work
        .iter()
        .filter_map(|piece| match piece {
            Work::Steps(steps) => Some(steps),
            _ => None,
        })
        .flatten()
        .filter(|step| step.kernel() == "draft_cross_entropy")
        .map(|step| {
            let args = step.args();
            let at = |index| args.read::<u64>(index).unwrap();
            (at(2), at(4), at(5), at(6))
        })
        .collect();
    let mut wanted = Vec::new();
    for depth in 0..u64::from(depths) {
        for first in [0, u64::from(HEAD_ROWS)] {
            let label = 4 * (depth * u64::from(count_rows) + first);
            wanted.push((
                at.labels + label,
                at.loss + 8 * depth,
                at.predicted + label,
                at.label_log_probabilities + label,
            ));
        }
    }
    assert_eq!(seen, wanted);
}

#[test]
fn a_window_the_drafter_cannot_hold_is_refused() {
    let mut drafter = drafter(1);
    assert!(plan(&mut drafter, &addresses(1), &window(301, true), Mode::Train).is_err());
    assert!(plan(&mut drafter, &addresses(1), &window(0, true), Mode::Train).is_err());
}
