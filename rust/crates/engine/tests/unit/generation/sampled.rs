use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use euhedral_core::generics::AbstractExecutor;
use euhedral_core::impls::DefaultExecutor;

use super::*;
use crate::generation::ConstraintError;
use euhedral_inference_model::sampling::SamplingConfig;
use euhedral_inference_runtime::Handoff;

/// What the frames under test posted: the first answer and how many came.
#[derive(Clone)]
struct Answers {
    first: Arc<Handoff<Sampled>>,
    count: Arc<AtomicUsize>,
}

impl Default for Answers {
    fn default() -> Answers {
        Answers {
            first: Handoff::new(),
            count: Arc::default(),
        }
    }
}

impl Answers {
    fn poster(&self) -> impl FnOnce(Sampled) + Send + 'static {
        let (first, count) = (Arc::clone(&self.first), Arc::clone(&self.count));
        move |sampled| {
            if count.fetch_add(1, Ordering::SeqCst) == 0 {
                first.send(sampled);
            }
        }
    }

    /// The answer posted, which must be the only one.
    fn only(&self) -> Sampled {
        assert_eq!(self.count.load(Ordering::SeqCst), 1, "one answer");
        self.first.take().unwrap()
    }
}

struct Bytes(Vec<u8>);

impl Row for Bytes {
    fn bytes(&self) -> Option<&[u8]> {
        Some(&self.0)
    }
}

struct Panics;

impl Row for Panics {
    fn bytes(&self) -> Option<&[u8]> {
        panic!("a row that cannot be read")
    }
}

fn bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn sampler(vocabulary: usize, top_k: u32) -> Box<TokenSampler> {
    let config = SamplingConfig::new(1.0, top_k, 1.0, 7, false).unwrap();
    Box::new(TokenSampler::new(config, vocabulary).unwrap())
}

fn run(frame: Task) {
    DefaultExecutor::new().run(frame.into_box());
}

#[test]
fn a_frame_selects_the_row_and_hands_the_sampler_back() {
    let answers = Answers::default();
    let row = Bytes(bf16(&[0.5, 3.0, -1.0, 2.0]));
    let frame = sample_frame(0, 4, 9, sampler(4, 1), None, row, answers.poster());
    run(frame);
    let sampled = answers.only();
    assert_eq!(sampled.step, 4);
    let (token, sampler) = sampled.result.as_ref().unwrap();
    assert_eq!(*token, 1, "the highest logit under top-k 1");
    assert_eq!(sampler.vocabulary(), 4);
}

#[test]
fn a_row_of_the_wrong_width_is_an_error() {
    let answers = Answers::default();
    let frame = sample_frame(0, 0, 0, sampler(4, 1), None, Bytes(bf16(&[1.0, 2.0])), answers.poster());
    run(frame);
    let sampled = answers.only();
    assert!(sampled.result.is_err());
}

#[test]
fn a_frame_dropped_before_it_ran_still_answers_once_with_an_error() {
    let answers = Answers::default();
    let frame = sample_frame(0, 2, 0, sampler(4, 1), None, Bytes(bf16(&[1.0; 4])), answers.poster());
    drop(frame);
    let sampled = answers.only();
    assert_eq!(sampled.step, 2);
    assert!(sampled.result.is_err());
}

#[test]
fn a_selection_that_panics_answers_with_an_error() {
    let answers = Answers::default();
    let frame = sample_frame(0, 1, 0, sampler(4, 1), None, Panics, answers.poster());
    run(frame);
    let sampled = answers.only();
    assert_eq!(
        sampled.result.as_ref().err().map(String::as_str),
        Some("the sampler panicked")
    );
}

#[test]
fn only_the_awaited_steps_are_taken_and_a_stale_one_is_ignored() {
    let mut pending = Pending::default();
    assert!(!pending.waiting());
    pending.begin(10, 3);
    assert!(pending.waiting());
    assert_eq!(pending.take(9), None, "a step before the quantum's");
    assert_eq!(pending.take(13), None, "a step after the quantum's");
    assert_eq!(pending.take(u64::MAX), None);
    assert!(pending.waiting(), "a stale answer leaves the wait");
    assert_eq!(pending.take(12), Some(2), "answers come in any order");
    assert_eq!(pending.take(12), None, "an answer comes once");
    assert_eq!(pending.take(10), Some(0));
    assert!(pending.waiting());
    assert_eq!(pending.take(11), Some(1));
    assert!(!pending.waiting());
    pending.begin(13, 1);
    assert_eq!(pending.take(12), None, "the answer of an earlier quantum is stale");
    assert_eq!(pending.take(13), Some(0));
}

#[test]
fn an_answer_of_an_earlier_request_does_not_match_the_next_requests_selection() {
    // Two requests of one owner number their selections from one counter: the second's first selection is not
    // the first's.
    let mut earlier = Pending::default();
    earlier.begin(0, 1);
    let mut next = Pending::default();
    next.begin(1, 4);
    assert_eq!(next.take(0), None, "the late answer is stale");
    assert_eq!(next.take(1), Some(0));
}

/// A sampled request's rows: `count` samplers of top-k 1, which pick the largest logit of a row.
fn rows(count: usize) -> SampledRows {
    SampledRows::new((0..count).map(|_| *sampler(4, 1)).collect())
}

/// The answer of the frame of `row`, which selected `token`.
fn answered(step: u64, token: u32) -> Sampled {
    Sampled {
        step,
        result: Ok((token, sampler(4, 1))),
        constraint: None,
    }
}

#[test]
fn the_join_gives_the_tokens_of_the_rows_whatever_the_order_of_the_answers() {
    let mut join = rows(3);
    join.begin(20, 3).unwrap();
    assert_eq!(join.answer(answered(22, 7)), Answered::Waiting);
    assert!(join.waiting());
    assert_eq!(join.answer(answered(20, 5)), Answered::Waiting);
    assert_eq!(join.answer(answered(21, 6)), Answered::Joined);
    assert!(!join.waiting());
    assert_eq!(join.failure(), None);
    assert_eq!(join.tokens(), [5, 6, 7]);
    // Every sampler came back: the next quantum selects again.
    join.begin(23, 3).unwrap();
    assert!((0..3).all(|row| join.sampler(row).is_some()));
}

#[test]
fn a_missing_answer_keeps_the_join_waiting() {
    let mut join = rows(2);
    join.begin(0, 2).unwrap();
    assert_eq!(join.answer(answered(1, 3)), Answered::Waiting);
    assert!(join.waiting(), "the row that never answered is awaited");
}

#[test]
fn an_error_in_one_row_is_kept_until_the_join_and_names_the_failure() {
    let mut join = rows(3);
    join.begin(5, 3).unwrap();
    assert!(
        (0..3).all(|row| join.sampler(row).is_some()),
        "the frames take the samplers"
    );
    let failed = Sampled {
        step: 6,
        result: Err("no token".to_string()),
        constraint: None,
    };
    assert_eq!(join.answer(failed), Answered::Waiting);
    assert_eq!(join.failure(), Some("no token"), "known as soon as it arrives");
    assert_eq!(join.answer(answered(5, 1)), Answered::Waiting);
    assert_eq!(join.answer(answered(7, 2)), Answered::Joined);
    assert_eq!(join.failure(), Some("no token"), "and still known at the join");
    // The next quantum starts clean; the lost sampler leaves it short.
    assert!(join.begin(8, 3).is_err(), "the failed row's sampler did not come back");
    assert!(join.begin(8, 1).is_ok());
    assert_eq!(join.failure(), None);
}

#[test]
fn rows_never_published_are_no_longer_awaited() {
    let mut join = rows(3);
    join.begin(5, 3).unwrap();
    assert!(
        join.abandon_from(2, "no sampler".to_string()),
        "two published rows answer"
    );
    assert_eq!(join.answer(answered(5, 1)), Answered::Waiting);
    assert_eq!(join.answer(answered(6, 2)), Answered::Joined);
    assert_eq!(join.failure(), Some("no sampler"));
    join.begin(8, 3).unwrap();
    assert!(
        !join.abandon_from(0, "none".to_string()),
        "nothing was published: nothing answers"
    );
}

#[test]
fn a_stale_step_changes_nothing_in_the_join() {
    let mut join = rows(2);
    join.begin(10, 2).unwrap();
    assert_eq!(join.answer(answered(9, 3)), Answered::Stale);
    assert_eq!(join.answer(answered(12, 3)), Answered::Stale);
    assert_eq!(join.answer(answered(10, 1)), Answered::Waiting);
    assert_eq!(join.answer(answered(10, 2)), Answered::Stale, "a row answers once");
    assert!(join.waiting());
    assert_eq!(join.answer(answered(11, 2)), Answered::Joined);
    assert_eq!(join.tokens(), [1, 2]);
}

#[test]
fn the_join_refuses_more_rows_than_it_has_samplers() {
    let mut join = rows(2);
    assert!(join.begin(0, 3).is_err());
    assert!(join.begin(0, 0).is_err());
    assert!(!join.waiting(), "a refused quantum waits for nothing");
}

#[test]
fn frames_of_one_quantum_select_each_its_row_at_its_position_and_the_last_to_finish_frees_the_lease() {
    // Two rows of one readback; the lease is held by the frames only.
    let shared = Arc::new(Bytes2(vec![bf16(&[0.0, 9.0, 1.0, 2.0]), bf16(&[9.0, 0.0, 1.0, 2.0])]));
    let answers = Answers::default();
    let first = sample_frame(
        0,
        0,
        5,
        sampler(4, 1),
        None,
        Indexed(Arc::clone(&shared), 0),
        answers.poster(),
    );
    let second = sample_frame(
        0,
        1,
        6,
        sampler(4, 1),
        None,
        Indexed(Arc::clone(&shared), 1),
        answers.poster(),
    );
    assert_eq!(Arc::strong_count(&shared), 3);
    // The second frame runs first.
    run(second);
    assert_eq!(
        Arc::strong_count(&shared),
        2,
        "a frame lets go of its share before it answers"
    );
    run(first);
    assert_eq!(Arc::strong_count(&shared), 1);
    assert_eq!(answers.count.load(Ordering::SeqCst), 2);
}

/// What a fake constraint does.
#[derive(Clone, Copy, PartialEq)]
enum Fault {
    None,
    RefusesTokens,
    PanicsOnAllows,
    PanicsOnAccept,
    ErrorsOnPrepare,
    PanicsOnPrepare,
}

/// A constraint that allows the ids of `allowed`, and counts its calls.
struct Fake {
    allowed: Vec<u32>,
    fault: Fault,
    accepted: Arc<AtomicUsize>,
    last: Arc<AtomicU32>,
    prepared: Arc<AtomicUsize>,
}

/// What a fake constraint did, which the test reads once the frames ran.
#[derive(Default)]
struct Watch {
    accepted: Arc<AtomicUsize>,
    last: Arc<AtomicU32>,
    prepared: Arc<AtomicUsize>,
}

impl Fake {
    fn new(allowed: &[u32], fault: Fault) -> (Fake, Watch) {
        let watch = Watch::default();
        let fake = Fake {
            allowed: allowed.to_vec(),
            fault,
            accepted: Arc::clone(&watch.accepted),
            last: Arc::clone(&watch.last),
            prepared: Arc::clone(&watch.prepared),
        };
        (fake, watch)
    }
}

impl TokenFilter for Fake {
    fn allows(&self, id: u32) -> bool {
        if self.fault == Fault::PanicsOnAllows {
            panic!("a constraint that cannot answer");
        }
        self.allowed.contains(&id)
    }
}

impl TokenConstraint for Fake {
    fn prepare(&mut self) -> Result<(), ConstraintError> {
        self.prepared.fetch_add(1, Ordering::SeqCst);
        match self.fault {
            Fault::ErrorsOnPrepare => Err(ConstraintError::new("no mask")),
            Fault::PanicsOnPrepare => panic!("a constraint that cannot prepare"),
            _ => Ok(()),
        }
    }

    fn accept(&mut self, id: u32) -> Result<(), ConstraintError> {
        match self.fault {
            Fault::RefusesTokens => return Err(ConstraintError::new("refused")),
            Fault::PanicsOnAccept => panic!("a constraint that cannot accept"),
            _ => {}
        }
        self.accepted.fetch_add(1, Ordering::SeqCst);
        self.last.store(id, Ordering::SeqCst);
        Ok(())
    }
}

fn greedy_sampler(vocabulary: usize) -> Box<TokenSampler> {
    Box::new(TokenSampler::new(SamplingConfig::greedy(0), vocabulary).unwrap())
}

#[test]
fn a_greedy_constrained_frame_takes_the_best_allowed_token_and_hands_the_constraint_back_having_accepted_it() {
    // The row's best token (1) is not allowed: the frame takes the best of the one the constraint allows.
    let (fake, watch) = Fake::new(&[3], Fault::None);
    let answers = Answers::default();
    let row = Bytes(bf16(&[0.5, 3.0, -1.0, 2.0]));
    let frame = sample_frame(
        0,
        0,
        4,
        greedy_sampler(4),
        Some(Guarded::new(Box::new(fake))),
        row,
        answers.poster(),
    );
    run(frame);
    let sampled = answers.only();
    assert_eq!(sampled.result.as_ref().unwrap().0, 3);
    assert!(sampled.constraint.is_some(), "the constraint comes back");
    assert_eq!(watch.accepted.load(Ordering::SeqCst), 1, "accepted once");
    assert_eq!(watch.last.load(Ordering::SeqCst), 3, "the token that was selected");
}

#[test]
fn a_constraint_that_allows_one_token_a_step_is_followed_step_by_step() {
    let mut constraint: Option<Guarded> = Some(Guarded::new(Box::new(Fake::new(&[2], Fault::None).0)));
    let mut sampler = greedy_sampler(4);
    for step in 0..3u64 {
        let answers = Answers::default();
        let frame = sample_frame(
            0,
            step,
            step,
            sampler,
            constraint.take(),
            Bytes(bf16(&[9.0, 8.0, -5.0, 7.0])),
            answers.poster(),
        );
        run(frame);
        let sampled = answers.only();
        let (token, back) = sampled.result.unwrap();
        assert_eq!(token, 2, "the only allowed token, however low its logit");
        sampler = back;
        constraint = sampled.constraint;
        assert!(constraint.is_some());
    }
}

#[test]
fn a_constraint_with_nothing_allowed_ends_the_selection_with_an_error() {
    let answers = Answers::default();
    let (fake, watch) = Fake::new(&[], Fault::None);
    let frame = sample_frame(
        0,
        0,
        0,
        greedy_sampler(4),
        Some(Guarded::new(Box::new(fake))),
        Bytes(bf16(&[1.0, 2.0, 3.0, 4.0])),
        answers.poster(),
    );
    run(frame);
    let sampled = answers.only();
    assert!(sampled.result.is_err());
    assert!(sampled.constraint.is_none());
    assert_eq!(watch.accepted.load(Ordering::SeqCst), 0);
}

#[test]
fn a_constraint_that_refuses_the_token_ends_the_selection_once_with_an_error() {
    let answers = Answers::default();
    let (fake, _) = Fake::new(&[1], Fault::RefusesTokens);
    let frame = sample_frame(
        0,
        0,
        0,
        greedy_sampler(4),
        Some(Guarded::new(Box::new(fake))),
        Bytes(bf16(&[1.0, 2.0, 3.0, 4.0])),
        answers.poster(),
    );
    run(frame);
    let sampled = answers.only();
    let why = sampled.result.err().unwrap();
    assert!(why.contains("refused"), "{why}");
    assert!(sampled.constraint.is_none());
}

#[test]
fn a_constraint_that_panics_answers_once_with_an_error_and_the_frame_does_not_hang() {
    for fault in [Fault::PanicsOnAllows, Fault::PanicsOnAccept] {
        let answers = Answers::default();
        let (fake, _) = Fake::new(&[1], fault);
        let frame = sample_frame(
            0,
            0,
            0,
            greedy_sampler(4),
            Some(Guarded::new(Box::new(fake))),
            Bytes(bf16(&[1.0, 2.0, 3.0, 4.0])),
            answers.poster(),
        );
        // The frame runs to its end on this thread: a panic that escaped would fail the test here, one that
        // swallowed the answer would fail the count.
        run(frame);
        let sampled = answers.only();
        assert!(sampled.result.is_err());
        assert!(sampled.constraint.is_none());
    }
}

#[test]
fn a_selection_frame_with_a_constraint_dropped_before_it_ran_answers_once() {
    let answers = Answers::default();
    let (fake, _) = Fake::new(&[1], Fault::None);
    let frame = sample_frame(
        0,
        3,
        0,
        greedy_sampler(4),
        Some(Guarded::new(Box::new(fake))),
        Bytes(bf16(&[1.0; 4])),
        answers.poster(),
    );
    drop(frame);
    let sampled = answers.only();
    assert_eq!(sampled.step, 3);
    assert!(sampled.result.is_err() && sampled.constraint.is_none());
}

/// What a preparation frame posted.
#[derive(Clone)]
struct Prepares {
    first: Arc<Handoff<Prepared>>,
    count: Arc<AtomicUsize>,
}

impl Default for Prepares {
    fn default() -> Prepares {
        Prepares {
            first: Handoff::new(),
            count: Arc::default(),
        }
    }
}

impl Prepares {
    fn poster(&self) -> impl FnOnce(Prepared) + Send + 'static {
        let (first, count) = (Arc::clone(&self.first), Arc::clone(&self.count));
        move |prepared| {
            if count.fetch_add(1, Ordering::SeqCst) == 0 {
                first.send(prepared);
            }
        }
    }

    fn only(&self) -> Prepared {
        assert_eq!(self.count.load(Ordering::SeqCst), 1, "one answer");
        self.first.take().unwrap()
    }
}

#[test]
fn a_preparation_frame_prepares_once_and_hands_the_constraint_back() {
    let (fake, watch) = Fake::new(&[1], Fault::None);
    let posts = Prepares::default();
    let frame = prepare_frame(0, 7, Guarded::new(Box::new(fake)), posts.poster());
    run(frame);
    let answer = posts.only();
    assert_eq!(answer.step, 7);
    assert!(answer.result.is_ok());
    assert_eq!(watch.prepared.load(Ordering::SeqCst), 1);
}

#[test]
fn a_preparation_that_fails_panics_or_is_dropped_answers_once_with_an_error() {
    for fault in [Fault::ErrorsOnPrepare, Fault::PanicsOnPrepare] {
        let (fake, _) = Fake::new(&[1], fault);
        let posts = Prepares::default();
        let frame = prepare_frame(0, 1, Guarded::new(Box::new(fake)), posts.poster());
        run(frame);
        assert!(posts.only().result.is_err());
    }
    let (fake, watch) = Fake::new(&[1], Fault::None);
    let posts = Prepares::default();
    drop(prepare_frame(0, 2, Guarded::new(Box::new(fake)), posts.poster()));
    let answer = posts.only();
    assert_eq!(answer.step, 2);
    assert!(answer.result.is_err());
    assert_eq!(watch.prepared.load(Ordering::SeqCst), 0, "it never ran");
}

/// A constraint whose `Drop` panics, as caller code may.
struct Bomb;

impl TokenFilter for Bomb {
    fn allows(&self, _id: u32) -> bool {
        true
    }
}

impl TokenConstraint for Bomb {
    fn accept(&mut self, _id: u32) -> Result<(), ConstraintError> {
        Ok(())
    }
}

impl Drop for Bomb {
    fn drop(&mut self) {
        panic!("a constraint that cannot be dropped");
    }
}

#[test]
fn a_constraint_whose_drop_panics_is_let_go_of_without_unwinding() {
    drop(Guarded::new(Box::new(Bomb)));
    let mut constraint = Some(Guarded::new(Box::new(Bomb)));
    assert!(constraint.take().is_some());
    drop(constraint);
    let posts = Prepares::default();
    drop(prepare_frame(0, 3, Guarded::new(Box::new(Bomb)), posts.poster()));
    assert!(posts.only().result.is_err());
}

struct Bytes2(Vec<Vec<u8>>);

struct Indexed(Arc<Bytes2>, usize);

impl Row for Indexed {
    fn bytes(&self) -> Option<&[u8]> {
        self.0.0.get(self.1).map(Vec::as_slice)
    }
}

#[test]
fn reversed_sample_frames_complete_the_join_in_row_order() {
    let vocabulary = 4;
    let mut rows = SampledRows::new(vec![*greedy_sampler(vocabulary), *greedy_sampler(vocabulary)]);
    rows.begin(11, 2).unwrap();
    let first_answer = Answers::default();
    let second_answer = Answers::default();
    let first = sample_frame(
        0,
        11,
        4,
        rows.sampler(0).unwrap(),
        None,
        Bytes(bf16(&[0.5, 3.0, -1.0, 2.0])),
        first_answer.poster(),
    );
    let second = sample_frame(
        0,
        12,
        5,
        rows.sampler(1).unwrap(),
        None,
        Bytes(bf16(&[0.5, 1.0, -1.0, 3.0])),
        second_answer.poster(),
    );
    run(second);
    assert_eq!(rows.answer(second_answer.only()), Answered::Waiting);
    assert!(rows.waiting());
    run(first);
    assert_eq!(rows.answer(first_answer.only()), Answered::Joined);
    assert_eq!(rows.tokens(), &[1, 3]);
}
