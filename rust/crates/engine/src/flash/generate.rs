//! The owner of a Flash-Next sequence's generation: it cuts the prompt into chunks, starts one quantum at a time
//! through a [`Stepper`], and on each retirement commits the quantum's rows (a cancelled request's are dropped
//! instead), selects the next token (on the device for a greedy request without a constraint, on the host otherwise,
//! through [`TokenSampler`] and [`TokenConstraint`] as the dense path does) and reports it to the listener.
//!
//! Role: the owner is the only holder of the request. It runs inside a [`Mailbox`](crate::generation::Mailbox): the
//! retirement of a quantum is posted as a [`Message`] and the owner's turn takes it in. Call sequence:
//! [`FlashOwner::begin`] admits a request and starts its first quantum; each [`Message::Retired`] commits that quantum
//! (or discards it, when the request was cancelled) and starts the next until the request ends, when its outcome waits
//! in [`Turn::take_finished`] to be told once the claim is free.
//!
//! One quantum is in flight at a time: the next chunk, and the token the decode feeds, depend on the one before it.
//! Each chunk of a prompt is its own quantum, started at the
//! retirement of the one before.

use std::collections::VecDeque;
use std::fmt::{self, Debug, Formatter};
use std::sync::Arc;
use std::time::Instant;

use euhedral_data_structures::queues::{Consumer, Single};

use super::chunks::{PromptChunk, prompt_chunks};
use crate::generation::{
    AdmissionError, CancelHandle, FinishReason, GenerationListener, GenerationOutcome, GenerationRequest, QuantumEvent,
    Speculation, TokenConstraint, Turn,
};
use crate::stages::QuantumKind;
use euhedral_inference_model::sampling::{TokenFilter, TokenSampler};
use euhedral_inference_runtime::Handoff;

use std::panic::{AssertUnwindSafe, catch_unwind};

/// How the head's row of a quantum reaches the owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    /// The quantum scores no row (a prompt chunk that is not the last).
    None,
    /// The argmax runs on the device; the owner reads the key ([`Stepper::selected`]).
    Device,
    /// The row is copied to the host; the owner selects from it ([`Stepper::row`]).
    Host,
}

/// What one quantum is: the rows it feeds and how its last row is read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub tokens: Vec<u32>,
    pub score: Score,
    pub prefill: bool,
    /// The first quantum of a request: the sequence returns to position 0 before it.
    pub fresh: bool,
}

/// The owner must discard when a quantum refuses to start, including a cancelled prepared input.
#[derive(Debug)]
pub enum StartError {
    Refused(String),
    Cancelled,
}

impl From<String> for StartError {
    fn from(reason: String) -> Self {
        Self::Refused(reason)
    }
}

/// The device side of one sequence, as the owner uses it.
pub trait Stepper: Send + 'static {
    /// Starts the quantum of `step` at the sequence's position, for the request `cancel` ends: once it is cancelled
    /// the quantum's experts are neither fetched nor run, so its rows are not valid. Its retirement is posted as
    /// [`Message::Retired`] (also when it failed); a refusal here means nothing was started and nothing will be posted.
    fn begin(&mut self, step: &Step, cancel: &CancelHandle) -> Result<(), String>;
    /// Starts a quantum with the uncommitted next prompt slice, if any.
    fn begin_prefill_chain(
        &mut self,
        step: &Step,
        cancel: &CancelHandle,
        _next: Option<(u32, &[u32])>,
    ) -> Result<(), StartError> {
        self.begin(step, cancel).map_err(StartError::Refused)
    }
    #[doc(hidden)]
    fn submit(
        &mut self,
        step: &Step,
        cancel: &CancelHandle,
        next: Option<(u32, &[u32])>,
        submission: &mut Submission,
    ) -> Result<(), StartError> {
        self.begin_prefill_chain(step, cancel, next)?;
        submission.retirement = Some(None);
        Ok(())
    }
    /// The token the retired quantum's argmax chose; `None` when no logit could be selected.
    fn selected(&self) -> Option<u32>;
    /// The BF16 bytes of the retired quantum's logits row.
    fn row(&self) -> Option<&[u8]>;
    /// Publishes the retired quantum's rows, with the n-gram context after them.
    fn commit(&mut self, next_context: &[i32]) -> Result<(), String>;
    /// Drops what a failed or cancelled quantum reserved.
    fn discard(&mut self);
    /// Attempts the first-chunk checkpoint for a server-authorized request.
    #[doc(hidden)]
    fn checkpoint(&mut self, _scope: &Arc<()>, _prompt: &[u32], _restore: bool) -> Result<Option<u64>, String> {
        Ok(None)
    }

    /// Retires a matched copy. Returns the number of restored rows published to the sequence.
    #[doc(hidden)]
    fn settle_checkpoint(&mut self, _event: CheckpointRetired, _publish: bool) -> Result<u32, String> {
        Ok(0)
    }

    /// Releases request-local input work after the final owner turn.
    fn finish_request(&mut self) {}
    /// Proves outstanding external submissions have stopped before shutdown releases their memory.
    fn drain_external_at_shutdown(&mut self) -> bool {
        true
    }
}

/// What the owner is told about a quantum.
#[derive(Debug)]
pub struct Retired {
    /// The context after the quantum's rows, or why the quantum failed.
    pub result: Result<Box<[i32]>, String>,
    pub at: Instant,
}

#[doc(hidden)]
#[derive(Debug, Default)]
pub struct Submission {
    retirement: Option<Option<u64>>,
}

impl Submission {
    /// Once the driver enters graph admission, only refusal or retirement proves it owns no work.
    pub(super) fn expect_retirement(&mut self, id: u64) {
        self.retirement = Some(Some(id));
    }

    pub(super) fn refused(&mut self) {
        self.retirement = None;
    }
}

#[derive(Debug)]
pub(super) enum TaggedRetirement {
    Quantum(u64, Retired),
    Checkpoint(CheckpointRetired),
}

#[doc(hidden)]
#[derive(Debug)]
pub struct CheckpointRetired {
    pub(super) id: u64,
    pub(super) confirmed: bool,
    pub(super) result: Result<(), String>,
}

/// What is posted to the owner.
#[derive(Debug)]
pub enum Message {
    Retired(Retired),
}

/// What the owner was built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub vocabulary: usize,
    /// The positions the sequence holds.
    pub capacity: u32,
    /// The rows of a prompt chunk.
    pub chunk: u32,
}

/// A request that was refused, with whom to tell.
pub struct Rejected {
    pub error: AdmissionError,
    listener: Box<dyn GenerationListener>,
}

impl Rejected {
    pub(crate) fn new(error: AdmissionError, listener: Box<dyn GenerationListener>) -> Self {
        Self { error, listener }
    }

    pub(crate) fn into_finished(self) -> Finished {
        let reason = FinishReason::Failed(format!("the request was refused: {}", self.error));
        Finished::Outcome(self.listener, outcome(reason, 0, 0, Instant::now()))
    }
}

/// How a request ended, to be told once the sequence can take another.
pub enum Finished {
    Outcome(Box<dyn GenerationListener>, GenerationOutcome),
    /// The marker a shutdown waits for.
    Idle(Arc<Handoff<()>>),
}

fn outcome(reason: FinishReason, prompt_tokens: usize, generated: usize, began: Instant) -> GenerationOutcome {
    GenerationOutcome {
        reason,
        prompt_tokens,
        generated,
        elapsed: began.elapsed(),
        cached_prompt_tokens: 0,
    }
}

/// The quantum in flight.
struct Flight {
    id: Option<u64>,
    rows: u32,
    start: u32,
    score: Score,
    /// Whether it is the prompt's last chunk.
    last_chunk: bool,
    prefill: bool,
    admitted: Instant,
}

/// One request's state.
struct Run {
    prompt_tokens: usize,
    chunks: Vec<PromptChunk>,
    prompt: Vec<u32>,
    /// The chunks committed.
    done: usize,
    wanted: u32,
    stop_tokens: Vec<u32>,
    sampler: TokenSampler,
    constraint: Option<Box<dyn TokenConstraint>>,
    listener: Box<dyn GenerationListener>,
    cancel: CancelHandle,
    began: Instant,
    generated: u32,
    scope: Option<Arc<()>>,
    copy: Option<u64>,
    cached_prompt_tokens: u32,
    /// The positions committed.
    position: u32,
    /// The token the next decode feeds.
    pending: Option<u32>,
    flight: Option<Flight>,
    stopping: Option<FinishReason>,
}

impl Run {
    fn stop_reason(&mut self) -> Option<FinishReason> {
        self.stopping
            .take()
            .or_else(|| self.cancel.is_cancelled().then_some(FinishReason::Cancelled))
    }

    fn stop(&mut self, reason: FinishReason) {
        self.stopping.get_or_insert(reason);
        self.cancel.cancel();
    }

    fn host_selects(&self) -> bool {
        !self.sampler.is_greedy() || self.constraint.is_some()
    }
}

/// The owner of one Flash-Next sequence.
pub struct FlashOwner<S: Stepper> {
    stepper: S,
    inbox: Consumer<Message, Single>,
    retirements: Option<Consumer<TaggedRetirement, Single>>,
    turn_message: Option<Retired>,
    turn_retirement: Option<TaggedRetirement>,
    limits: Limits,
    run: Option<Run>,
    finished: VecDeque<Finished>,
    /// The shutdown waiting for the sequence to be idle.
    watch: Option<Arc<Handoff<()>>>,
}

impl<S: Stepper> FlashOwner<S> {
    pub(super) fn drain_external_at_shutdown(&mut self) -> bool {
        self.stepper.drain_external_at_shutdown()
    }

    pub fn new(stepper: S, inbox: Consumer<Message, Single>, limits: Limits) -> Self {
        Self {
            stepper,
            inbox,
            retirements: None,
            turn_message: None,
            turn_retirement: None,
            limits,
            run: None,
            finished: VecDeque::new(),
            watch: None,
        }
    }

    pub(super) fn with_retirements(mut self, retirements: Consumer<TaggedRetirement, Single>) -> Self {
        self.retirements = Some(retirements);
        self
    }

    /// Admits `request` and starts its first quantum. Refuses it, with the listener to tell, when a request runs, the
    /// prompt is empty, too long or outside the vocabulary, the request speculates (no drafter is loaded) or the
    /// sampler cannot be made.
    pub fn begin(&mut self, request: GenerationRequest, cancel: CancelHandle) -> Result<(), Rejected> {
        self.begin_scoped(request, cancel, None)
    }

    pub(super) fn begin_scoped(
        &mut self,
        request: GenerationRequest,
        cancel: CancelHandle,
        scope: Option<Arc<()>>,
    ) -> Result<(), Rejected> {
        let GenerationRequest {
            prompt,
            max_tokens,
            stop_tokens,
            speculation,
            sampling,
            constraint,
            listener,
        } = request;
        let refuse = |error, listener| Err(Rejected { error, listener });
        if self.run.is_some() {
            return refuse(AdmissionError::Busy, listener);
        }
        if prompt.is_empty() {
            return refuse(AdmissionError::EmptyPrompt, listener);
        }
        if let Some((index, id)) = prompt
            .iter()
            .enumerate()
            .find(|(_, id)| **id as usize >= self.limits.vocabulary)
        {
            let error = AdmissionError::TokenOutsideVocabulary {
                id: *id,
                index,
                vocabulary: self.limits.vocabulary,
            };
            return refuse(error, listener);
        }
        if prompt.len() > self.limits.capacity as usize {
            let error = AdmissionError::PromptTooLong {
                tokens: prompt.len(),
                capacity: self.limits.capacity as usize,
            };
            return refuse(error, listener);
        }
        if speculation == Speculation::Artifact {
            return refuse(AdmissionError::SpeculationUnavailable, listener);
        }
        let sampler = match TokenSampler::new(sampling, self.limits.vocabulary) {
            Ok(sampler) => sampler,
            Err(error) => return refuse(AdmissionError::Engine(error.to_string()), listener),
        };
        let chunks = match prompt_chunks(prompt.len(), self.limits.chunk as usize) {
            Ok(chunks) => chunks,
            Err(error) => return refuse(AdmissionError::Engine(error.to_string()), listener),
        };
        self.run = Some(Run {
            prompt_tokens: prompt.len(),
            chunks,
            prompt,
            done: 0,
            wanted: max_tokens,
            stop_tokens,
            sampler,
            constraint,
            listener,
            cancel,
            began: Instant::now(),
            generated: 0,
            scope,
            copy: None,
            cached_prompt_tokens: 0,
            position: 0,
            pending: None,
            flight: None,
            stopping: None,
        });
        if self.start_checkpoint(true) {
            return Ok(());
        }
        self.advance();
        Ok(())
    }

    fn start_checkpoint(&mut self, restore: bool) -> bool {
        let Some(run) = self.run.as_mut() else { return false };
        let Some(scope) = run.scope.as_ref() else { return false };
        let Some(chunk) = run.chunks.first().filter(|chunk| !chunk.scores) else {
            return false;
        };
        if run.cancel.is_cancelled() {
            return false;
        }
        match self.stepper.checkpoint(scope, &run.prompt[..chunk.rows], restore) {
            Ok(copy) => {
                run.copy = copy;
                copy.is_some()
            }
            Err(error) => {
                self.fail(error);
                true
            }
        }
    }

    fn checkpoint_retired(&mut self, event: CheckpointRetired) {
        let Some(run) = self.run.as_mut() else { return };
        if run.copy != Some(event.id) {
            return;
        }
        run.copy = None;
        let stopping = run.stop_reason();
        let result = self.stepper.settle_checkpoint(event, stopping.is_none());
        if let Some(reason) = stopping {
            return self.end(reason);
        }
        match result {
            Ok(0) => {}
            Ok(restored) if run.chunks.first().is_some_and(|chunk| chunk.rows == restored as usize) => {
                run.cached_prompt_tokens = restored;
                run.position = restored;
                run.done = 1;
            }
            Ok(restored) => self.fail(format!("Flash prompt checkpoint ended at an unexpected row {restored}")),
            Err(error) => self.fail(error),
        }
    }

    /// Tells the audience of a request that was refused after it was posted.
    pub fn reject(&mut self, rejected: Rejected) {
        self.finished.push_back(rejected.into_finished());
    }

    /// Starts the next quantum of the request, or ends it.
    fn advance(&mut self) {
        let Some(run) = self.run.as_mut() else { return };
        if run.flight.is_some() || run.copy.is_some() {
            return;
        }
        if let Some(reason) = run.stop_reason() {
            return self.end(reason);
        }
        let host = run.host_selects();
        let fresh = run.done == 0 && run.position == 0;
        let (tokens, start, last_chunk, prefill, score) = match run.chunks.get(run.done) {
            Some(chunk) => {
                let scored = chunk.scores && run.wanted > 0;
                let score = match (scored, host) {
                    (false, _) => Score::None,
                    (true, true) => Score::Host,
                    (true, false) => Score::Device,
                };
                (
                    run.prompt[chunk.start..chunk.start + chunk.rows].to_vec(),
                    chunk.start as u32,
                    chunk.scores,
                    true,
                    score,
                )
            }
            None => {
                let Some(token) = run.pending else {
                    return self.fail("a decode with no token to feed".to_owned());
                };
                if run.position >= self.limits.capacity {
                    return self.end(FinishReason::ContextFull);
                }
                (
                    vec![token],
                    run.position,
                    false,
                    false,
                    if host { Score::Host } else { Score::Device },
                )
            }
        };
        if score == Score::Host
            && let Some(constraint) = run.constraint.as_mut()
            && let Err(error) = constraint.prepare()
        {
            return self.fail(format!("the constraint could not prepare the next selection: {error}"));
        }
        let rows = tokens.len() as u32;
        let step = Step {
            tokens,
            score,
            fresh,
            prefill,
        };
        let mut flight = Flight {
            id: None,
            rows,
            start,
            score,
            last_chunk,
            prefill,
            admitted: Instant::now(),
        };
        let next = prefill
            .then(|| run.chunks.get(run.done + 1))
            .flatten()
            .map(|next| (next.start as u32, &run.prompt[next.start..next.start + next.rows]));
        let mut submission = Submission::default();
        let result = catch_unwind(AssertUnwindSafe(|| {
            self.stepper.submit(&step, &run.cancel, next, &mut submission)
        }));
        if let Some(id) = submission.retirement {
            flight.id = id;
            run.flight = Some(flight);
        }
        let error = match result {
            Ok(Ok(())) => return,
            Ok(Err(error)) => error,
            Err(_) => StartError::Refused("Flash quantum submission panicked".into()),
        };
        if run.flight.is_some() {
            let reason = match error {
                StartError::Refused(why) => FinishReason::Failed(why),
                StartError::Cancelled => FinishReason::Cancelled,
            };
            run.stop(reason);
        } else {
            match error {
                StartError::Refused(why) => self.fail(why),
                StartError::Cancelled => {
                    self.stepper.discard();
                    self.end(FinishReason::Cancelled);
                }
            }
        }
    }

    /// A quantum retired.
    pub(super) fn retired(&mut self, id: Option<u64>, retired: Retired) {
        let Some(run) = self.run.as_mut() else { return };
        let Some(flight) = run.flight.take_if(|flight| flight.id == id) else {
            return;
        };
        if let Some(reason) = run.stop_reason() {
            self.stepper.discard();
            return self.end(reason);
        }
        let next_context = match retired.result {
            Ok(context) => context,
            Err(why) => return self.fail(why),
        };
        if let Err(why) = self.stepper.commit(&next_context) {
            return self.fail(format!("the quantum's rows were not committed: {why}"));
        }
        run.position += flight.rows;
        if flight.prefill {
            run.done += 1;
        }
        run.listener.quantum(QuantumEvent {
            kind: if flight.prefill {
                QuantumKind::Prefill
            } else {
                QuantumKind::Decode
            },
            rows: flight.rows as usize,
            start_position: u64::from(flight.start),
            admitted: flight.admitted,
            retired: retired.at,
            replayed: false,
            recorded: false,
        });
        if flight.score == Score::None {
            if flight.last_chunk {
                // A prompt with nothing to generate.
                run.stopping = Some(FinishReason::Length);
            }
            if flight.prefill && run.done == 1 && !flight.last_chunk && self.start_checkpoint(false) {
                return;
            }
            return self.advance();
        }
        if flight.last_chunk {
            run.listener.prefill_done(retired.at);
        }
        let selected = match flight.score {
            Score::Device => self
                .stepper
                .selected()
                .ok_or_else(|| "the head selected no token: every logit was NaN or negative infinity".to_owned()),
            _ => select_on_host(&self.stepper, run),
        };
        let token = match selected {
            Ok(token) => token,
            Err(why) => return self.fail(why),
        };
        run.generated += 1;
        run.listener.token(token, Instant::now());
        if run.stop_tokens.contains(&token) {
            run.stopping = Some(FinishReason::Stop);
        } else if run.generated >= run.wanted {
            run.stopping = Some(FinishReason::Length);
        } else {
            run.pending = Some(token);
        }
        self.advance();
    }

    fn fail(&mut self, why: String) {
        self.stepper.discard();
        self.end(FinishReason::Failed(why));
    }

    fn end(&mut self, reason: FinishReason) {
        let Some(run) = self.run.take() else { return };
        self.stepper.finish_request();
        let mut told = outcome(reason, run.prompt_tokens, run.generated as usize, run.began);
        told.cached_prompt_tokens = run.cached_prompt_tokens as usize;
        self.finished.push_back(Finished::Outcome(run.listener, told));
    }

    /// The idle marker, once nothing runs and every outcome was handed on.
    fn then_idle(&mut self, mut told: Vec<Finished>) -> Vec<Finished> {
        if self.run.is_none()
            && let Some(idle) = self.watch.take()
        {
            told.push(Finished::Idle(idle));
        }
        told
    }
}

#[cfg(feature = "test-oracles")]
impl FlashOwner<super::device::DeviceStepper> {
    pub(super) fn refuse_next_preparation(&mut self) -> Option<Arc<Handoff<bool>>> {
        if !self.idle() {
            return None;
        }
        self.stepper.refuse_next_preparation()
    }
}

/// Selects from the retired quantum's host row, then commits the token to the constraint.
fn select_on_host<S: Stepper>(stepper: &S, run: &mut Run) -> Result<u32, String> {
    let bytes = stepper
        .row()
        .ok_or_else(|| "the logits row is not in the readback".to_owned())?;
    let filter = run
        .constraint
        .as_deref()
        .map(|constraint| constraint as &dyn TokenFilter);
    let token = run
        .sampler
        .select_bf16(bytes, u64::from(run.position), filter)
        .map_err(|error| error.to_string())?;
    if let Some(constraint) = run.constraint.as_mut() {
        constraint
            .accept(token)
            .map_err(|error| format!("the constraint refused token {token}: {error}"))?;
    }
    Ok(token)
}

impl<S: Stepper> Turn for FlashOwner<S> {
    const OPERATIONS_BEFORE_TURN: bool = true;
    type Message = Message;
    type Finished = Finished;

    fn capture_turn_inputs(&mut self) {
        // Queue order is observed before shutdown operations drain. A later arrival belongs to the next turn.
        self.turn_message = self.inbox.poll().map(|Message::Retired(retired)| retired);
        if self.turn_message.is_none() {
            self.turn_retirement = self.retirements.as_mut().and_then(|inbox| inbox.poll());
        }
    }

    fn turn(&mut self) {
        if let Some(retired) = self.turn_message.take() {
            self.retired(None, retired);
        }
        match self.turn_retirement.take() {
            Some(TaggedRetirement::Quantum(id, retired)) => self.retired(Some(id), retired),
            Some(TaggedRetirement::Checkpoint(retired)) => self.checkpoint_retired(retired),
            None => {}
        }
        // A cancel is seen at a quantum boundary: one in flight retires first.
        self.advance();
    }

    fn wants_turn(&self) -> bool {
        !self.inbox.is_empty() || self.retirements.as_ref().is_some_and(|inbox| !inbox.is_empty())
    }

    fn take_finished(&mut self) -> Vec<Finished> {
        let told = self.finished.drain(..).collect();
        self.then_idle(told)
    }

    fn abandon(&mut self, why: &str) -> Vec<Finished> {
        if let Some(run) = self.run.as_mut() {
            run.stop(FinishReason::Failed(why.to_owned()));
            if run.flight.is_none() && run.copy.is_none() {
                self.stepper.discard();
            }
            self.advance();
        }
        let told = self.finished.drain(..).collect();
        self.then_idle(told)
    }

    fn deliver(finished: Finished) {
        if let Finished::Outcome(mut listener, outcome) = finished {
            listener.finished(outcome);
        }
    }

    fn shut(&mut self, idle: Arc<Handoff<()>>) {
        if let Some(run) = self.run.as_mut() {
            run.stop(FinishReason::Cancelled);
        }
        self.advance();
        if self.run.is_none() {
            self.finished.push_back(Finished::Idle(idle));
        } else {
            self.watch = Some(idle);
        }
    }

    fn into_barrier(finished: Finished) -> Result<Arc<Handoff<()>>, Finished> {
        match finished {
            Finished::Idle(idle) => Ok(idle),
            other => Err(other),
        }
    }

    fn idle(&self) -> bool {
        self.run.is_none() && self.finished.is_empty()
    }
}

impl Debug for Rejected {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Rejected")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl Debug for Finished {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Outcome(_, outcome) => formatter.debug_tuple("Outcome").field(outcome).finish(),
            Self::Idle(_) => formatter.write_str("Idle"),
        }
    }
}

impl<S: Stepper> Debug for FlashOwner<S> {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FlashOwner")
            .field("limits", &self.limits)
            .field("running", &self.run.is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
