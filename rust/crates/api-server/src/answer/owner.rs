//! The owner of one request: the state that is touched by one turn at a time and decides what happens next.
//!
//! The owner is a state machine over [`Command`]s. A turn takes the commands posted so far, in order, and updates the
//! state; what it decides to do (cancel the generation, withdraw the request, conclude) is returned as [`Effect`]s that
//! the caller carries out once the claim is given back, each as a frame of its own. A turn does nothing else: building
//! and sending the reply is the conclusion's.
//!
//! The commands come from four places, none of which waits: admission (the handle of the offer, the start and its
//! slot, a refusal, an interruption), the listener of the generation (the end, a client that stopped reading), the
//! transport (the client went away) and the start itself (the generation was launched). An interruption is decided
//! before it is delivered, so it may arrive before the generation was launched: the owner holds the cancellation
//! until then and applies it when the start reports. A reply is decided once: the first of the early answers (the
//! client left, the time limit passed) or the answer of the finished generation. The text of a streamed reply is not
//! the owner's: the listener writes it to the open stream as it settles, and the owner decides how the stream ends.

use std::sync::Arc;
use std::time::Instant;

use euhedral_inference_api_protocol::ApiError;
use euhedral_inference_api_protocol::json::JsonValue;
use euhedral_inference_api_protocol::pipeline::{MalformedToolCall, Piece};
use euhedral_net::DetachedResponder;

use super::Conclusion;
use super::Parked;
use super::Timing;
use super::Verdict;
use super::reply::Completed;
use super::stream::Streamer;
use crate::admission::{Handle, Interruption, Slot};
use crate::backend::{BackendError, Generation, GenerationResult};
use crate::metrics::{FinishReason, Outcome};
use euhedral_data_structures::queues::{Consumer, Single};

/// What the start found when it tried to open the generation.
pub(super) enum Opened {
    /// The generation is open. The flag says whether the stream of a streamed reply was opened too.
    Generation(Arc<dyn Generation>, bool),
    Failed(BackendError),
    /// The request was cut before the start: nothing was opened.
    Skipped,
}

pub(super) enum Command {
    /// The name the admission gave the offer.
    Handle(Handle),
    /// The start ran: the slot it was given and what it opened.
    Begun(Slot, Opened),
    /// `generate` returned.
    Launched,
    /// The generation ended and the listener settled the text.
    Finished(Ending),
    /// The entry never ran and never will.
    Refused(ApiError),
    Interrupt(Interruption),
    /// The client went away, or does not read its stream.
    ClientGone,
}

/// What the text pipeline settled when the generation ended: made by the listener, which is where the text is read, so
/// that it holds what was true at the moment the generation was cancelled.
pub(super) struct Ending {
    pub(super) result: Result<GenerationResult, BackendError>,
    /// The malformed tool call that ended the output.
    pub(super) failure: Option<MalformedToolCall>,
    /// Nobody in this request cancelled, so the engine did.
    pub(super) engine_cancelled: bool,
    /// The text after the final flush; `None` when the end was not an answer.
    pub(super) settled: Option<Result<Settled, MalformedToolCall>>,
    pub(super) first_token_ns: u64,
    /// The open stream of a streamed reply, given back to be ended.
    pub(super) streamer: Option<Streamer>,
}

/// The answer's text and how it ended.
pub(super) struct Settled {
    pub(super) parts: Vec<Piece>,
    pub(super) reason: FinishReason,
    pub(super) stop_sequence: Option<String>,
}

/// A panic a test makes the owner's turn raise when the generation is launched.
#[cfg(feature = "test-support")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Fault {
    None,
    Now,
}

/// What a turn decided, carried out once the claim is back.
pub(super) enum Effect {
    /// Take the entry out of the admission's queue.
    Withdraw(Handle),
    CancelGeneration(Arc<dyn Generation>),
    Conclude(Conclusion),
}

/// The outcome a refusal of admission is recorded with.
pub(super) fn outcome_of(error: &ApiError) -> Outcome {
    match error.code {
        Some("timeout" | "client_closed") => Outcome::Cancelled,
        _ if error.status == 503 => Outcome::Rejected,
        _ => Outcome::Failed,
    }
}

pub(super) struct Owner {
    pub(super) inbox: Consumer<Command, Single>,
    parked: Parked,
    handle: Option<Handle>,
    slot: Option<Slot>,
    generation: Option<Arc<dyn Generation>>,
    streamer: Option<Streamer>,
    /// The reply is a stream.
    /// The stream was opened (or could not be, for a client that was gone).
    stream_open: bool,
    started: bool,
    launched: bool,
    finished: bool,
    /// The generation is to be cancelled as soon as it was launched.
    cancel_wanted: bool,
    cancel_sent: bool,
    /// The client left before the admission's handle was known.
    withdraw_wanted: bool,
    /// The server is stopping: the answer is the interruption.
    shutdown: bool,
    /// The answer was decided (or handed to an effect) already.
    answered: bool,
    /// The verdict of an answer decided while the stream was in the listener's hands: the end carries it out.
    early: Option<Verdict>,
    /// Nothing more happens: the request is over.
    over: bool,
    /// A turn panicked: only what frees the generation and the slot is still done.
    broken: bool,
    /// A fault to raise at the launch, to test the recovery from a panic in a turn.
    #[cfg(feature = "test-support")]
    pub(super) fault: Fault,
    timing: Timing,
    epoch: Instant,
}

impl Owner {
    pub(super) fn new(inbox: Consumer<Command, Single>, parked: Parked, queued_ns: u64, epoch: Instant) -> Owner {
        Owner {
            inbox,
            parked,
            handle: None,
            slot: None,
            generation: None,
            streamer: None,
            stream_open: false,
            started: false,
            launched: false,
            finished: false,
            cancel_wanted: false,
            cancel_sent: false,
            withdraw_wanted: false,
            shutdown: false,
            answered: false,
            early: None,
            over: false,
            broken: false,
            #[cfg(feature = "test-support")]
            fault: Fault::None,
            timing: Timing {
                queued_ns,
                started_ns: 0,
                first_token_ns: 0,
            },
            epoch,
        }
    }

    fn now_ns(&self) -> u64 {
        u64::try_from(Instant::now().saturating_duration_since(self.epoch).as_nanos())
            .unwrap_or(u64::MAX)
            .saturating_add(1)
    }

    pub(super) fn turn(&mut self, effects: &mut Vec<Effect>) {
        while let Some(command) = self.inbox.poll() {
            if self.over {
                continue;
            }
            if self.broken {
                self.salvaging(command, effects);
                continue;
            }
            match command {
                Command::Handle(handle) => self.named(handle, effects),
                Command::Begun(slot, opened) => self.begun(slot, opened, effects),
                Command::Launched => {
                    self.launched = true;
                    #[cfg(feature = "test-support")]
                    self.raise_fault();
                    self.apply_cancel(effects);
                }
                Command::Finished(ending) => self.ended(ending, effects),
                Command::Refused(error) => self.refused(error, effects),
                Command::Interrupt(why) => self.interrupted(why, effects),
                Command::ClientGone => self.gone(effects),
            }
        }
    }

    /// Panics as the test asked.
    #[cfg(feature = "test-support")]
    fn raise_fault(&self) {
        if self.fault == Fault::Now {
            panic!("a fault raised in a turn");
        }
    }

    /// A turn panicked: answers with a server error if nothing was answered, asks the generation to stop and, if it
    /// ended already, hands it and the slot to the conclusion. From now on [`salvaging`](Owner::salvaging) takes the
    /// commands.
    pub(super) fn salvage(&mut self, effects: &mut Vec<Effect>) {
        self.broken = true;
        if self.over {
            return;
        }
        self.cancel_wanted = true;
        self.apply_cancel(effects);
        if self.finished {
            self.conclude_silently(effects);
            return;
        }
        // A request that has not started and is answered now must not be opened later.
        if !self.started {
            if let Some(handle) = self.handle.take() {
                effects.push(Effect::Withdraw(handle));
            } else {
                self.withdraw_wanted = true;
            }
        }
        // The slot stays with the generation: it is released when the generation has ended and is closed.
        self.answer_early(ApiError::server_error(), Outcome::Failed, None, None, effects);
    }

    /// What a broken owner does with a command: only what frees the generation and the slot.
    fn salvaging(&mut self, command: Command, effects: &mut Vec<Effect>) {
        match command {
            Command::Begun(slot, opened) => {
                self.started = true;
                match opened {
                    Opened::Generation(generation, stream_open) => {
                        self.generation = Some(generation);
                        self.stream_open = stream_open;
                        self.slot = Some(slot);
                    }
                    Opened::Failed(_) | Opened::Skipped => self.over = true,
                }
            }
            Command::Launched => {
                self.launched = true;
                self.apply_cancel(effects);
            }
            Command::Finished(mut ending) => {
                self.finished = true;
                self.streamer = ending.streamer.take();
                self.conclude_silently(effects);
            }
            Command::Interrupt(_) | Command::ClientGone => {
                self.cancel_wanted = true;
                self.apply_cancel(effects);
            }
            Command::Handle(handle) => self.named(handle, effects),
            Command::Refused(_) => {}
        }
    }

    /// Hands the generation and the slot to a conclusion that adds nothing to what was decided.
    fn conclude_silently(&mut self, effects: &mut Vec<Effect>) {
        let verdict = if self.answered {
            self.early.take().unwrap_or(Verdict::Silent)
        } else {
            self.answered = true;
            Verdict::Error {
                error: ApiError::server_error(),
                outcome: Outcome::Failed,
                log: Some("the request's owner failed".to_owned()),
            }
        };
        self.conclude(verdict, effects);
    }

    fn conclude(&mut self, verdict: Verdict, effects: &mut Vec<Effect>) {
        effects.push(Effect::Conclude(Conclusion {
            responder: self.take_responder(),
            verdict,
            streamer: self.streamer.take(),
            generation: self.generation.take(),
            slot: self.slot.take(),
            timing: self.timing,
        }));
        self.over = true;
    }

    /// The responder, unless the stream took it.
    fn take_responder(&self) -> Option<DetachedResponder> {
        self.parked.lock().unwrap_or_else(|poison| poison.into_inner()).take()
    }

    fn named(&mut self, handle: Handle, effects: &mut Vec<Effect>) {
        self.handle = Some(handle);
        if self.withdraw_wanted && !self.started {
            self.withdraw_wanted = false;
            effects.push(Effect::Withdraw(handle));
        }
    }

    /// Decides the answer is `error`, unless an answer was decided. The reply goes out now when the responder is
    /// still here; otherwise the stream is open (or is being opened) and its end carries the verdict out.
    fn answer_early(
        &mut self,
        error: ApiError,
        outcome: Outcome,
        log: Option<String>,
        slot: Option<Slot>,
        effects: &mut Vec<Effect>,
    ) {
        if self.answered {
            return drop(slot);
        }
        self.answered = true;
        let verdict = Verdict::Error { error, outcome, log };
        match self.take_responder() {
            Some(responder) => effects.push(Effect::Conclude(Conclusion {
                responder: Some(responder),
                verdict,
                streamer: None,
                generation: None,
                slot,
                timing: self.timing,
            })),
            None => {
                self.early = Some(verdict);
                drop(slot);
            }
        }
    }

    /// Cancels the generation once it is launched and not over.
    fn apply_cancel(&mut self, effects: &mut Vec<Effect>) {
        if !self.cancel_wanted || self.cancel_sent || !self.launched || self.finished {
            return;
        }
        if let Some(generation) = &self.generation {
            self.cancel_sent = true;
            effects.push(Effect::CancelGeneration(generation.clone()));
        }
    }

    fn cancel(&mut self, effects: &mut Vec<Effect>) {
        self.cancel_wanted = true;
        self.apply_cancel(effects);
    }

    fn begun(&mut self, slot: Slot, opened: Opened, effects: &mut Vec<Effect>) {
        self.started = true;
        self.timing.started_ns = self.now_ns();
        match opened {
            Opened::Generation(generation, stream_open) => {
                self.generation = Some(generation);
                self.stream_open = stream_open;
                self.slot = Some(slot);
            }
            Opened::Failed(error) => {
                let (error, outcome) = open_failure(&error);
                self.answer_early(error, outcome, None, Some(slot), effects);
                // The slot of an answered request goes with the answer; one that was answered earlier is freed now.
                self.over = true;
            }
            Opened::Skipped => {
                if self.shutdown {
                    self.answer_early(ApiError::shutting_down(), Outcome::Rejected, None, Some(slot), effects);
                } else {
                    drop(slot);
                }
                self.over = true;
            }
        }
    }

    fn refused(&mut self, error: ApiError, effects: &mut Vec<Effect>) {
        let outcome = outcome_of(&error);
        self.answer_early(error, outcome, None, None, effects);
        self.over = true;
    }

    fn gone(&mut self, effects: &mut Vec<Effect>) {
        // The generation may be opened or be opening while the client leaves: it is cancelled once launched, always.
        self.cancel(effects);
        self.answer_early(ApiError::client_closed(), Outcome::Cancelled, None, None, effects);
        if !self.started {
            if let Some(handle) = self.handle.take() {
                effects.push(Effect::Withdraw(handle));
            } else {
                self.withdraw_wanted = true;
            }
        }
    }

    fn interrupted(&mut self, why: Interruption, effects: &mut Vec<Effect>) {
        match why {
            Interruption::Cancelled => self.gone(effects),
            Interruption::TimedOut => {
                self.cancel(effects);
                self.answer_early(ApiError::timeout(), Outcome::Cancelled, None, None, effects);
            }
            Interruption::Shutdown => {
                self.shutdown = true;
                self.cancel(effects);
            }
        }
    }

    /// The generation ended: decides the answer and hands the generation, the stream and the slot to the conclusion.
    fn ended(&mut self, mut ending: Ending, effects: &mut Vec<Effect>) {
        if self.finished {
            return;
        }
        self.finished = true;
        // Taken first: a panic below still leaves the stream where the salvage ends it.
        self.streamer = ending.streamer.take();
        self.timing.first_token_ns = ending.first_token_ns;
        // `answered` is set only once the verdict exists: a panic in it still gets the error answer from the salvage.
        let verdict = if self.answered {
            self.early.take().unwrap_or(Verdict::Silent)
        } else {
            let verdict = self.verdict(ending);
            self.answered = true;
            verdict
        };
        self.conclude(verdict, effects);
    }

    fn verdict(&mut self, ending: Ending) -> Verdict {
        let failed = |error: ApiError, log: Option<String>| Verdict::Error {
            error,
            outcome: Outcome::Failed,
            log,
        };
        if self.shutdown {
            return Verdict::Error {
                error: ApiError::interrupted_by_shutdown(),
                outcome: Outcome::Rejected,
                log: None,
            };
        }
        let result = match ending.result {
            Ok(result) => result,
            Err(error) => return failed(ApiError::server_error(), Some(error.to_string())),
        };
        if let Some(failure) = &ending.failure {
            return failed(ApiError::invalid_tool_call_cut(&failure.message, failure.cut), None);
        }
        if ending.engine_cancelled {
            return Verdict::Error {
                error: ApiError::unavailable("Generation was interrupted by engine shutdown."),
                outcome: Outcome::Rejected,
                log: None,
            };
        }
        match ending.settled {
            Some(Ok(settled)) if self.stream_open => self.streamed(settled, result),
            Some(Ok(settled)) => Verdict::Answer(Completed {
                parts: settled.parts,
                reason: settled.reason,
                stop_sequence: settled.stop_sequence,
                result,
                streamed_calls: 0,
            }),
            Some(Err(failure)) => failed(ApiError::invalid_tool_call_cut(&failure.message, failure.cut), None),
            None => failed(ApiError::server_error(), Some("the text was not settled".to_owned())),
        }
    }

    /// The last events of a streamed answer: the final flush of the pipeline and the finish, or the error of a
    /// structured answer that is not one JSON document.
    fn streamed(&mut self, settled: Settled, result: GenerationResult) -> Verdict {
        let Some(s) = &mut self.streamer else {
            return Verdict::Silent;
        };
        if s.dropped {
            return Verdict::Silent;
        }
        s.encoder.start(result.cached_prompt_tokens, &mut s.buf);
        for piece in &settled.parts {
            s.encoder.piece(piece, &mut s.buf);
        }
        if result.stop_token_reached
            && s.encoder.calls() == 0
            && let Some(answer) = s.encoder.answer()
            && !answer.trim().is_empty()
            && JsonValue::parse_distinct(answer).is_none()
        {
            return Verdict::Error {
                error: ApiError::invalid_structured_output(),
                outcome: Outcome::Failed,
                log: None,
            };
        }
        s.encoder
            .finish(settled.reason, settled.stop_sequence.as_deref(), &result, &mut s.buf);
        let calls = s.encoder.calls();
        Verdict::Streamed(Completed {
            parts: Vec::new(),
            reason: settled.reason,
            stop_sequence: settled.stop_sequence,
            result,
            streamed_calls: calls,
        })
    }
}

/// The answer and the outcome of a generation the backend could not open.
fn open_failure(error: &BackendError) -> (ApiError, Outcome) {
    let error = match error {
        BackendError::Unavailable(reason) => ApiError::engine_unavailable(reason),
        BackendError::Unenforceable(_) | BackendError::Failed(_) => ApiError::server_error(),
    };
    let outcome = if error.status == 503 {
        Outcome::Rejected
    } else {
        Outcome::Failed
    };
    (error, outcome)
}
