//! The answer to one planned request: admission, the generation, the pipeline and one JSON reply, or a stream of
//! server-sent events.
//!
//! A request is an [`Entry`] of the admission and has an owner that is touched by one turn at a time (see
//! [`owner`]). Whoever has news posts a command to the owner's inbox and publishes the frame that drives it: the
//! admission (the entry was started, refused or interrupted), the listener of the generation (the end) and the
//! transport (the client went away). Nothing runs inside such a call but the hand-off. The owner decides; what it
//! decides is carried out as frames of their own: the cancellation of a generation, the withdrawal of a queued
//! request, and the conclusion, which builds the reply, sends it, records the request and closes the generation and
//! releases its slot, in that order, so that the slot is freed exactly once on every path.
//!
//! A streamed request opens its stream when its generation is open, and the generation's listener writes the settled
//! text to it as it comes (see [`stream`]): the transport holds what the client has not read, so nothing is held
//! here. A write the transport refuses (the client left, or the cap on what is held for a stream is reached) drops
//! the client: the generation is cancelled and the stream reset. The listener gives the stream back to the owner with
//! the end of the generation; the conclusion completes it, with an in-stream error event when the answer is an error.

mod owner;
mod reply;
mod stream;

use std::fmt::{self, Debug, Formatter};
use std::mem::take;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering, fence};
use std::sync::{Arc, Weak};
use std::time::Instant;

use euhedral_core::frames::FrameBox;
use euhedral_core::ingest::QueueIngestSink;
use euhedral_data_structures::queues::{MpscQueue, Multi, Producer};
use euhedral_data_structures::sync::ClaimCell;
use euhedral_inference_api_protocol::pipeline::{
    MalformedToolCall, Piece, PipelineError, PipelineOptions, TextPipeline,
};
use euhedral_inference_api_protocol::{ApiError, Surface};
use euhedral_inference_runtime::Handoff;
use euhedral_net::DetachedResponder;
use log::{error, info, warn};

#[cfg(feature = "test-support")]
use self::owner::Fault;
use self::owner::{Command, Effect, Ending, Opened, Owner, Settled};
use self::reply::{Completed, body};
use self::stream::{Encoder, Streamer, head};
use crate::admission::{Admission, Counts, Entry, Interruption, Slot};
use crate::backend::{Backend, BackendError, Generation, GenerationResult, TextListener};
use crate::endpoint::Endpoint;
use crate::frames::{once, once_or_refused};
use crate::http_reply::{error_reply, json};
use crate::metrics::{Api, ConstraintFailure, FinishReason, Generation as Finished, Metrics, Outcome, RequestTimer};
use crate::planning::Planned;

/// Turns one drive runs before it hands the rest to a new frame.
const TURNS_PER_DRIVE: usize = 4;

/// Slots in a chunk of the inbox.
const COMMANDS_PER_CHUNK: usize = 64;

/// The responder of a request until it is used: the start takes it to open a stream, the owner takes it to answer.
pub(crate) type Parked = Arc<Handoff<DetachedResponder>>;

/// The stages' instants of a request, in nanoseconds since the answerer began (the first instant is 1, so that 0 is
/// "never").
#[derive(Clone, Copy, Debug)]
pub(crate) struct Timing {
    pub(crate) queued_ns: u64,
    pub(crate) started_ns: u64,
    pub(crate) first_token_ns: u64,
}

/// How a request is answered.
pub(crate) enum Verdict {
    /// The generation ended with an answer to give.
    Answer(Completed),
    /// The answer is an error.
    Error {
        error: ApiError,
        outcome: Outcome,
        /// For the log only.
        log: Option<String>,
    },
    /// The answer went out as a stream; what is left is to record it.
    Streamed(Completed),
    /// The answer was sent already.
    Silent,
}

/// The end of a request: the answer, and what is given back after it.
pub(crate) struct Conclusion {
    pub(crate) responder: Option<DetachedResponder>,
    pub(crate) verdict: Verdict,
    /// The open stream of a streamed reply: ended with the verdict.
    streamer: Option<Streamer>,
    /// Closed after the answer: only a generation that ended.
    pub(crate) generation: Option<Arc<dyn Generation>>,
    /// Released last.
    pub(crate) slot: Option<Slot>,
    pub(crate) timing: Timing,
}

/// Runs `work`; a panic is logged and goes no further, so that what follows it still runs.
fn guarded(work: impl FnOnce()) {
    if catch_unwind(AssertUnwindSafe(work)).is_err() {
        error!(target: "euhedral.requests", "a step of a request's end panicked");
    }
}

/// The metrics' api of an endpoint.
pub fn api_of(endpoint: Endpoint) -> Api {
    match endpoint {
        Endpoint::ChatCompletions => Api::ChatCompletions,
        Endpoint::Messages => Api::Messages,
        Endpoint::Responses => Api::Responses,
    }
}

struct Shared {
    backend: Arc<dyn Backend>,
    metrics: Arc<Metrics>,
    admission: Admission,
    /// Weak: a frame queued in the sink holds this state.
    sink: Weak<QueueIngestSink>,
    planned: Planned,
    surface: Surface,
    api: Api,
    epoch: Instant,
    inbox: Producer<Command, Multi>,
    parked: Parked,
    owner: ClaimCell<Owner>,
    /// A command was posted that no turn has taken yet.
    pending: AtomicBool,
    /// The request ended or was interrupted: a start that has not opened its generation does not.
    cut: AtomicBool,
    me: Weak<Shared>,
    /// The clock of the HTTP request: stopped when the last byte is handed to the connection.
    timer: Arc<RequestTimer>,
}

impl Shared {
    /// Tells the owner `command` and publishes the frame that runs its turns. Never waits.
    fn post(&self, command: Command) {
        if self.inbox.offer(command).is_err() {
            error!(target: "euhedral.requests", "{} {}: the request's inbox refused a command", self.api.label(), self.planned.id);
            return;
        }
        // The command is written before the claim is tried: see the admission's module documentation.
        self.pending.store(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        self.schedule();
    }

    fn schedule(&self) {
        if let Some(shared) = self.me.upgrade() {
            self.publish(once_or_refused(move |_| shared.drive()));
        }
    }

    /// Offers a frame to the sink; with the sink gone the frame is dropped, which runs its work in place.
    fn publish(&self, frame: FrameBox) {
        if let Some(sink) = self.sink.upgrade() {
            drop(sink.offer(frame));
        }
    }

    fn drive(self: &Arc<Self>) {
        for _ in 0..TURNS_PER_DRIVE {
            let Some(mut claim) = self.owner.try_claim() else {
                return;
            };
            self.pending.swap(false, Ordering::SeqCst);
            let mut effects = Vec::new();
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| claim.turn(&mut effects))) {
                error!(target: "euhedral.requests", "{} {}: the request's turn panicked", self.api.label(), self.planned.id);
                drop(payload);
                // What the turn decided before the panic still stands; the rest is salvaged.
                if catch_unwind(AssertUnwindSafe(|| claim.salvage(&mut effects))).is_err() {
                    error!(target: "euhedral.requests", "{} {}: salvaging the request failed", self.api.label(), self.planned.id);
                }
                // Commands the turn did not reach are still queued, and the post that announced them may have been
                // taken as seen: another turn must drain them, or the generation and the slot are never freed.
                self.pending.store(true, Ordering::SeqCst);
            }
            // A cancel never waits and is made while the claim is held, so it comes before any close of the
            // generation, which only a conclusion (carried out after the claim) does.
            let (cancels, effects): (Vec<Effect>, Vec<Effect>) = effects
                .into_iter()
                .partition(|effect| matches!(effect, Effect::CancelGeneration(_)));
            let mut panic = None;
            for effect in cancels {
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.carry_out(effect))) {
                    panic.get_or_insert(payload);
                }
            }
            claim.release_seq_cst();
            for effect in effects {
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| self.carry_out(effect))) {
                    panic.get_or_insert(payload);
                }
            }
            if let Some(payload) = panic {
                self.schedule();
                resume_unwind(payload);
            }
            if !self.pending.load(Ordering::SeqCst) {
                return;
            }
        }
        self.schedule();
    }

    fn carry_out(self: &Arc<Self>, effect: Effect) {
        match effect {
            Effect::Withdraw(handle) => self.admission.cancel(handle),
            Effect::CancelGeneration(generation) => generation.cancel(),
            Effect::Conclude(conclusion) => {
                let shared = self.clone();
                self.publish(once_or_refused(move |_| conclusion.run(&shared)));
            }
        }
    }

    fn nanos(&self) -> u64 {
        u64::try_from(Instant::now().saturating_duration_since(self.epoch).as_nanos())
            .unwrap_or(u64::MAX)
            .saturating_add(1)
    }

    fn client_gone(&self) {
        self.cut.store(true, Ordering::Release);
        self.post(Command::ClientGone);
    }

    /// The client half-closed its side: a request that is not answered by a stream is not wanted any more (it is
    /// withdrawn when queued, cancelled when running). A streaming request keeps its stream, queued or running.
    fn peer_eof(&self) {
        if half_close_ends(self.planned.request.stream) {
            self.client_gone();
        }
    }

    /// Opens the stream of a streamed reply: `Some(streamer)` with the stream open, `None` when the client is gone.
    /// Returns `Err` when the owner took the responder to answer before.
    fn open_stream(&self) -> Result<Option<Streamer>, ()> {
        let Some(mut responder) = self.parked.take() else {
            return Err(());
        };
        Ok(responder.open_stream(head()).ok().map(|sender| {
            self.timer.opened();
            Streamer::new(sender, Encoder::new(&self.planned, self.backend.model_id()))
        }))
    }
}

/// Whether a client's half close ends its request: only a request answered by one reply does, since a client that
/// sent its request and closed its sending side still reads a stream.
fn half_close_ends(stream: bool) -> bool {
    !stream
}

impl Entry for Shared {
    fn start(&self, slot: Slot) {
        if self.cut.load(Ordering::Acquire) {
            return self.post(Command::Begun(slot, Opened::Skipped));
        }
        let output = self.planned.output.clone();
        let opened = catch_unwind(AssertUnwindSafe(|| {
            self.backend.open_generation(self.planned.config, output)
        }))
        .unwrap_or_else(|_| Err(BackendError::Failed("opening the generation panicked".to_owned())));
        let generation = match opened {
            Ok(generation) => generation,
            Err(error) => return self.post(Command::Begun(slot, Opened::Failed(error))),
        };
        let (streamer, stream_open) = if self.planned.request.stream {
            match self.open_stream() {
                Ok(streamer) => (streamer, true),
                Err(()) => {
                    guarded(|| generation.close());
                    return self.post(Command::Begun(slot, Opened::Skipped));
                }
            }
        } else {
            (None, false)
        };
        let client_left = stream_open && streamer.is_none();
        self.post(Command::Begun(
            slot,
            Opened::Generation(generation.clone(), stream_open),
        ));
        if client_left {
            self.client_gone();
        }
        let Some(shared) = self.me.upgrade() else {
            return;
        };
        let listener = Box::new(Listener {
            shared,
            generation: Some(generation.clone()),
            pipeline: TextPipeline::new(&PipelineOptions {
                reasoning: self.planned.output.reasoning,
                stops: self.planned.request.stops.clone(),
                tools: self.planned.request.tools.pipeline_options(),
            }),
            parts: Vec::new(),
            failure: None,
            first_token_ns: 0,
            panicked: false,
            done: false,
            streamer,
            announced: false,
            client_dropped: client_left,
        });
        // A panic drops the listener, which reports the end.
        let launched = catch_unwind(AssertUnwindSafe(|| {
            generation.generate(self.planned.prompt.clone(), self.planned.max_new_tokens, listener);
        }));
        if launched.is_err() {
            error!(target: "euhedral.requests", "{} {}: starting the generation panicked", self.api.label(), self.planned.id);
        }
        self.post(Command::Launched);
    }

    fn refuse(&self, error: ApiError) {
        self.cut.store(true, Ordering::Release);
        self.post(Command::Refused(error));
    }

    fn interrupt(&self, why: Interruption) {
        self.cut.store(true, Ordering::Release);
        self.post(Command::Interrupt(why));
    }
}

/// A prompt that holds this text makes the owner's turn panic when the generation is launched (feature `test-support`),
/// to test that such a request still ends and frees its slot.
#[cfg(feature = "test-support")]
pub const OWNER_FAULT_MARKER: &str = "owner-turn-fault";

/// The generation's ear. It reads the text through the pipeline, because its calls are serial and come in order: when
/// the pipeline decides the output is complete (a stop sequence, the call limit, a malformed call) it cancels the
/// generation before it returns, so what the backend counts is what the answer holds. A streamed reply's text goes
/// to the open stream as it settles. Then it tells the owner.
struct Listener {
    /// Strong: the answer must be settled and the generation closed even when the request was abandoned meanwhile.
    shared: Arc<Shared>,
    /// Dropped at the end, so that a backend holding the listener and the generation holds no cycle.
    generation: Option<Arc<dyn Generation>>,
    pipeline: TextPipeline,
    parts: Vec<Piece>,
    /// The malformed tool call that ended the output.
    failure: Option<MalformedToolCall>,
    first_token_ns: u64,
    /// The pipeline panicked: the request ends with a server error.
    panicked: bool,
    /// `finished` was called.
    done: bool,
    /// The open stream of a streamed reply.
    streamer: Option<Streamer>,
    /// The first text was written, with the prompt tokens the prefix cache restored.
    announced: bool,
    /// The stream refused a write and the owner was told.
    client_dropped: bool,
}

impl Listener {
    fn cancel(&self) {
        if let Some(generation) = &self.generation {
            guarded(|| generation.cancel());
        }
    }

    fn push(&mut self, text: &str) {
        if self.first_token_ns == 0 {
            self.first_token_ns = self.shared.nanos();
        }
        match self.pipeline.push(text) {
            Ok(pieces) => self.parts.extend(pieces),
            Err(PipelineError::MalformedToolCall { message, cut, emitted }) => {
                self.parts.extend(emitted);
                self.failure = Some(MalformedToolCall { message, cut });
            }
        }
    }

    /// Writes what the pipeline settled so far to the stream.
    fn write(&mut self) {
        // A reply that is not streamed keeps what settled, for its one body.
        let Some(s) = &mut self.streamer else {
            return;
        };
        let cached = (!self.announced).then(|| {
            self.announced = true;
            self.generation
                .as_ref()
                .map_or(0, |generation| generation.cached_prompt_tokens())
        });
        let pieces = take(&mut self.parts);
        if cached.is_none() && pieces.is_empty() {
            return;
        }
        if let Some(cached) = cached {
            s.encoder.start(cached, &mut s.buf);
        }
        for piece in &pieces {
            s.encoder.piece(piece, &mut s.buf);
        }
        if !s.flush() {
            self.drop_client();
        }
    }

    /// The stream refuses what is written: the generation is cancelled and the owner is told.
    fn drop_client(&mut self) {
        if !self.client_dropped {
            self.client_dropped = true;
            self.cancel();
            self.shared.post(Command::ClientGone);
        }
    }

    /// The text after the final flush, and how the answer ended.
    fn settle(&mut self, result: &GenerationResult) -> Result<Settled, MalformedToolCall> {
        if !self.pipeline.call_limit_reached() {
            let settled = if result.stop_token_reached && !self.pipeline.stop_matched() {
                self.pipeline.finish()
            } else {
                self.pipeline.finish_truncated()
            };
            match settled {
                Ok(pieces) => self.parts.extend(pieces),
                Err(error) => {
                    // What the model said before the call is delivered to a stream ahead of the error.
                    let PipelineError::MalformedToolCall { message, cut, emitted } = error;
                    self.parts.extend(emitted);
                    self.write();
                    return Err(MalformedToolCall { message, cut });
                }
            }
        }
        let reason = if self.pipeline.stop_matched() {
            FinishReason::StopSequence
        } else if self.pipeline.call_limit_reached() {
            FinishReason::ToolCalls
        } else if !result.stop_token_reached {
            FinishReason::Length
        } else if self.pipeline.tool_calls() > 0 {
            FinishReason::ToolCalls
        } else {
            FinishReason::End
        };
        Ok(Settled {
            parts: take(&mut self.parts),
            reason,
            stop_sequence: self.pipeline.matched_stop().map(str::to_owned),
        })
    }

    fn end(&mut self, result: Result<GenerationResult, BackendError>) -> Ending {
        let engine_cancelled = !(self.pipeline.stop_matched() || self.pipeline.call_limit_reached())
            && self
                .generation
                .as_ref()
                .is_some_and(|generation| generation.is_cancelled());
        let mut settled = None;
        let mut result = result;
        if let Ok(done) = &result
            && self.failure.is_none()
            && !engine_cancelled
        {
            let done = done.clone();
            match catch_unwind(AssertUnwindSafe(|| self.settle(&done))) {
                Ok(outcome) => settled = Some(outcome),
                Err(_) => self.panicked = true,
            }
        }
        if self.panicked {
            result = Err(BackendError::Failed("the text pipeline panicked".to_owned()));
        }
        Ending {
            result,
            failure: self.failure.take(),
            engine_cancelled,
            settled,
            first_token_ns: self.first_token_ns,
            streamer: self.streamer.take(),
        }
    }
}

impl TextListener for Listener {
    fn text(&mut self, text: &str) {
        if self.done || self.panicked || self.failure.is_some() || self.pipeline.ended() || self.client_dropped {
            return;
        }
        if catch_unwind(AssertUnwindSafe(|| self.push(text))).is_err() {
            error!(target: "euhedral.requests", "{} {}: the text pipeline panicked", self.shared.api.label(), self.shared.planned.id);
            self.panicked = true;
        }
        self.write();
        if self.panicked || self.failure.is_some() || self.pipeline.ended() {
            self.cancel();
        }
    }

    fn prefilled(&mut self) {
        if self.done || self.client_dropped {
            return;
        }
        if let Some(s) = &mut self.streamer
            && !s.prefilled()
        {
            self.drop_client();
        }
    }

    fn finished(&mut self, result: Result<GenerationResult, BackendError>) {
        if self.done {
            return;
        }
        self.done = true;
        let ending = self.end(result);
        self.generation = None;
        self.shared.post(Command::Finished(Box::new(ending)));
    }
}

impl Drop for Listener {
    /// A backend that lets go of its listener without the end still ends the request.
    fn drop(&mut self) {
        if !self.done {
            self.finished(Err(BackendError::Failed(
                "the backend dropped the generation's listener".to_owned(),
            )));
        }
    }
}

impl Conclusion {
    /// Builds and sends the answer, records the request, closes the generation and releases the slot.
    fn run(self, shared: &Shared) {
        let Conclusion {
            responder,
            verdict,
            streamer,
            generation,
            slot,
            timing,
        } = self;
        let ended_ns = shared.nanos();
        let surface = shared.surface;
        let (reply, mut completed) = match verdict {
            Verdict::Silent => (None, None),
            Verdict::Streamed(done) => (None, Some(Record::Answered(done))),
            Verdict::Error { error, outcome, log } => (
                Some(error_reply(&error, surface)),
                Some(Record::Failed(error, outcome, log)),
            ),
            Verdict::Answer(done) => {
                let built = catch_unwind(AssertUnwindSafe(|| {
                    body(&shared.planned, shared.backend.model_id(), &done)
                }))
                .unwrap_or_else(|_| Err(ApiError::server_error()));
                match built {
                    Ok(bytes) => (Some(json(200, bytes)), Some(Record::Answered(done))),
                    Err(error) => (
                        Some(error_reply(&error, surface)),
                        Some(Record::Failed(error, Outcome::Failed, None)),
                    ),
                }
            }
        };
        if let Some(streamer) = streamer {
            // The head went out as a 200; the end of the stream is the last byte.
            shared.timer.finish(200);
            let error = match &completed {
                Some(Record::Failed(error, ..)) => Some(error),
                _ => None,
            };
            let mut delivered = true;
            guarded(|| delivered = streamer.end(error));
            completed = recorded_after_end(completed, delivered);
        } else if let (Some(mut responder), Some(reply)) = (responder, reply) {
            guarded(|| {
                shared.timer.finish(reply.head.status);
                drop(responder.respond(reply.head, reply.body));
            });
        }
        match completed {
            Some(Record::Answered(done)) => guarded(|| shared.record_answer(&done, timing, ended_ns)),
            Some(Record::Failed(error, outcome, log)) => {
                guarded(|| shared.record_failure(&error, outcome, log.as_deref()));
            }
            None => {}
        }
        if let Some(generation) = generation {
            guarded(|| generation.close());
        }
        if let Some(slot) = slot {
            slot.release();
        }
    }
}

/// What a conclusion records.
enum Record {
    Answered(Completed),
    Failed(ApiError, Outcome, Option<String>),
}

/// What is recorded once the stream ended: an answer whose stream was reset instead of completed (the client was
/// dropped at the final flush) was not delivered, so it counts as a client that left; anything else is as it was.
fn recorded_after_end(completed: Option<Record>, delivered: bool) -> Option<Record> {
    match completed {
        Some(Record::Answered(_)) if !delivered => {
            Some(Record::Failed(ApiError::client_closed(), Outcome::Cancelled, None))
        }
        other => other,
    }
}

impl Shared {
    fn record_failure(&self, error: &ApiError, outcome: Outcome, log: Option<&str>) {
        let api = self.api;
        self.metrics.request(api, outcome);
        match error.code {
            Some("invalid_tool_call") => self.metrics.constrained_failure(ConstraintFailure::InvalidToolCall),
            Some("invalid_structured_output") => {
                self.metrics
                    .constrained_failure(ConstraintFailure::InvalidStructuredOutput);
            }
            _ => {}
        }
        let id = &self.planned.id;
        match (log, outcome) {
            (Some(text), Outcome::Failed) => {
                error!(target: "euhedral.requests", "{} {id}: {text}", api.label());
            }
            (Some(text), _) => warn!(target: "euhedral.requests", "{} {id}: {text}", api.label()),
            (None, Outcome::Failed) => {
                warn!(target: "euhedral.requests", "{} {id}: answered with {}", api.label(), error.message);
            }
            (None, _) => {}
        }
    }

    fn record_answer(&self, done: &Completed, timing: Timing, ended_ns: u64) {
        let api = self.api;
        let result = &done.result;
        let prompt = self.planned.prompt.token_count() as u64;
        let reasoning = self.planned.output.reasoning.then_some(result.reasoning_tokens as u64);
        let finished = Finished {
            api,
            reason: done.reason,
            prompt_tokens: prompt,
            cached_prompt_tokens: result.cached_prompt_tokens as u64,
            completion_tokens: result.completion_tokens as u64,
            reasoning_tokens: reasoning,
            queued_ns: timing.queued_ns,
            started_ns: timing.started_ns,
            first_token_ns: timing.first_token_ns,
            ended_ns,
        };
        self.metrics.request(api, Outcome::Success);
        self.metrics.generation(&finished, Metrics::wall_clock_ms());
        self.metrics.tool_calls(api, done.calls() as u64);
        let first = timing.first_token_ns != 0;
        let first_token_s = if first {
            timing.first_token_ns.saturating_sub(timing.started_ns) as f64 / 1e9
        } else {
            0.0
        };
        let decode_ns = ended_ns.saturating_sub(timing.first_token_ns);
        let rate = if first && result.completion_tokens >= 2 && decode_ns > 0 {
            (result.completion_tokens - 1) as f64 * 1e9 / decode_ns as f64
        } else {
            0.0
        };
        let reasoned = reasoning.map_or_else(String::new, |tokens| format!(" ({tokens} reasoning)"));
        info!(
            target: "euhedral.requests",
            "{} {}: prompt {} tokens ({} restored from the prefix cache), {} generated{}, first token {:.3} s, {:.1} tok/s, {}",
            api.label(),
            self.planned.id,
            prompt,
            result.cached_prompt_tokens,
            result.completion_tokens,
            reasoned,
            first_token_s,
            rate,
            done.reason.label(),
        );
    }
}

/// Answers planned requests: admits them, runs their generations and sends one JSON reply or one event stream each. Cheap to clone.
#[derive(Clone)]
pub struct Answerer {
    backend: Arc<dyn Backend>,
    metrics: Arc<Metrics>,
    admission: Admission,
    sink: Arc<QueueIngestSink>,
    epoch: Instant,
}

impl Debug for Answerer {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("Answerer")
            .field("admission", &self.admission)
            .finish_non_exhaustive()
    }
}

impl Answerer {
    /// The moment now, on the clock of the admission the answers go through.
    pub fn now(&self) -> Instant {
        self.admission.now()
    }

    /// An answerer over `backend`'s generations admitted by `admission`; its frames go through `sink`, which must be
    /// attached to the lattice and outlive the requests.
    pub fn new(
        backend: Arc<dyn Backend>,
        metrics: Arc<Metrics>,
        admission: Admission,
        sink: Arc<QueueIngestSink>,
    ) -> Answerer {
        Answerer {
            backend,
            metrics,
            admission,
            sink,
            epoch: Instant::now(),
        }
    }

    /// How many generations run and wait.
    pub fn counts(&self) -> Counts {
        self.admission.counts()
    }

    /// Records a request that was refused while it was planned.
    pub fn planning_failed(&self, endpoint: Endpoint, error: &ApiError) {
        let api = api_of(endpoint);
        let outcome = match error.status {
            400..=499 => Outcome::Invalid,
            503 => Outcome::Rejected,
            _ => Outcome::Failed,
        };
        self.metrics.request(api, outcome);
        if error.code == Some("unsupported_schema") {
            self.metrics.schema_rejected(api);
        }
    }

    /// Takes a planned request to its answer, a whole reply or a stream: it is offered to the admission at `arrived` (the
    /// request limit counts from there) and `reply` is answered when it ends, or never if the client is gone. Returns
    /// at once. A client that goes away, or that half-closes its side before the stream is open, cancels the request.
    pub fn answer(
        &self,
        planned: Planned,
        reply: DetachedResponder,
        surface: Surface,
        arrived: Instant,
        timer: Arc<RequestTimer>,
    ) {
        let api = api_of(planned.endpoint);
        let queued_ns = u64::try_from(arrived.saturating_duration_since(self.epoch).as_nanos())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        #[cfg(feature = "test-support")]
        let fault = if planned.prompt.text.contains(OWNER_FAULT_MARKER) {
            Fault::Now
        } else {
            Fault::None
        };
        let queue = MpscQueue::<Command>::new(COMMANDS_PER_CHUNK);
        let inbox = queue.producer();
        let consumer = queue.consumer();
        let parked: Parked = Handoff::new();
        let shared = Arc::new_cyclic(|me: &Weak<Shared>| Shared {
            backend: self.backend.clone(),
            metrics: self.metrics.clone(),
            admission: self.admission.clone(),
            sink: Arc::downgrade(&self.sink),
            planned,
            surface,
            api,
            epoch: self.epoch,
            inbox,
            parked: parked.clone(),
            owner: ClaimCell::new(Owner::new(consumer, parked.clone(), queued_ns, self.epoch)),
            pending: AtomicBool::new(false),
            cut: AtomicBool::new(false),
            me: me.clone(),
            timer,
        });
        // Nothing else holds the claim yet: the request was not offered.
        #[cfg(feature = "test-support")]
        if let Some(mut claim) = shared.owner.try_claim() {
            claim.fault = fault;
            claim.release_seq_cst();
        }
        let gone = Arc::downgrade(&shared);
        let eof = gone.clone();
        // A callback that is refused, or dropped unrun, tells nothing: the flags are read after they are registered.
        drop(reply.on_cancel(once(move || {
            if let Some(shared) = gone.upgrade() {
                shared.client_gone();
            }
        })));
        drop(reply.on_peer_eof(once(move || {
            if let Some(shared) = eof.upgrade() {
                shared.peer_eof();
            }
        })));
        let canceled = reply.is_canceled();
        let half_closed = reply.is_peer_eof();
        parked.send(reply);
        if canceled {
            shared.client_gone();
        } else if half_closed {
            shared.peer_eof();
        }
        let handle = self.admission.offer_at(shared.clone(), arrived);
        shared.post(Command::Handle(handle));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn answered() -> Option<Record> {
        Some(Record::Answered(Completed {
            parts: Vec::new(),
            reason: FinishReason::End,
            stop_sequence: None,
            result: GenerationResult {
                completion_tokens: 1,
                stop_token_reached: true,
                token_ids: Vec::new(),
                reasoning_tokens: 0,
                cached_prompt_tokens: 0,
            },
            streamed_calls: 0,
        }))
    }

    #[test]
    fn a_half_close_ends_a_request_answered_by_one_reply_and_not_one_answered_by_a_stream() {
        assert!(
            half_close_ends(false),
            "a unary request outlived its client's half close"
        );
        assert!(!half_close_ends(true), "a stream was cut by its client's half close");
    }

    #[test]
    fn an_answer_whose_stream_was_completed_is_recorded_as_answered() {
        assert!(matches!(
            recorded_after_end(answered(), true),
            Some(Record::Answered(_))
        ));
    }

    #[test]
    fn an_answer_whose_stream_was_reset_at_its_end_is_recorded_as_a_client_that_left() {
        let Some(Record::Failed(error, outcome, log)) = recorded_after_end(answered(), false) else {
            panic!("the answer was not recorded as a failure");
        };
        assert_eq!(error, ApiError::client_closed());
        assert_eq!(outcome, Outcome::Cancelled);
        assert_eq!(log, None);
    }

    #[test]
    fn a_failure_or_nothing_is_recorded_as_it_was_whatever_became_of_the_stream() {
        assert!(recorded_after_end(None, false).is_none());
        let failed = Some(Record::Failed(ApiError::server_error(), Outcome::Failed, None));
        assert!(matches!(
            recorded_after_end(failed, false),
            Some(Record::Failed(_, Outcome::Failed, None))
        ));
    }
}
