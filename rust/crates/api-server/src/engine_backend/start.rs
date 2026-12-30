//! Starting the engine: the artifact is checked and its tokenizer read first, so a setup problem is reported before
//! the card is touched, then the engine's own start runs as frames and hands the runtime over when it is ready.

use std::error::Error;
use std::fmt::{self, Debug, Display, Formatter};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use euhedral_core::control_plane::ControlPlaneLattice;
use euhedral_core::ingest::{IngestSink, QueueIngestSink};
use euhedral_inference_api_protocol::output_grammar::{end_ids, token_bytes};
use euhedral_inference_api_protocol::template::{CONTROL_TOKENS, check_template_source};
use euhedral_inference_edrl::{ArtifactGuard, DETECT_BYTES};
use euhedral_inference_engine::error::EngineError;
use euhedral_inference_engine::flash::serve::{FlashRuntime, TrustedFlashPrefix};
use euhedral_inference_engine::flash::start::{ModelFamily, family_name, family_of};
use euhedral_inference_engine::flash::startup::{FlashModel, FlashReady, start as start_flash};
use euhedral_inference_engine::generation::{
    AdmissionError, CancelHandle, GenerationRequest as EngineRequest, Speculation,
};
use euhedral_inference_engine::prefix::PrefixCacheStats;
use euhedral_inference_engine::runtime::{EngineRuntime, ReadyHandoff, RuntimeOwner};
use euhedral_inference_engine::{Composite, KernelImages};
use euhedral_inference_settings::{Settings, variable_name};
use euhedral_inference_tokenizer::{
    TokenStream, Tokenizer, TokenizerSection, chat_template, read_artifact_section_from,
};

use euhedral_inference_tokenizer::qwen4::{self, THINK_END_ID};
use euhedral_inference_tokenizer::template::{Protocol, TemplateInput, TemplateOptions};

use super::{Codec, Engine, EngineBackend, TextStream};
use crate::backend::{DecodedText, EncodedPrompt};
use crate::report::{EngineReport, PrefixCacheReport};

/// The settings key that names the artifact.
const ARTIFACT_KEY: &str = "model.artifact";

/// Why the engine did not start; the text is for the operator, in the words of the startup checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StartError {
    /// The artifact is not there or cannot be read.
    Setup(String),
    /// The artifact's tokenizer could not be read.
    Tokenizer(String),
    /// The artifact's chat template, or the control tokens it renders, are not ones the engine supports.
    Template(String),
    /// The CUDA library or the driver it needs is not usable.
    Driver(String),
    /// The engine did not load.
    Engine(String),
    /// The engine's close kept its device memory, for the reason given.
    Close(String),
}

impl Display for StartError {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        match self {
            StartError::Setup(reason) => write!(out, "{reason}"),
            StartError::Tokenizer(reason) => write!(out, "Reading the artifact's tokenizer failed: {reason}"),
            StartError::Template(reason) => write!(out, "The artifact's chat template cannot be used: {reason}"),
            StartError::Driver(reason) => {
                write!(
                    out,
                    "the NVIDIA driver is required, with an NVIDIA Blackwell GPU: {reason}; install the driver \
                     (nvidia-smi lists the GPU when it works)"
                )
            }
            StartError::Engine(reason) => write!(out, "Loading the inference engine failed: {reason}"),
            StartError::Close(reason) => write!(out, "Closing the inference engine failed: {reason}"),
        }
    }
}

impl Error for StartError {}

impl From<EngineError> for StartError {
    fn from(error: EngineError) -> StartError {
        // Only nothing loading (the library, its runtime or the driver) is the driver probe's; any other call failing
        // is the engine's.
        if error.loads_nothing() {
            StartError::Driver(error.to_string())
        } else {
            StartError::Engine(error.to_string())
        }
    }
}

/// The engine behind the traits: the runtime, held weakly so that [`EngineHost::shutdown`] holds the last handle.
struct RuntimeEngine {
    runtime: Weak<EngineRuntime>,
    artifact: Option<String>,
    context_length: usize,
    vocabulary_size: usize,
}

impl RuntimeEngine {
    fn runtime(&self) -> Option<Arc<EngineRuntime>> {
        self.runtime.upgrade()
    }
}

impl Engine for RuntimeEngine {
    fn generate(&self, request: EngineRequest, cancel: CancelHandle) -> Result<(), AdmissionError> {
        match self.runtime() {
            Some(runtime) => runtime.generate_cancellable(request, cancel),
            None => Err(AdmissionError::Engine("the engine is closed".to_owned())),
        }
    }

    fn context_length(&self) -> usize {
        self.context_length
    }

    fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    fn sequences(&self) -> usize {
        self.runtime().map_or(1, |runtime| runtime.sequences())
    }

    fn speculation(&self) -> Speculation {
        match self.runtime() {
            Some(runtime) if runtime.plan().draft_depth > 0 => Speculation::Artifact,
            _ => Speculation::Off,
        }
    }

    fn report(&self) -> EngineReport {
        let Some(runtime) = self.runtime() else {
            return EngineReport::default();
        };
        let depth = runtime.plan().draft_depth;
        let pool = runtime.pinned_pool().gauges();
        EngineReport {
            artifact: self.artifact.clone(),
            family: family_name(ModelFamily::DenseV2).to_owned(),
            speculation: runtime.plan().drafts_with().name().to_owned(),
            speculative_depth: depth,
            workers: runtime.lattice().active_workers(),
            allocated_device_bytes: runtime.report().allocated_bytes,
            free_device_bytes: runtime.library().free_bytes().unwrap_or(0),
            host_backed_weight_bytes: runtime.plan().location_bytes().host,
            pinned_pool_bytes: pool.held_bytes,
            pinned_pool_overflows: pool.overflows,
            prefix_cache: runtime.prefix_cache_stats().map(prefix_report),
        }
    }
}

/// The Flash-Next engine behind the traits: the runtime, held weakly so that [`EngineHost::shutdown`] holds the last
/// handle. One sequence, no drafter.
struct FlashServing {
    runtime: Weak<FlashRuntime>,
    prefix_scope: Option<TrustedFlashPrefix>,
    artifact: Option<String>,
    context_length: usize,
    vocabulary_size: usize,
}

impl Engine for FlashServing {
    fn generate(&self, request: EngineRequest, cancel: CancelHandle) -> Result<(), AdmissionError> {
        match self.runtime.upgrade() {
            Some(runtime) => match &self.prefix_scope {
                Some(scope) => runtime.generate_with_prefix(request, cancel, scope),
                None => runtime.generate(request, cancel),
            },
            None => Err(AdmissionError::Engine("the engine is closed".to_owned())),
        }
    }

    fn context_length(&self) -> usize {
        self.context_length
    }

    fn vocabulary_size(&self) -> usize {
        self.vocabulary_size
    }

    fn sequences(&self) -> usize {
        1
    }

    fn speculation(&self) -> Speculation {
        Speculation::Off
    }

    fn report(&self) -> EngineReport {
        let Some(runtime) = self.runtime.upgrade() else {
            return EngineReport::default();
        };
        let pool = runtime.pinned_pool().gauges();
        EngineReport {
            artifact: self.artifact.clone(),
            family: family_name(runtime.family()).to_owned(),
            speculation: "none".to_owned(),
            speculative_depth: 0,
            workers: runtime.lattice().active_workers(),
            allocated_device_bytes: runtime.allocated_device_bytes(),
            free_device_bytes: runtime.library().free_bytes().unwrap_or(0),
            host_backed_weight_bytes: runtime.host_backed_weight_bytes(),
            pinned_pool_bytes: pool.held_bytes,
            pinned_pool_overflows: pool.overflows,
            prefix_cache: runtime.prefix_cache_stats().map(prefix_report),
        }
    }
}

impl TextStream for TokenStream {
    fn push(&mut self, id: u32) -> Result<String, String> {
        TokenStream::push(self, id).map_err(|error| error.to_string())
    }

    fn finish(self: Box<Self>) -> String {
        TokenStream::finish(*self)
    }
}

struct Qwen4Stream(TokenStream);

impl TextStream for Qwen4Stream {
    fn push(&mut self, id: u32) -> Result<String, String> {
        self.0.push(id).map_err(|error| error.to_string())
    }

    fn push_decoded(&mut self, id: u32) -> Result<DecodedText, String> {
        if id == THINK_END_ID {
            let mut decoded = self.push(id)?;
            let end = decoded
                .strip_suffix("</think>")
                .ok_or_else(|| "Qwen4 think-end ID has an unexpected spelling".to_owned())?
                .len();
            decoded.truncate(end);
            return Ok(DecodedText::ThinkEnd(decoded));
        }
        if qwen4::is_control_id(id) {
            return Err(format!("unexpected Qwen4 output control ID {id}"));
        }
        self.push(id).map(DecodedText::Literal)
    }

    fn finish_decoded(self: Box<Self>) -> DecodedText {
        DecodedText::Literal(self.finish())
    }

    fn finish(self: Box<Self>) -> String {
        self.0.finish()
    }
}

impl Codec for Tokenizer {
    fn chat_protocol(&self) -> Protocol {
        if self.is_qwen4() {
            Protocol::Qwen4
        } else {
            Protocol::Legacy
        }
    }

    fn encode_qwen4_prompt(&self, input: &TemplateInput, options: &TemplateOptions) -> Result<EncodedPrompt, String> {
        let token_ids = qwen4::encode_chat(self, input, options).map_err(|error| error.to_string())?;
        let text = self.decode(&token_ids).map_err(|error| error.to_string())?;
        Ok(EncodedPrompt { text, token_ids })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        self.encode_with_model_special_tokens(text)
            .map_err(|error| error.to_string())
    }

    fn stream(&self) -> Box<dyn TextStream> {
        if self.is_qwen4() {
            Box::new(Qwen4Stream(self.decode_stream()))
        } else {
            Box::new(self.decode_stream())
        }
    }

    fn stop_tokens(&self) -> Vec<u32> {
        self.eos_ids().to_vec()
    }

    fn think_end(&self) -> Option<u32> {
        self.control_token_id("</think>")
    }

    fn token_bytes(&self, size: usize) -> Vec<Vec<u8>> {
        token_bytes(self, size)
    }

    fn end_ids(&self) -> Vec<u32> {
        end_ids(self)
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "startup: the artifact is looked at once, before the engine starts"
)]
fn artifact_problem(path: &Path) -> Option<String> {
    let name = format!("{ARTIFACT_KEY} ({})", variable_name(ARTIFACT_KEY));
    match path.metadata() {
        Err(_) => Some(format!("{name}: no file at {}", path.display())),
        Ok(metadata) if !metadata.is_file() => Some(format!("{name}: no file at {}", path.display())),
        Ok(_) => match File::open(path) {
            Ok(_) => None,
            Err(_) => Some(format!("{name}: {} is not readable", path.display())),
        },
    }
}

/// Holds the artifact before opening the file used for both family and tokenizer reads.
#[allow(
    clippy::disallowed_methods,
    reason = "the artifact is opened once before starting the engine"
)]
fn open_start_artifact(path: &Path) -> Result<(ArtifactGuard, File), StartError> {
    let guard = ArtifactGuard::hold(path).map_err(|error| StartError::Setup(error.to_string()))?;
    let file =
        File::open(path).map_err(|error| StartError::Setup(format!("{} cannot be read ({error})", path.display())))?;
    guard
        .admit(&file)
        .map_err(|error| StartError::Setup(error.to_string()))?;
    Ok((guard, file))
}

/// Reads the family from the same held file that supplies the tokenizer.
#[allow(
    clippy::disallowed_methods,
    reason = "startup reads the artifact header before opening the device"
)]
fn family_at(file: &mut File, path: &Path) -> Result<ModelFamily, StartError> {
    let mut header = [0; DETECT_BYTES];
    let family = file
        .read_exact(&mut header)
        .map_err(|error| EngineError::Runtime(format!("{} cannot be read ({error})", path.display())))
        .and_then(|()| family_of(&header));
    family.map_err(|error| StartError::Setup(format!("{ARTIFACT_KEY} ({}): {error}", variable_name(ARTIFACT_KEY))))
}

/// An engine that is loading. It holds the engine's owner: finish it with [`wait`](EngineStarting::wait) or poll it
/// with [`ready`](EngineStarting::ready), on the thread that started it.
pub struct EngineStarting {
    pending: Pending,
    tokenizer: Tokenizer,
    settings: Settings,
    _artifact_guard: ArtifactGuard,
}

/// The start of one family that has not ended.
enum Pending {
    Dense(DensePending),
    Flash(FlashPending),
}

/// What a start delivered.
enum Arrival {
    Dense(Result<Arc<EngineRuntime>, EngineError>),
    Flash(Result<Box<FlashModel>, EngineError>),
}

impl Pending {
    /// The delivery, if it is there.
    fn take(&self) -> Option<Arrival> {
        match self {
            Pending::Dense(start) => start.ready.take().map(Arrival::Dense),
            Pending::Flash(start) => start.ready.take().map(|loaded| Arrival::Flash(loaded.map(Box::new))),
        }
    }

    /// The delivery within `limit`.
    fn wait(&self, limit: Duration) -> Option<Arrival> {
        match self {
            Pending::Dense(start) => start.ready.wait(limit).ok().map(Arrival::Dense),
            Pending::Flash(start) => start
                .ready
                .wait(limit)
                .ok()
                .map(|loaded| Arrival::Flash(loaded.map(Box::new))),
        }
    }

    /// The owner, for a start that ended (or that this takes over).
    fn owner(&mut self) -> Option<RuntimeOwner> {
        match self {
            Pending::Dense(start) => start.owner.take(),
            Pending::Flash(start) => start.owner.take(),
        }
    }

    fn abandon(&mut self) {
        match self {
            Pending::Dense(start) => start.abandon(),
            Pending::Flash(start) => start.abandon(),
        }
    }
}

/// The owner and the hand-off of a dense start that has not ended. Dropped with its start still pending, it abandons
/// the start: a runtime that arrives later is freed by its arrival, and one that is already there is freed through the
/// owner.
struct DensePending {
    owner: Option<RuntimeOwner>,
    ready: ReadyHandoff,
}

impl DensePending {
    /// Ends the start without serving it. Nothing waits here beyond what the owner's drop does.
    fn abandon(&mut self) {
        let Some(owner) = self.owner.take() else { return };
        match self.ready.abandon() {
            Some(Ok(runtime)) => {
                if let Err(error) = owner.shutdown(runtime) {
                    log::error!("stopping the engine that did not start failed: {error}");
                }
            }
            Some(Err(_)) | None => drop(owner),
        }
    }
}

impl Drop for DensePending {
    fn drop(&mut self) {
        self.abandon();
    }
}

/// [`DensePending`] for a Flash-Next start: a model that is already there is freed through the owner, one that
/// arrives later is dropped by its arrival (its device memory stays until exit, as the dense arrival's does when it
/// cannot free).
struct FlashPending {
    owner: Option<RuntimeOwner>,
    ready: FlashReady,
}

impl FlashPending {
    fn abandon(&mut self) {
        let Some(owner) = self.owner.take() else { return };
        match self.ready.abandon() {
            Some(Ok(model)) => model.shutdown(owner, true),
            Some(Err(_)) | None => drop(owner),
        }
    }
}

impl Drop for FlashPending {
    fn drop(&mut self) {
        self.abandon();
    }
}

/// Checks the artifact, reads its tokenizer and starts the engine of `settings` on the CUDA library at `library`: the
/// engine of the artifact's family. Returns at once; the engine loads on its own lattice. Call it from the thread that
/// will shut the engine down, which is not a worker of any lattice. `close_timeout` is the longest the lattice's close
/// waits for the workers (the server passes `server.shutdown-timeout`); `None` keeps the default.
pub fn begin_start(
    settings: &Settings,
    library: &Path,
    close_timeout: Option<Duration>,
) -> Result<EngineStarting, StartError> {
    begin_start_with_images(settings, library, close_timeout, None)
}

/// [`begin_start`] with prebuilt kernel `images` for a dense engine, which then loads them instead of compiling its
/// kernels: for a test that starts the server's engine path without paying the compile. The shipped server passes
/// `None`. The flash-next family compiles its own kernels and ignores them.
pub fn begin_start_with_images(
    settings: &Settings,
    library: &Path,
    close_timeout: Option<Duration>,
    images: Option<KernelImages>,
) -> Result<EngineStarting, StartError> {
    if let Some(problem) = artifact_problem(&settings.model.artifact) {
        return Err(StartError::Setup(problem));
    }
    let (artifact_guard, mut file) = open_start_artifact(&settings.model.artifact)?;
    let family = family_at(&mut file, &settings.model.artifact)?;
    if settings.flash_prefix_single_tenant {
        if family != ModelFamily::Qwen4MoeV3 {
            return Err(StartError::Setup(
                "prefix-cache.flash=single-tenant requires a Qwen4 MoE artifact".into(),
            ));
        }
        if settings.prefix_cache.size.bytes() == 0 {
            return Err(StartError::Setup(
                "prefix-cache.size must be greater than 0 when prefix-cache.flash is single-tenant".into(),
            ));
        }
    }
    if settings.qwen4_int8_output_head.is_some() && family != ModelFamily::Qwen4MoeV3 {
        return Err(StartError::Setup(
            "the INT8 output head requires the supported Qwen4 artifact".into(),
        ));
    }
    if settings.qwen4_compact_expert_bank.is_some() && family != ModelFamily::Qwen4MoeV3 {
        return Err(StartError::Setup(
            "the compact expert companion requires the supported Qwen4 artifact".into(),
        ));
    }
    let section = read_artifact_section_from(&mut file).map_err(|error| StartError::Tokenizer(error.to_string()))?;
    let tokenizer = tokenizer_for_family(family, &section)?;
    let pending = match family {
        ModelFamily::DenseV2 => {
            let (owner, ready) = EngineRuntime::start_composite_with_images(
                settings,
                library,
                close_timeout,
                Composite::default(),
                images,
            );
            Pending::Dense(DensePending {
                owner: Some(owner),
                ready,
            })
        }
        ModelFamily::FlashNextV3 | ModelFamily::Qwen4MoeV3 => {
            let (owner, ready) = start_flash(settings, library, close_timeout);
            Pending::Flash(FlashPending {
                owner: Some(owner),
                ready,
            })
        }
    };
    Ok(EngineStarting {
        pending,
        tokenizer,
        settings: settings.clone(),
        _artifact_guard: artifact_guard,
    })
}

fn tokenizer_for_family(family: ModelFamily, section: &TokenizerSection) -> Result<Tokenizer, StartError> {
    match family {
        ModelFamily::Qwen4MoeV3 => {
            Tokenizer::from_qwen4_section(section).map_err(|error| StartError::Tokenizer(error.to_string()))
        }
        ModelFamily::DenseV2 | ModelFamily::FlashNextV3 => checked_tokenizer(section),
    }
}

/// The tokenizer of `section`, once its chat template passes the fragment check and every control token the
/// rendering emits encodes as one added token.
fn checked_tokenizer(section: &TokenizerSection) -> Result<Tokenizer, StartError> {
    let tokenizer = Tokenizer::from_section(section).map_err(|error| StartError::Tokenizer(error.to_string()))?;
    let source = chat_template(section).map_err(|error| StartError::Template(error.to_string()))?;
    check_template_source(source).map_err(|error| StartError::Template(error.to_string()))?;
    for token in CONTROL_TOKENS {
        let id = tokenizer.control_token_id(token);
        let encoded = tokenizer
            .encode(token)
            .map_err(|error| StartError::Template(format!("{token} does not encode: {error}")))?;
        if id.is_none() || encoded.as_slice() != id.as_slice() {
            return Err(StartError::Template(format!(
                "the tokenizer does not encode {token} as one added token"
            )));
        }
    }
    Ok(tokenizer)
}

impl Debug for EngineStarting {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("EngineStarting").finish_non_exhaustive()
    }
}

impl Debug for EngineHost {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        out.debug_struct("EngineHost")
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

impl EngineStarting {
    /// The loaded engine, or this still loading (`Err`), without waiting.
    pub fn ready(self) -> Result<Result<EngineHost, StartError>, Box<EngineStarting>> {
        match self.pending.take() {
            Some(arrival) => Ok(self.host(arrival)),
            None => Err(Box::new(self)),
        }
    }

    /// Waits up to `limit` for the engine, on the caller's own thread: the one wait of a start. An engine that is not
    /// ready by then is stopped.
    pub fn wait(mut self, limit: Duration) -> Result<EngineHost, StartError> {
        match self.pending.wait(limit) {
            Some(arrival) => self.host(arrival),
            None => {
                // It may have finished just now: what is loaded is freed through the owner. Otherwise the start is
                // marked abandoned, so that a runtime arriving later is freed by its arrival, and the owner's drop
                // closes the lattice.
                self.pending.abandon();
                Err(StartError::Engine(format!(
                    "the engine was not ready within {} s",
                    limit.as_secs()
                )))
            }
        }
    }

    fn host(self, arrival: Arrival) -> Result<EngineHost, StartError> {
        match arrival {
            Arrival::Dense(loaded) => self.dense_host(loaded),
            Arrival::Flash(loaded) => self.flash_host(loaded),
        }
    }

    /// The artifact's file name, which the engine reports.
    fn artifact_name(&self) -> Option<String> {
        self.settings
            .model
            .artifact
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
    }

    fn dense_host(mut self, loaded: Result<Arc<EngineRuntime>, EngineError>) -> Result<EngineHost, StartError> {
        let runtime = match loaded {
            Ok(runtime) => runtime,
            // Nothing was loaded; the owner's drop closes what started.
            Err(error) => return Err(StartError::from(error)),
        };
        let Some(owner) = self.pending.owner() else {
            return Err(StartError::Engine("the engine's owner is gone".to_owned()));
        };
        let plan = runtime.plan();
        let context_length = plan.max_context_tokens.min(runtime.config().max_position_embeddings);
        let sink = Arc::new(QueueIngestSink::new());
        if let Err(error) = runtime.lattice().add_upstream(sink.delegate()) {
            if let Err(stop) = owner.shutdown(runtime) {
                log::error!("stopping the engine that did not start failed: {stop}");
            }
            return Err(StartError::Engine(format!("the lattice takes no backend: {error:?}")));
        }
        let engine = Arc::new(RuntimeEngine {
            runtime: Arc::downgrade(&runtime),
            artifact: self.artifact_name(),
            context_length,
            vocabulary_size: runtime.config().vocab_size,
        });
        let backend = Arc::new(
            EngineBackend::new(engine, Arc::new(self.tokenizer), sink, self.settings.model.name.clone())
                .map_err(StartError::Engine)?,
        );
        Ok(EngineHost {
            held: Held::Dense { owner, runtime },
            backend,
        })
    }

    fn flash_host(mut self, loaded: Result<Box<FlashModel>, EngineError>) -> Result<EngineHost, StartError> {
        let model = match loaded {
            Ok(model) => model,
            // Nothing was loaded; the owner's drop closes what started.
            Err(error) => return Err(StartError::from(error)),
        };
        let Some(owner) = self.pending.owner() else {
            return Err(StartError::Engine("the engine's owner is gone".to_owned()));
        };
        let (runtime, owner) = FlashRuntime::over(*model, owner)?;
        let runtime = Arc::new(runtime);
        let sink = Arc::new(QueueIngestSink::new());
        if let Err(error) = runtime.lattice().add_upstream(sink.delegate()) {
            // Nothing runs on an engine that did not start: no window need bound its stop.
            if let Err(stop) = FlashRuntime::shutdown(runtime, owner, Duration::MAX) {
                log::error!("stopping the engine that did not start failed: {stop}");
            }
            return Err(StartError::Engine(format!("the lattice takes no backend: {error:?}")));
        }
        let engine = Arc::new(FlashServing {
            runtime: Arc::downgrade(&runtime),
            prefix_scope: runtime.trusted_prefix_scope(),
            artifact: self.artifact_name(),
            context_length: runtime.context_tokens(),
            vocabulary_size: runtime.vocabulary_size(),
        });
        let backend = EngineBackend::new(engine, Arc::new(self.tokenizer), sink, self.settings.model.name.clone());
        match backend {
            Ok(backend) => Ok(EngineHost {
                held: Held::Flash { owner, runtime },
                backend: Arc::new(backend),
            }),
            Err(error) => {
                if let Err(stop) = FlashRuntime::shutdown(runtime, owner, Duration::MAX) {
                    log::error!("stopping the engine that did not start failed: {stop}");
                }
                Err(StartError::Engine(error))
            }
        }
    }
}

/// What a running engine is held by, per family.
enum Held {
    Dense {
        owner: RuntimeOwner,
        runtime: Arc<EngineRuntime>,
    },
    Flash {
        owner: RuntimeOwner,
        runtime: Arc<FlashRuntime>,
    },
}

/// A running engine: its backend, its lattice (the server runs on it too) and the means to stop it.
pub struct EngineHost {
    held: Held,
    backend: Arc<EngineBackend>,
}

impl EngineHost {
    /// The backend the server answers with.
    pub fn backend(&self) -> Arc<EngineBackend> {
        Arc::clone(&self.backend)
    }

    /// The dense runtime itself, for what the backend does not offer (a direct generation, a snapshot); `None` for a
    /// Flash-Next engine. Do not keep the handle: [`shutdown`](EngineHost::shutdown) needs the last one.
    pub fn runtime(&self) -> Option<&Arc<EngineRuntime>> {
        match &self.held {
            Held::Dense { runtime, .. } => Some(runtime),
            Held::Flash { .. } => None,
        }
    }

    /// The engine's lattice: the server's frames run here.
    pub fn lattice(&self) -> &Arc<ControlPlaneLattice> {
        match &self.held {
            Held::Dense { runtime, .. } => runtime.lattice(),
            Held::Flash { runtime, .. } => runtime.lattice(),
        }
    }

    /// Stops the engine within `window`: the backend admits nothing more, then the layers close from the top down, every
    /// wait ending at the window and what has not ended by then forced, and the device memory is freed. The memory is
    /// kept, and the error says why, only when the device may still be using it. Call it on the thread that started the
    /// engine, after the server has stopped and no generation runs.
    pub fn shutdown(self, window: Duration) -> Result<(), StartError> {
        self.backend.close();
        match self.held {
            Held::Dense { owner, runtime } => owner.shutdown_within(runtime, window).map_err(closing),
            Held::Flash { owner, runtime } => FlashRuntime::shutdown(runtime, owner, window).map_err(closing),
        }
    }

    /// Uses the server's existing shutdown deadline while keeping its original window for Flash error reports.
    pub fn shutdown_by(self, deadline: Instant, window: Duration) -> Result<(), StartError> {
        let Held::Flash { owner, runtime } = self.held else {
            return self.shutdown(deadline.saturating_duration_since(Instant::now()));
        };
        self.backend.close();
        FlashRuntime::shutdown_by(runtime, owner, deadline, window).map_err(closing)
    }

    /// Stops the engine at once, from the bottom up: the lattice closes, then each layer drops what it holds, and the
    /// device memory is freed unless the device may still be using it (the error says why). Call it as
    /// [`shutdown`](EngineHost::shutdown) is called.
    pub fn shutdown_forced(self) -> Result<(), StartError> {
        self.backend.close();
        match self.held {
            Held::Dense { owner, runtime } => owner.shutdown_forced(runtime).map_err(closing),
            Held::Flash { owner, runtime } => FlashRuntime::shutdown_forced(runtime, owner).map_err(closing),
        }
    }
}

/// A close's error: the engine's reason, named as the close's.
fn closing(error: EngineError) -> StartError {
    StartError::Close(error.to_string())
}

/// Starts the engine and waits up to `limit` for it: [`begin_start`] and [`EngineStarting::wait`].
pub fn start(
    settings: &Settings,
    library: &Path,
    limit: Duration,
    close_timeout: Option<Duration>,
) -> Result<EngineHost, StartError> {
    begin_start(settings, library, close_timeout)?.wait(limit)
}

/// [`start`] with prebuilt kernel images ([`begin_start_with_images`]).
pub fn start_with_images(
    settings: &Settings,
    library: &Path,
    limit: Duration,
    close_timeout: Option<Duration>,
    images: Option<KernelImages>,
) -> Result<EngineHost, StartError> {
    begin_start_with_images(settings, library, close_timeout, images)?.wait(limit)
}

/// The engine's counters as the metrics page reports them.
fn prefix_report(stats: PrefixCacheStats) -> PrefixCacheReport {
    PrefixCacheReport {
        lookups: stats.lookups,
        hits: stats.hits,
        restored_tokens: stats.restored_tokens,
        captures: stats.captures,
        skipped: stats.skipped,
        failed: stats.failed,
        evictions: stats.evictions,
        restores: stats.restores,
        capture_nanos: stats.capture_nanos,
        restore_nanos: stats.restore_nanos,
        nodes: stats.nodes,
        used_bytes: stats.used_bytes,
        capacity_bytes: stats.capacity_bytes,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine_backend/start.rs"]
mod tests;

/// Proof runs on the real Flash-Next artifact through the server's engine path: [`begin_start`] dispatches on the
/// artifact's family, and the request carries the stop tokens the backend's codec gives (the test builds the rest itself).
#[cfg(test)]
#[allow(clippy::print_stdout, reason = "a proof run reports what it generated")]
#[path = "../../tests/unit/engine_backend/start/flash_device.rs"]
mod flash_device;
