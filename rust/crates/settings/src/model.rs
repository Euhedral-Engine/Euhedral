//! The settings the engine reads, one struct per group of `config/euhedral.example.yaml`.
//!
//! A value that is always present has its default here. A value the YAML may leave as `auto` is an [`Auto`]: the
//! settings crate only represents `auto`; the engine computes the value at run time.

use std::net::{IpAddr, Ipv6Addr};
use std::ops::RangeInclusive;
use std::path::PathBuf;
use std::time::Duration;

use crate::single_term::SingleTermMask;
use crate::sizes::ByteSize;

/// A setting that is a value or `auto`, which the engine resolves at run time from the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Auto<T> {
    /// Computed at run time.
    Auto,
    /// Given in the file or the environment.
    Value(T),
}

// Derived, it would require `T: Default`; `auto` needs no value.
#[allow(clippy::derivable_impls)]
impl<T> Default for Auto<T> {
    fn default() -> Self {
        Self::Auto
    }
}

impl<T> Auto<T> {
    /// The given value, or `None` for `auto`.
    pub fn value(&self) -> Option<&T> {
        match self {
            Self::Auto => None,
            Self::Value(value) => Some(value),
        }
    }

    /// The given value, or `None` for `auto`.
    pub fn into_value(self) -> Option<T> {
        match self {
            Self::Auto => None,
            Self::Value(value) => Some(value),
        }
    }

    /// Whether the value is left to run time.
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}

/// Every deployer setting, read once at startup.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    /// The model to serve.
    pub model: ModelSettings,
    /// Companion for the supported Qwen4 INT8 output head (`model.qwen4-int8-output-head`).
    pub qwen4_int8_output_head: Option<PathBuf>,
    /// Optional lossless Qwen4 expert bank companion.
    pub qwen4_compact_expert_bank: Option<PathBuf>,
    /// Sampling for the fields a request leaves out.
    pub sampling: SamplingSettings,
    /// The HTTP server.
    pub server: ServerSettings,
    /// The context a sequence may hold.
    pub context: ContextSettings,
    /// The prompt prefix cache.
    pub prefix_cache: PrefixCacheSettings,
    /// Whether the Flash server may share one prompt checkpoint within its trusted lifetime.
    pub flash_prefix_single_tenant: bool,
    /// Whether the load drafts.
    pub speculation: SpeculationSettings,
    /// How sequences share passes.
    pub batching: BatchingSettings,
    /// Memory limits and where layers run.
    pub memory: MemorySettings,
    /// CPUs and native files.
    pub host: HostSettings,
    /// Kernel thresholds.
    pub kernels: KernelSettings,
}

impl Settings {
    /// The defaults of every optional key, serving `model`.
    pub fn with_model(model: ModelSettings) -> Self {
        Self {
            model,
            qwen4_int8_output_head: None,
            qwen4_compact_expert_bank: None,
            sampling: SamplingSettings::default(),
            server: ServerSettings::default(),
            context: ContextSettings::default(),
            prefix_cache: PrefixCacheSettings::default(),
            flash_prefix_single_tenant: false,
            speculation: SpeculationSettings::default(),
            batching: BatchingSettings::default(),
            memory: MemorySettings::default(),
            host: HostSettings::default(),
            kernels: KernelSettings::default(),
        }
    }
}

/// The model to serve (`model`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelSettings {
    /// The model artifact file.
    pub artifact: PathBuf,
    /// The model name clients send as `model`.
    pub name: String,
}

/// Sampling for the fields a request leaves out (`sampling`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingSettings {
    /// Softmax temperature; 0 is greedy decoding.
    pub temperature: f32,
    /// The most likely tokens kept; 0 keeps every token.
    pub top_k: u32,
    /// The probability mass kept, above 0 and at most 1.
    pub top_p: f32,
}

impl Default for SamplingSettings {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
        }
    }
}

/// The HTTP server (`server`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServerSettings {
    /// The address to listen on; the unspecified IPv6 address `::` listens on every interface, both families where the
    /// host has IPv6.
    pub host: IpAddr,
    /// The port to listen on.
    pub port: u16,
    /// How long a stop lets the requests in flight finish and the engine close, counted from the stop request. After it the
    /// remaining connections are killed and the engine closes by force.
    pub shutdown_timeout: Duration,
    /// Limits on one request.
    pub requests: RequestSettings,
}

impl Default for ServerSettings {
    fn default() -> Self {
        Self {
            host: IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            port: 1738,
            shutdown_timeout: Duration::from_secs(10),
            requests: RequestSettings::default(),
        }
    }
}

/// Limits on one request (`server.requests`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestSettings {
    /// Tokens generated when a request names no limit.
    pub default_max_tokens: u32,
    /// Requests waiting for the engine before new ones are refused; 0 rejects any request that would wait.
    pub max_queued: u32,
    /// Largest request body.
    pub max_body_size: ByteSize,
    /// Longest a request may run.
    pub timeout: Duration,
    /// Most bytes of a streamed reply the server holds unsent for one client; a client whose stream fills it is
    /// dropped. `auto` is no cap.
    pub max_stream_buffer: Auto<ByteSize>,
}

impl Default for RequestSettings {
    fn default() -> Self {
        Self {
            default_max_tokens: 4096,
            max_queued: 16,
            max_body_size: ByteSize::mib(1),
            timeout: Duration::from_secs(30 * 60),
            max_stream_buffer: Auto::Auto,
        }
    }
}

/// The format a sequence's key/value cache is stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    /// 4-bit floating point with block scales.
    Nvfp4,
    /// 8-bit floating point (E4M3) with a power-of-two scale per 16 values.
    Fp8,
    /// 16-bit brain floating point.
    Bf16,
}

/// The context a sequence may hold (`context`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSettings {
    /// Longest context of one sequence.
    pub max_tokens: u32,
    /// Format of the key/value cache; `auto` is the artifact's.
    pub kv_cache_format: Auto<KvFormat>,
    /// Tokens of a sequence kept on the GPU before its cache spills to the host.
    pub kv_cache_on_gpu_tokens: u32,
}

impl Default for ContextSettings {
    fn default() -> Self {
        Self {
            max_tokens: 32768,
            kv_cache_format: Auto::Auto,
            kv_cache_on_gpu_tokens: 65536,
        }
    }
}

/// The prompt prefix cache (`prefix-cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixCacheSettings {
    /// Pinned host memory for dense checkpoints, or the device capacity limit for an enabled Flash checkpoint.
    pub size: ByteSize,
    /// Tokens between stored checkpoints; a positive multiple of 512.
    pub checkpoint_tokens: u32,
    /// The most bytes one copy between a sequence's buffers and the cache's host arena moves; a checkpoint is copied in
    /// pieces of at most this size, so a long copy never holds a transfer lane for its whole length.
    pub copy_piece_bytes: ByteSize,
}

impl Default for PrefixCacheSettings {
    fn default() -> Self {
        Self {
            size: ByteSize::gib(4),
            checkpoint_tokens: 2048,
            copy_piece_bytes: ByteSize::mib(16),
        }
    }
}

/// Whether the load drafts tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpeculationMode {
    /// Drafts with the drafter the artifact carries; DFlash2 when it carries one, else MTP.
    #[default]
    Artifact,
    /// Drafts with the MTP layer and draft head; the load is refused when the artifact lacks them, and a DFlash2
    /// drafter the artifact also carries is not loaded.
    Mtp,
    /// Drafts with the DFlash2 drafter; the load is refused when the artifact lacks it.
    Dflash2,
    /// Never drafts: the load takes no draft layer, draft head or draft state.
    None,
}

/// Speculative decoding (`speculation`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculationSettings {
    /// Whether the engine drafts; a run that only scores given tokens sets `none` to keep the memory.
    pub mode: SpeculationMode,
}

/// How sequences share passes (`batching`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BatchingSettings {
    /// Sequences held at once; 0 holds as many as fit.
    pub max_sequences: u32,
    /// Sequences in one shared decode or verification pass; `auto` is no bound.
    pub max_sequences_per_pass: Auto<u32>,
    /// Rows in one shared pass; `auto` is `prefill_chunk_tokens`.
    pub max_tokens_per_pass: Auto<u32>,
    /// Rows of the longest prefill chunk. The dense plan resolves `auto` to a power of two of at least 512.
    /// Flash-Next can use spare device space for page-aligned chunks with a fully resident expert bank.
    pub prefill_chunk_tokens: Auto<u32>,
    /// Rows of one step of a teacher-forced run that takes several rows at a time; every sequence is sized to verify
    /// that many rows. 0 (or 1) keeps teacher-forced runs at one row a step and sizes nothing for them.
    pub forced_rows: u32,
}

impl Default for BatchingSettings {
    fn default() -> Self {
        Self {
            max_sequences: 1,
            max_sequences_per_pass: Auto::Auto,
            max_tokens_per_pass: Auto::Auto,
            prefill_chunk_tokens: Auto::Auto,
            forced_rows: 0,
        }
    }
}

/// Memory the engine may use (`memory`). An `auto` limit is resolved at run time from the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemorySettings {
    /// Host memory the engine may use; 0 leaves no RAM tier.
    pub host_limit: Auto<ByteSize>,
    /// Pinned host memory for host-backed weights.
    pub host_weights_limit: Auto<ByteSize>,
    /// Host memory kept for the system when the budget is derived from what the machine can spare; `auto` is the
    /// larger of 4 GiB and 10% of it. 0 keeps none.
    pub host_margin: Auto<ByteSize>,
    /// Pinned staging slots for weights that stream through the host; `auto` is 4.
    pub staging_slots: Auto<u32>,
    /// Pinned window slots the artifact is read into for weights that stay on disk; `auto` is twice `staging_slots`.
    pub disk_window_slots: Auto<u32>,
    /// The most bytes one piece of a read of the artifact moves, for weights that stay on disk; `auto` reads each slot
    /// whole. A multiple of 4 KiB, at most what the I/O ring allows (the engine checks that bound).
    pub disk_read_piece: Auto<ByteSize>,
    /// Device memory the engine may use; `auto` is what is free.
    pub gpu_limit: Auto<ByteSize>,
    /// Device memory left for other programs.
    pub gpu_reserve: ByteSize,
    /// Device memory the dense model's plan keeps beside the weights and the cache for the first sequence's state, the
    /// workspaces and the kernel modules; `auto` is 1280 MiB.
    pub runtime_reserve: Auto<ByteSize>,
    /// Device memory the plan keeps above what the workspace, the decode scratch, the first sequence's state and the
    /// MTP cache need, for what the driver takes after the plan is admitted: the code and the local memory of the
    /// kernels, loaded when each is first launched. Counted only where the demand raises the reserve; below that the
    /// reserve's own slack pays for it. `auto` is 320 MiB.
    pub runtime_headroom: Auto<ByteSize>,
    /// Released pinned buffers kept for reuse.
    pub pinned_buffer_pool: Auto<ByteSize>,
    /// Streaming of weights from disk.
    pub weight_streaming: WeightStreamingSettings,
    /// Layers whose weights stay in host memory.
    pub host_layers: HostLayersSettings,
}

impl Default for MemorySettings {
    fn default() -> Self {
        Self {
            host_limit: Auto::Auto,
            host_weights_limit: Auto::Auto,
            host_margin: Auto::Auto,
            staging_slots: Auto::Auto,
            disk_window_slots: Auto::Auto,
            disk_read_piece: Auto::Auto,
            gpu_limit: Auto::Auto,
            gpu_reserve: ByteSize::mib(700),
            runtime_reserve: Auto::Auto,
            runtime_headroom: Auto::Auto,
            pinned_buffer_pool: Auto::Auto,
            weight_streaming: WeightStreamingSettings::default(),
            host_layers: HostLayersSettings::default(),
        }
    }
}

/// Where calibrated single-row Qwen4 expert routing runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Qwen4ExpertRouting {
    #[default]
    Host,
    DeviceIfResident,
}

/// Streaming of weights from disk (`memory.weight-streaming`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightStreamingSettings {
    /// Artifact records read at once.
    pub concurrent_reads: u32,
    /// Parts one record read is split into.
    pub read_split: u32,
    /// CUDA streams copying expert weights to the GPU.
    pub copy_streams: u32,
    /// GPU streams a step runs on.
    pub gpu_streams: u32,
    /// Opt-in to device routing when the complete calibrated bank can stay resident.
    pub qwen4_expert_routing: Qwen4ExpertRouting,
}

impl Default for WeightStreamingSettings {
    fn default() -> Self {
        Self {
            concurrent_reads: 8,
            read_split: 1,
            copy_streams: 4,
            gpu_streams: 2,
            qwen4_expert_routing: Qwen4ExpertRouting::Host,
        }
    }
}

/// Where a layer whose weights live in host memory is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostLayerCompute {
    /// On the CPU, reading the weights in place.
    Cpu,
    /// On the GPU, with the weights streamed over PCIe.
    Stream,
}

/// Layers whose weights stay in host memory (`memory.host-layers`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostLayersSettings {
    /// Where host-resident layers are computed; `auto` is chosen at run time.
    pub compute: Auto<HostLayerCompute>,
    /// Rows of one CPU GEMV chunk; `auto` is sized at run time from the cache and the row's byte size.
    pub gemv_rows: Auto<u32>,
    /// Staging slots for prefill of host-resident layers; `auto` is sized at run time.
    pub prefill_slots: Auto<u32>,
}

/// A list of processor IDs and inclusive ranges, such as `2-5,8`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuList(Vec<RangeInclusive<u32>>);

impl CpuList {
    /// Parses comma-separated processor IDs and ranges such as `2-5,8`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let invalid = || format!("must be a CPU list such as 2-5,8: {text}");
        let mut ranges = Vec::new();
        for part in text.split(',') {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            let number = |digits: &str| {
                if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(invalid());
                }
                digits.parse::<u32>().map_err(|_| invalid())
            };
            let (first, last) = (number(first)?, number(last)?);
            if last < first {
                return Err(invalid());
            }
            ranges.push(first..=last);
        }
        Ok(Self(ranges))
    }

    /// The ranges as written, in order.
    pub fn ranges(&self) -> &[RangeInclusive<u32>] {
        &self.0
    }

    /// Every listed processor ID, in the order written.
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().flat_map(|range| range.clone())
    }
}

/// The host CPUs and files the engine uses (`host`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostSettings {
    /// The CPUs workers run on; `auto` is all of them.
    pub cpus: Auto<CpuList>,
    /// Workers taking host work at once.
    pub task_parallelism: u32,
    /// The most frames a lattice worker takes from its cache at once; `auto` is the runtime's default. 1 or 2 makes the
    /// workers poll their caches one frame at a time, so that other workers can steal what waits behind a heavy frame.
    pub max_batch_size: Auto<u32>,
    /// Where native files are unpacked; `auto` is the user's cache directory.
    pub native_cache: Auto<PathBuf>,
    /// The most bytes one read and write of a file copy moves (the quantization tools copy an artifact in pieces this
    /// size).
    pub copy_chunk_bytes: ByteSize,
}

impl Default for HostSettings {
    fn default() -> Self {
        Self {
            cpus: Auto::Auto,
            task_parallelism: 8,
            max_batch_size: Auto::Auto,
            native_cache: Auto::Auto,
            copy_chunk_bytes: ByteSize::mib(16),
        }
    }
}

/// The kernel of a prompt's Gated DeltaNet recurrence (`kernels.gdn-prompt-recurrence`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GdnPromptRecurrence {
    /// The row kernels: one serial step per row.
    Rows,
    /// The chunked kernels: one serial step per 16 rows. A prompt launch starts on the 16-row grid, so a stated prefill
    /// chunk is a multiple of 16.
    #[default]
    Chunked,
}

/// The warps per block of the chunked recurrence: only 1, 2, 4 or 8 exist, so a value of this type is one the launch
/// takes. It changes placement only, never a result.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChunkedWarps {
    /// One warp.
    One,
    /// Two warps.
    Two,
    /// Four warps (the default).
    #[default]
    Four,
    /// Eight warps.
    Eight,
}

impl ChunkedWarps {
    /// The warps per block, one of 1, 2, 4 or 8.
    pub const fn get(self) -> u32 {
        match self {
            Self::One => 1,
            Self::Two => 2,
            Self::Four => 4,
            Self::Eight => 8,
        }
    }

    /// The type of `warps`, or `None` when it is not 1, 2, 4 or 8.
    pub const fn new(warps: u32) -> Option<Self> {
        match warps {
            1 => Some(Self::One),
            2 => Some(Self::Two),
            4 => Some(Self::Four),
            8 => Some(Self::Eight),
            _ => None,
        }
    }
}

/// Kernel thresholds (`kernels`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelSettings {
    /// Slices of the output pass of a one-row RMS norm (a decode step); `auto` is 40 on every card, the value chosen with the
    /// sliced kernel; 1 to 65535.
    pub rms_norm_decode_slices: Auto<u32>,
    /// The fewest keys at which the fused verifier kernel serves each count of verified rows; `auto` is the table
    /// measured on an RTX 5070 Ti.
    pub fused_verify_from: Auto<FusedVerifyFrom>,
    /// The NVFP4 linears whose prompt rows quantize their activations to one term; the default selects none. It
    /// changes the numerics, so the generated tokens, of a prompt.
    pub nvfp4_single_term: SingleTermMask,
    /// The kernel of a prompt's Gated DeltaNet recurrence; `auto` is `chunked` for the dense engine and `rows` for
    /// Flash-Next, which has no other. The route changes the prompt's numerics, so the tokens it generates, and holds
    /// for the whole process. Read it through [`KernelSettings::prompt_recurrence`].
    pub gdn_prompt_recurrence: Auto<GdnPromptRecurrence>,
    /// The warps per block of the chunked recurrence: 1, 2, 4 or 8. It changes placement only, never a result.
    pub gdn_chunked_warps: ChunkedWarps,
    /// The trellis kernels.
    pub trellis: TrellisKernelSettings,
    /// The CUDA graphs of captured quanta.
    pub graphs: GraphKernelSettings,
    /// The runtime compilation of kernel sources.
    pub compile: CompileKernelSettings,
}

impl KernelSettings {
    /// The recurrence route of the dense engine's prompts: the stated route, or `chunked` for `auto`.
    pub fn prompt_recurrence(&self) -> GdnPromptRecurrence {
        match self.gdn_prompt_recurrence {
            Auto::Auto => GdnPromptRecurrence::Chunked,
            Auto::Value(route) => route,
        }
    }
}

/// How many verified-row counts [`FusedVerifyFrom`] covers: 0 to 8.
pub const FUSED_VERIFY_ROWS: usize = 9;

/// The fewest keys at which the fused verifier kernel beats its row twins, by verified rows 0 to 8
/// (`kernels.fused-verify-from`); [`u32::MAX`] is never.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedVerifyFrom(pub [u32; FUSED_VERIFY_ROWS]);

impl FusedVerifyFrom {
    /// Parses nine comma-separated key counts, each a whole number from 1 or `never`.
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut keys = [u32::MAX; FUSED_VERIFY_ROWS];
        let mut count = 0;
        for part in text.split(',') {
            let part = part.trim();
            let value = if part.eq_ignore_ascii_case("never") {
                u32::MAX
            } else {
                part.parse::<u32>()
                    .ok()
                    .filter(|&value| value >= 1)
                    .ok_or_else(|| format!("each entry must be a whole number from 1 or never: {text}"))?
            };
            if count == FUSED_VERIFY_ROWS {
                return Err(format!(
                    "must list {FUSED_VERIFY_ROWS} entries, for 0 to 8 verified rows: {text}"
                ));
            }
            keys[count] = value;
            count += 1;
        }
        if count != FUSED_VERIFY_ROWS {
            return Err(format!(
                "must list {FUSED_VERIFY_ROWS} entries, for 0 to 8 verified rows: {text}"
            ));
        }
        Ok(Self(keys))
    }
}

/// The runtime compilation of kernel sources (`kernels.compile`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileKernelSettings {
    /// Stack of the thread that compiles a kernel module; the compiler recurses deeply on the largest modules.
    pub stack: ByteSize,
}

impl Default for CompileKernelSettings {
    fn default() -> Self {
        Self {
            stack: ByteSize::mib(256),
        }
    }
}

/// The CUDA graphs of captured quanta (`kernels.graphs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphKernelSettings {
    /// A positive value permits one capture per eligible resident Qwen4 GDN layer.
    /// Dense graphs a sequence keeps for each capturable view (decode, verification, draft), counted together: the sequence's
    /// cache holds this many times the number of views, and when it is full the graph used least recently is
    /// released, whichever view it belongs to. The default 0 captures nothing: every quantum runs stage by stage.
    pub captures_per_view: u32,
}

/// The fewest rows of a launch kept on the tensor-core route.
pub const MIN_TENSOR_CORE_ROWS: u32 = 8;

/// Trellis kernel thresholds (`kernels.trellis`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrellisKernelSettings {
    /// Most rows of a non-verification launch kept on the tensor-core route; at least [`MIN_TENSOR_CORE_ROWS`].
    pub tensor_core_max_tokens: u32,
    /// Thread blocks the K split aims for; `auto` is 8 per streaming multiprocessor.
    pub target_blocks: Auto<u32>,
    /// Fewest rows for blocks that run every K split of their columns themselves.
    pub whole_k_min_tokens: u32,
    /// Fewest rows for blocks of 64 rows instead of 32.
    pub wide_block_min_tokens: u32,
}

impl Default for TrellisKernelSettings {
    fn default() -> Self {
        Self {
            tensor_core_max_tokens: 512,
            target_blocks: Auto::Auto,
            whole_k_min_tokens: 64,
            wide_block_min_tokens: 128,
        }
    }
}
