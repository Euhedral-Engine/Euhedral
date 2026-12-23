//! The reduced model of the rig tests on a card: the first four layers of the RCO artifact (three GDN layers and one
//! full-attention layer), its MTP layer, heads and embedding, loaded object by object from the artifact named by
//! `euhedral.qwen.rco-artifact`, with the lanes, the lattice, the plan and the workspace the quanta of a test run on.
//! A test holds the card (`common::card`, or `common::light` beside the others of its kind) until its world is gone.

#![allow(dead_code, reason = "each test file uses some of these helpers")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test helper: a failed unwrap is the failure"
)]

use crate::common;
use crate::linear_gpu::Artifact;
use crate::typed::{self, Typed};

use crate::linear_gpu::Trellis;

use std::collections::HashMap;
use std::fmt::Display;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use euhedral_gpu::cuda::CudaQueue;
use euhedral_graph::{LanePool, Marker};
use euhedral_inference_cuda::released::ReleasedBuffers;
use euhedral_inference_cuda::{CudaLibrary, DeviceBuffer, LaneOps, PinnedPool};
use euhedral_inference_engine::plan::{Formats, Plan, WeightLookup};
use euhedral_inference_engine::runtime::GraphSeat;
use euhedral_inference_engine::stages::LaneTable;
use euhedral_inference_engine::stages::sampling::SelectionPool;
use euhedral_inference_engine::state::SequenceState;
use euhedral_inference_model::config::{LayerKind, ModelConfig};
use euhedral_inference_model::formats::{Nvfp4Linear, TrellisLinear};
use euhedral_inference_model::residency::nvfp4_layout as nvfp4;
use euhedral_inference_model::residency::planner::{ResidencyPlan, plan as residency_plan};
use euhedral_inference_model::state::SequenceDevice;
use euhedral_inference_model::state::attention::AttentionScratch;
use euhedral_inference_model::state::gdn::GdnStates;
use euhedral_inference_model::state::kv::KvCache;
use euhedral_inference_model::weights::MTP_ATTENTION_PACK;
use euhedral_inference_model::weights::{LayerIndex, Residence, Role, WeightRef, object_key};
use euhedral_inference_model::workspace::Workspace;
use euhedral_inference_model::workspace_layout::WorkspaceRows;
use euhedral_inference_runtime::HostRuntime;
use euhedral_inference_settings::{Auto, GdnPromptRecurrence, KvFormat, Settings, TrellisKernelSettings};

/// Layers of the reduced model: the artifact's layers 0 to 3.
pub const LAYERS: usize = 4;

/// What a world fixes beyond the reduced model: the rows of a prompt chunk, the attention cache's format, the prompt
/// recurrence of the GDN layers, and the logits rows the workspace holds at least.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub chunk: u32,
    pub format: KvFormat,
    pub recurrence: Auto<GdnPromptRecurrence>,
    pub logits_rows: u64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            chunk: common::PREFILL_CHUNK,
            format: KvFormat::Nvfp4,
            recurrence: Auto::Auto,
            logits_rows: 0,
        }
    }
}

impl Options {
    /// The settings the planner and the kernels of a world read.
    fn settings(&self) -> Settings {
        let mut settings = common::settings(8192);
        settings.batching.prefill_chunk_tokens = Auto::Value(self.chunk);
        settings.context.kv_cache_format = Auto::Value(self.format);
        settings.kernels.gdn_prompt_recurrence = self.recurrence;
        settings
    }
}

pub fn library() -> Option<Arc<CudaLibrary>> {
    let path = test_support::require_property("euhedral.cuda.library")?;
    Some(CudaLibrary::load(&PathBuf::from(path)).expect("the CUDA library loads"))
}

pub fn rco_config() -> ModelConfig {
    common::config()
}

/// The reduced model's dimensions: the RCO model's first four layers.
pub fn reduced_config() -> Arc<ModelConfig> {
    let mut config = rco_config();
    config.layer_kinds.truncate(LAYERS);
    config.num_hidden_layers = LAYERS;
    assert_eq!(config.layer_kinds[3], LayerKind::FullAttention);
    Arc::new(config)
}

pub struct Described(HashMap<(LayerIndex, Role), WeightRef>);

impl WeightLookup for Described {
    fn weight(&self, layer: LayerIndex, role: Role) -> Option<&WeightRef> {
        self.0.get(&(layer, role))
    }
}

/// The reduced model's weights on the device, with the buffers they address.
pub struct Model {
    pub weights: Described,
    _buffers: Vec<DeviceBuffer>,
    _trellis: Vec<Trellis>,
}

pub fn upload(library: &Arc<CudaLibrary>, bytes: &[u8]) -> DeviceBuffer {
    let buffer = DeviceBuffer::alloc(library, bytes.len().max(256)).unwrap();
    buffer.copy_from_host(0, bytes).unwrap();
    buffer
}

/// Loads the objects of the first `LAYERS` layers, the globals and the MTP layer from the artifact.
fn load_model(artifact: &mut Artifact, library: &Arc<CudaLibrary>) -> Model {
    let names: Vec<String> = artifact
        .table()
        .entries()
        .iter()
        .map(|entry| entry.name().to_string())
        .collect();
    let mut weights = HashMap::new();
    let mut buffers = Vec::new();
    let mut trellis = Vec::new();
    for name in names {
        if let Some(rest) = name.strip_prefix("text/layers/") {
            let layer: usize = rest.split('/').next().unwrap().parse().unwrap();
            if layer >= LAYERS {
                continue;
            }
        }
        if name == MTP_ATTENTION_PACK {
            let entry = artifact.table().get(&name).unwrap();
            let (shape, dtype, format, layout) =
                (entry.shape().to_vec(), entry.dtype(), entry.format(), entry.layout());
            let bytes = artifact.bytes(&name);
            let (rows, k) = (shape[0], shape[1]);
            let half = rows / 2;
            let code = nvfp4::row_code_bytes(k);
            let row_scale = nvfp4::row_scale_bytes(k, layout).unwrap();
            let trailer = nvfp4::trailer_bytes(layout).unwrap() as usize;
            for (index, half_name) in ["mtp/layer/attention/query_key", "mtp/layer/attention/gate_value"]
                .iter()
                .enumerate()
            {
                let first = index as u64 * half;
                let mut out = vec![0u8; nvfp4::byte_size(half, k, layout).unwrap() as usize];
                let (from, len) = ((first * code) as usize, (half * code) as usize);
                out[..len].copy_from_slice(&bytes[from..from + len]);
                let from = (nvfp4::scale_offset(rows, k) + first * row_scale) as usize;
                let (to, len) = (nvfp4::scale_offset(half, k) as usize, (half * row_scale) as usize);
                out[to..to + len].copy_from_slice(&bytes[from..from + len]);
                let from = nvfp4::trailer_offset(rows, k, layout).unwrap() as usize;
                let to = nvfp4::trailer_offset(half, k, layout).unwrap() as usize;
                out[to..to + trailer].copy_from_slice(&bytes[from..from + trailer]);
                let buffer = upload(library, &out);
                let key = object_key(half_name, LAYERS).unwrap();
                weights.insert(
                    key,
                    WeightRef {
                        name: (*half_name).to_string(),
                        shape: vec![half, k],
                        dtype,
                        format,
                        layout,
                        ptr: buffer.ptr(),
                        bytes: out.len() as u64,
                        residence: Residence::Device,
                        trellis: None,
                    },
                );
                buffers.push(buffer);
            }
            continue;
        }
        let Some(key) = object_key(&name, LAYERS) else { continue };
        let entry = artifact.table().get(&name).unwrap();
        if entry.format() == euhedral_inference_edrl::WeightFormat::Trellis {
            let object = artifact.trellis(library, &name);
            weights.insert(key, object.weight.clone());
            trellis.push(object);
        } else {
            let (buffer, weight) = artifact.plain(library, &name);
            weights.insert(key, weight);
            buffers.push(buffer);
        }
    }
    library.synchronize().unwrap();
    Model {
        weights: Described(weights),
        _buffers: buffers,
        _trellis: trellis,
    }
}

/// The reduced model, loaded for the tests running now: its weights are read-only, so the worlds that exist together
/// read the same buffers (each test still owns its library, lanes, lattice and workspace). The last world to end frees
/// them, so the engines of the other tests find the card empty.
fn shared_model() -> Option<Arc<Model>> {
    static SHARED: Mutex<Weak<Model>> = Mutex::new(Weak::new());
    let mut shared = SHARED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(model) = shared.upgrade() {
        return Some(model);
    }
    let library = library()?;
    let mut artifact = Artifact::open()?;
    let model = Arc::new(load_model(&mut artifact, &library));
    *shared = Arc::downgrade(&model);
    Some(model)
}

/// A lattice, the lanes and the plan: what a test's quanta run on.
pub struct World {
    pub library: Arc<CudaLibrary>,
    pub config: Arc<ModelConfig>,
    pub residency: ResidencyPlan,
    /// The format of the attention caches of its sequences.
    pub format: KvFormat,
    pub plan: Arc<Plan>,
    /// The RustEE lanes: the stages' own, then the owner's for the reservations and the input records.
    pub typed: Typed,
    pub table: LaneTable,
    pub pool: Arc<LanePool>,
    pub seat: GraphSeat,
    pub workspace: Arc<Workspace>,
    pub pinned: Arc<PinnedPool>,
    pub released: Arc<ReleasedBuffers>,
    pub host: Arc<HostRuntime>,
    /// The weights the plan addresses: freed before the card is let go.
    _model: Arc<Model>,
}

impl World {
    /// A world of the default options, or `None` (with a message) on a machine without the library or the artifact.
    pub fn open() -> Option<World> {
        World::open_with(&Options::default())
    }

    /// A world under `options`; the caller holds the card (`common::card` or `common::light`) until the world is gone.
    pub fn open_with(options: &Options) -> Option<World> {
        let model = shared_model()?;
        let library = library()?;
        let config = reduced_config();
        let settings = options.settings();
        let residency = residency_plan(&rco_config(), &common::rco_table(), &settings, 15 << 30).unwrap();
        let formats = Formats::new(
            Arc::new(TrellisLinear::from_settings(
                &TrellisKernelSettings::default(),
                library.device().sm_count,
                residency.rows.rows as usize,
            )),
            Arc::new(Nvfp4Linear::new(&library)),
        );
        let plan = Arc::new(Plan::build(&config, &model.weights, &residency, &formats, None, None).unwrap());
        let width = plan.fan_out_width();
        // The graphs' lanes, then the owner's.
        let typed = Typed::plain_in(&library, width + 1, 8192, &settings);
        let table = typed.table.clone();
        let pool = Arc::clone(&typed.queues);
        let host = typed::host();
        let seat = typed.seat(&host);
        let nvfp4_native = residency
            .device
            .iter()
            .filter(|placement| placement.format == euhedral_inference_edrl::WeightFormat::Nvfp4)
            .filter_map(|placement| match placement.shape.as_slice() {
                [out, input] => {
                    Some(library.nvfp4_native_scratch_bytes(residency.rows.rows as u32, *input as u32, *out as u32))
                }
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let regions = [
            residency.scratch_bytes.max(nvfp4_native),
            residency.decode_scratch_bytes,
        ];
        let rows = WorkspaceRows {
            logits_rows: residency.rows.logits_rows.max(options.logits_rows),
            ..residency.rows
        };
        let workspace = Arc::new(Workspace::allocate(&library, &config, rows, &regions).unwrap());
        Some(World {
            _model: model,
            pinned: PinnedPool::new(&library, 64 << 20),
            released: Arc::new(ReleasedBuffers::new()),
            library,
            config,
            residency,
            format: options.format,
            plan,
            typed,
            table,
            pool,
            seat,
            workspace,
            host,
        })
    }

    pub fn close(self) {
        self.host.close();
        self.typed.sync();
    }

    /// The lane of the sequence's own submissions.
    pub fn owner(&self) -> &Arc<CudaQueue> {
        self.typed.lane(self.plan.fan_out_width() as u16)
    }

    /// Queues `work` as one submission of the owner's lane and returns its marker and what it made; nothing waits.
    pub fn submit_owner<T, E: Display>(&self, work: impl FnOnce(&mut dyn LaneOps) -> Result<T, E>) -> (T, Marker) {
        self.table.submit_ops(self.owner(), false, work).unwrap()
    }

    /// Runs `work` as a submission on the owner's lane, and waits for it.
    pub fn on_owner<T, E: Display>(&self, work: impl FnOnce(&mut dyn LaneOps) -> Result<T, E>) -> T {
        let (made, _) = self.submit_owner(work);
        self.typed.sync();
        made
    }

    /// Runs `call`, which uses the library's synchronous calls, as a submission of the owner's lane.
    pub fn on_owner_host<T>(&self, call: impl FnOnce() -> T) -> T {
        let (made, _) = self.table.submit_host(self.owner(), call).unwrap();
        self.typed.sync();
        made
    }

    /// `bytes` bytes of `buffer` from `offset`.
    pub fn download(&self, buffer: &DeviceBuffer, offset: usize, bytes: usize) -> Vec<u8> {
        let mut host = vec![0u8; bytes];
        self.on_owner_host(|| buffer.copy_to_host(offset, &mut host)).unwrap();
        host
    }

    pub fn sequence(&self) -> SequenceState {
        let config = &self.config;
        let gdn = self.on_owner(|lane| {
            let verified = (1 + self.residency.draft_depth) as u64;
            GdnStates::allocate(&self.library, config, verified, lane)
        });
        let kv = |layers: usize| {
            KvCache::new(
                &self.library,
                &self.released,
                layers,
                config.kv_width() as u64,
                self.format,
                4096,
                0,
            )
            .unwrap()
        };
        // Prompt quanta take the folded attention: the scratch holds its state at the chunk's rows, as the engine's does.
        let scratch = AttentionScratch::allocate(&self.library, config, 8, true, self.residency.rows.rows)
            .and_then(|scratch| {
                scratch.with_prefill_partials(
                    &self.library,
                    config,
                    self.residency.rows.rows,
                    self.library.exact_numerics(),
                )
            })
            .unwrap();
        SequenceState::from_parts(
            kv(config.attention_layers()),
            Some(kv(1)),
            Arc::new(SequenceDevice { gdn, scratch }),
            SelectionPool::new(&self.library, 4, 8).unwrap(),
        )
    }
}
