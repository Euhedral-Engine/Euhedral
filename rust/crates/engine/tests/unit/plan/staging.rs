use std::collections::HashMap;
use std::io;

use super::super::builder::{WeightLookup, base_nodes};
use super::super::hazards::with_hazards;
use super::*;
use crate::plan::buffers::Access;
use crate::residency::disk::{DiskReader, ReadDone, ReadPort, ReadSpec};
use euhedral_inference_edrl::{TensorDataType, WeightFormat, WeightLayout};
use euhedral_inference_model::config::{LayerKind, ModelConfig};
use euhedral_inference_model::residency::offload::WindowGeometry;
use euhedral_inference_model::weights::{LayerIndex, Residence, Role, object_key};

const LAYERS: usize = 8;
const BYTES: u64 = 1000;
const SLOT_BYTES: u64 = 1024;

struct Lookup(HashMap<(LayerIndex, Role), WeightRef>);

impl WeightLookup for Lookup {
    fn weight(&self, layer: LayerIndex, role: Role) -> Option<&WeightRef> {
        self.0.get(&(layer, role))
    }
}

fn kinds() -> Vec<LayerKind> {
    (0..LAYERS)
        .map(|layer| {
            if layer % 4 == 3 {
                LayerKind::FullAttention
            } else {
                LayerKind::GatedDeltaNet
            }
        })
        .collect()
}

fn names() -> Vec<String> {
    let mut names: Vec<String> = ["token_embedding", "output_head", "final_norm"]
        .iter()
        .map(|name| format!("text/{name}"))
        .collect();
    for (layer, kind) in kinds().iter().enumerate() {
        let objects: &[&str] = match kind {
            LayerKind::GatedDeltaNet => &[
                "gdn/a_projection",
                "gdn/b_projection",
                "gdn/a_log",
                "gdn/dt_bias",
                "gdn/convolution",
                "gdn/query_key",
                "gdn/value_z",
                "gdn/output",
                "gdn/norm",
            ],
            LayerKind::FullAttention => &[
                "attention/query_key",
                "attention/gate_value",
                "attention/query_norm",
                "attention/key_norm",
                "attention/output",
            ],
        };
        for object in objects
            .iter()
            .chain(&["input_norm", "post_attention_norm", "mlp/gate_up", "mlp/down"])
        {
            names.push(format!("text/layers/{layer}/{object}"));
        }
    }
    names
}

/// Where the object at `index` of [`names`] is in the host arena, when it is held there.
fn offset_of(index: usize) -> u64 {
    4096 * index as u64
}

fn lookup(residence: impl Fn(&str, u64) -> Residence) -> Lookup {
    Lookup(
        names()
            .into_iter()
            .enumerate()
            .filter_map(|(index, name)| {
                let key = object_key(&name, LAYERS)?;
                Some((
                    key,
                    WeightRef {
                        residence: residence(&name, offset_of(index)),
                        name,
                        shape: vec![1, 1],
                        dtype: TensorDataType::Bf16,
                        format: WeightFormat::Nvfp4,
                        layout: WeightLayout::ContiguousLeV1,
                        ptr: DevicePtr::NULL,
                        bytes: BYTES,
                        trellis: None,
                    },
                ))
            })
            .collect(),
    )
}

fn config() -> ModelConfig {
    ModelConfig {
        vocab_size: 1,
        hidden_size: 1,
        num_hidden_layers: LAYERS,
        num_attention_heads: 1,
        num_key_value_heads: 1,
        attention_head_dim: 1,
        intermediate_size: 1,
        linear_num_key_heads: 1,
        linear_num_value_heads: 1,
        linear_key_head_dim: 1,
        linear_value_head_dim: 1,
        linear_conv_kernel_dim: 1,
        rms_norm_epsilon: 1.0,
        rope_theta: 1.0,
        partial_rotary_factor: 1.0,
        max_position_embeddings: 1,
        layer_kinds: kinds(),
        num_experts: 0,
        tie_word_embeddings: false,
        attention_output_gate: true,
        mtp_layer_count: 1,
        draft_depth: None,
        dflash2: None,
    }
}

fn ring(slots: usize) -> StagingRing {
    StagingRing {
        base: DevicePtr::NULL.offset(1 << 32),
        slots,
        slot_bytes: SLOT_BYTES,
    }
}

/// The nodes of a view over weights of which those whose name ends with one of `held` are in host memory and
/// those that end with one of `disk` are on disk.
fn base_of(held: &[&str], disk: &[&str]) -> Vec<Node> {
    let ends = |name: &str, suffixes: &[&str]| suffixes.iter().any(|suffix| name.ends_with(suffix));
    let lookup = lookup(|name, offset| {
        if ends(name, held) {
            Residence::Host { offset }
        } else if ends(name, disk) {
            Residence::Disk { file_offset: offset }
        } else if name.ends_with("token_embedding") || name.ends_with("output_head") {
            Residence::Mapped
        } else {
            Residence::Device
        }
    });
    base_nodes(&config(), &lookup, false).unwrap()
}

fn base() -> Vec<Node> {
    base_of(&[], &[])
}

fn staged_of(suffixes: &[&str], slots: usize) -> Vec<Node> {
    staged(&base_of(suffixes, &[]), None, &ring(slots), None)
        .unwrap()
        .unwrap()
}

/// The ids of the transfers and of the staged readers, in list order.
fn accessors(nodes: &[Node]) -> (Vec<usize>, Vec<usize>) {
    let mut transfers = Vec::new();
    let mut readers = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        match node.make {
            Make::Transfer { .. } => transfers.push(index),
            Make::Staged { .. } => readers.push(index),
            _ => {}
        }
    }
    (transfers, readers)
}

#[test]
fn an_empty_selection_stages_nothing() {
    // Objects read in place over the bus are not staged either.
    assert!(staged(&base(), None, &ring(3), None).unwrap().is_none());
    assert_eq!(first_held(&base()), None);
}

#[test]
fn the_consumer_reads_the_slot_its_transfer_wrote() {
    let slots = 3;
    let nodes = staged_of(&["/gdn/output", "/mlp/down"], slots);
    let ring = ring(slots);
    let (transfers, readers) = accessors(&nodes);
    // Six GDN layers' outputs and eight FFN downs.
    assert_eq!(readers.len(), 6 + LAYERS);
    assert_eq!(transfers.len(), readers.len(), "one transfer for each use");
    for (use_index, (&transfer, &reader)) in transfers.iter().zip(&readers).enumerate() {
        let slot = use_index % slots;
        let Make::Transfer {
            name,
            offset,
            bytes,
            slot: written,
            destination,
            ..
        } = &nodes[transfer].make
        else {
            unreachable!()
        };
        let Make::Staged { slot: read, inner } = &nodes[reader].make else {
            unreachable!()
        };
        let Make::Linear { weight, .. } = &**inner else {
            panic!("a staged use is a linear")
        };
        assert_eq!((*written, *read), (slot, slot), "use {use_index}");
        assert_eq!(*destination, ring.slot(slot));
        assert_eq!(
            weight.ptr,
            ring.slot(slot),
            "the consumer reads the slot its transfer writes"
        );
        assert_eq!(&weight.name, name);
        assert_eq!((*bytes, weight.bytes), (BYTES, BYTES));
        assert_eq!(
            *offset,
            offset_of(names().iter().position(|candidate| candidate == name).unwrap())
        );
        assert!(nodes[transfer].deps.is_empty(), "a transfer's edges are the slot's");
        assert!(nodes[reader].deps.contains(&transfer));
        assert!(transfer < reader);
        if use_index >= slots {
            assert!(
                readers[use_index - slots] < transfer,
                "a transfer is listed once the slot's last reader is"
            );
        } else {
            assert_eq!(
                transfer,
                1 + use_index,
                "the first transfers follow the view's first stage"
            );
        }
    }
    assert!(
        !matches!(nodes[0].make, Make::Transfer { .. }),
        "the first stage stays a root"
    );
}

#[test]
fn each_slot_is_a_workspace_buffer_whose_first_accessor_is_a_transfer_and_last_a_reader() {
    for slots in [1, 2, 3, 4] {
        let nodes = staged_of(&["/gdn/output", "/mlp/down"], slots);
        let access: Vec<Access> = nodes.iter().map(|node| node.make.access()).collect();
        for slot in 0..slots {
            let touching: Vec<usize> = (0..nodes.len())
                .filter(|&node| access[node].slot_read == Some(slot) || access[node].slot_write == Some(slot))
                .collect();
            let first = *touching.first().unwrap();
            let last = *touching.last().unwrap();
            assert!(
                access[first].slot_write.is_some(),
                "slot {slot}: the first accessor fills it"
            );
            assert!(
                access[last].slot_read.is_some(),
                "slot {slot}: the last accessor reads it"
            );
        }
    }
}

#[test]
fn a_transfer_follows_the_last_reader_of_its_slot_and_a_reader_its_transfer() {
    let slots = 2;
    let nodes = staged_of(&["/mlp/down"], slots);
    let access: Vec<Access> = nodes.iter().map(|node| node.make.access()).collect();
    let deps: Vec<Vec<usize>> = nodes.iter().map(|node| node.deps.clone()).collect();
    let regions = access
        .iter()
        .filter_map(|touched| touched.scratch)
        .max()
        .map_or(0, |region| region + 1);
    let edges = with_hazards(&access, &deps, regions, slots);
    let (transfers, readers) = accessors(&nodes);
    for (use_index, &transfer) in transfers.iter().enumerate() {
        if use_index < slots {
            assert!(
                edges[transfer].is_empty(),
                "the first transfer of a slot waits for nothing"
            );
        } else {
            assert!(
                edges[transfer].contains(&readers[use_index - slots]),
                "transfer {use_index} follows the reader of use {}",
                use_index - slots
            );
        }
    }
}

#[test]
fn a_ring_with_no_slot_is_refused_naming_the_weight() {
    let error = staged(&base_of(&["/mlp/down"], &[]), None, &ring(0), None).unwrap_err();
    assert!(matches!(error, PlanBuildError::NoSlots { .. }), "{error}");
    assert_eq!(
        error.to_string(),
        "text/layers/0/mlp/down is held in host memory and the staging ring has no slot"
    );
}

#[test]
fn a_weight_larger_than_a_slot_is_refused() {
    let mut tight = ring(3);
    tight.slot_bytes = BYTES - 1;
    let error = staged(&base_of(&["/mlp/down"], &[]), None, &tight, None).unwrap_err();
    assert!(
        matches!(error, PlanBuildError::WeightTooLarge { bytes: BYTES, .. }),
        "{error}"
    );
}

#[test]
fn a_host_weight_no_projection_reads_is_refused() {
    let error = staged(&base_of(&["/gdn/a_projection"], &[]), None, &ring(3), None).unwrap_err();
    assert!(matches!(error, PlanBuildError::NotStageable { .. }), "{error}");
    assert_eq!(
        error.to_string(),
        "text/layers/0/gdn/a_projection is held in host memory but no stage of the plan can read it from a staging slot"
    );
}

#[test]
fn a_disk_weight_is_refused() {
    let nodes = base_of(&[], &["layers/0/mlp/down"]);
    assert_eq!(first_held(&nodes).as_deref(), Some("text/layers/0/mlp/down"));
    let error = staged(&nodes, None, &ring(3), None).unwrap_err();
    assert!(matches!(error, PlanBuildError::NoDiskWindow { .. }), "{error}");
    assert_eq!(
        error.to_string(),
        "text/layers/0/mlp/down is held on disk and the plan was given no disk window"
    );
}

struct NoPort;

impl ReadPort for NoPort {
    fn start(&self, _spec: ReadSpec, _done: ReadDone) -> io::Result<()> {
        Err(io::Error::other("a plan test reads nothing"))
    }
    fn has_direct(&self) -> bool {
        false
    }
    fn file_len(&self) -> u64 {
        u64::MAX
    }
}

/// A tier of `slots` window slots of `slot_bytes` that registers and reads nothing.
fn tier(slots: usize, slot_bytes: u64) -> Arc<DiskTier> {
    let geometry = WindowGeometry { slots, slot_bytes };
    let reader = DiskReader::new(Arc::new(NoPort), geometry, Box::new(|_| false));
    DiskTier::detached(reader, geometry)
}

fn disk_nodes(tier: &Arc<DiskTier>, ring_slots: usize) -> Result<Vec<Node>, PlanBuildError> {
    staged(&base_of(&[], &["/mlp/down"]), None, &ring(ring_slots), Some(tier)).map(Option::unwrap)
}

#[test]
fn disk_uses_transfer_through_the_window_in_plan_order() {
    let (slots, window) = (3, 6);
    let tier = tier(window, 4096);
    let nodes = disk_nodes(&tier, slots).unwrap();
    let mut seen = vec![0usize; slots];
    let mut count = 0;
    for node in &nodes {
        let Make::DiskTransfer {
            use_,
            use_index,
            slot,
            destination,
            ..
        } = &node.make
        else {
            continue;
        };
        assert_eq!(*use_index, count, "the uses are numbered in plan order");
        assert_eq!(*slot, count % slots);
        assert_eq!(*destination, ring(slots).slot(*slot));
        // The k-th use of a staging slot reads the window slot s + S * (k mod W/S).
        let expected = *slot + slots * (seen[*slot] % (window / slots));
        assert_eq!(use_.slot, expected, "use {count}");
        assert_eq!(use_.bytes, BYTES);
        seen[*slot] += 1;
        count += 1;
    }
    assert_eq!(count, LAYERS, "a disk use for each FFN down");
    assert!(seen.iter().any(|&uses| uses > window / slots), "the rotation wraps");
}

#[test]
fn a_disk_backed_plan_needs_a_window() {
    let error = staged(&base_of(&[], &["/mlp/down"]), None, &ring(3), None).unwrap_err();
    assert!(matches!(error, PlanBuildError::NoDiskWindow { .. }), "{error}");
}

#[test]
fn a_window_that_is_not_a_whole_multiple_of_the_ring_is_refused() {
    for window in [2, 4, 7] {
        let error = disk_nodes(&tier(window, 4096), 3).unwrap_err();
        assert!(
            matches!(error, PlanBuildError::WindowSlots { window: w, staging: 3 } if w == window),
            "{window}: {error}"
        );
    }
}

#[test]
fn a_read_larger_than_a_window_slot_is_refused() {
    let error = disk_nodes(&tier(6, 2048), 3).unwrap_err();
    assert!(matches!(error, PlanBuildError::ReadTooLarge { .. }), "{error}");
}

#[test]
fn a_disk_object_larger_than_a_ring_slot_is_refused() {
    let mut tight = ring(3);
    tight.slot_bytes = BYTES - 1;
    let error = staged(&base_of(&[], &["/mlp/down"]), None, &tight, Some(&tier(6, 4096))).unwrap_err();
    assert!(matches!(error, PlanBuildError::WeightTooLarge { .. }), "{error}");
}
