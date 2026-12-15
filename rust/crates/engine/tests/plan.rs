//! The execution plan on the tensor table of the RCO artifact (`tests/fixtures/rco_table.tsv`): the stage lists of
//! its views, their edges, scratch regions and lanes, without a device.
//!
//! The expected orders are worked by hand: the fused decode and prefill views, and the unfused MTP views.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]

use std::collections::{BTreeSet, HashMap};
use std::mem::take;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use euhedral_graph::testing::FakeTimeline;
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, GraphRuntime, LaneId, QuantumOutcome, RetryCounts, Stage, StageCx, StageError,
    StageGraph, Submitted,
};
use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_edrl::{TensorTable, WeightFormat, WeightLayout};
use euhedral_inference_engine::plan::{DECODE_MAX_ROWS, Formats, Plan, StageKind, View, WeightLookup};
use euhedral_inference_model::config::{LayerKind, ModelConfig};
use euhedral_inference_model::formats::{Nvfp4Linear, TrellisLinear};
use euhedral_inference_model::residency::planner::{ResidencyPlan, plan as residency};
use euhedral_inference_model::weights::{Residence, WeightRef, object_key};
use euhedral_inference_runtime::testing::host_settings;
use euhedral_inference_runtime::{Handoff, HostRuntime};
use euhedral_inference_settings::TrellisKernelSettings;
use euhedral_io::AsyncIoOptions;

mod common;

use common::{config, dflash2_config, dflash2_table_without, rco_table, settings};

use euhedral_inference_model::weights::{LayerIndex, Role};

struct Described(HashMap<(LayerIndex, Role), WeightRef>);

impl WeightLookup for Described {
    fn weight(&self, layer: LayerIndex, role: Role) -> Option<&WeightRef> {
        self.0.get(&(layer, role))
    }
}

struct Built {
    config: Arc<ModelConfig>,
    residency: ResidencyPlan,
    plan: Plan,
}

/// The RCO artifact's objects as weights with no device memory behind them, and the plan over them (built once: the
/// plan of 64 layers and six views takes a moment in a debug build).
fn built() -> &'static Built {
    static BUILT: OnceLock<Built> = OnceLock::new();
    BUILT.get_or_init(|| build(config(), &rco_table(), 15 << 30))
}

/// The same for the artifact with the DFlash2 drafter.
fn built_with_drafter() -> &'static Built {
    static BUILT: OnceLock<Built> = OnceLock::new();
    BUILT.get_or_init(|| build(dflash2_config(), &dflash2_table_without(true, |_| false), 40 << 30))
}

fn build(config: ModelConfig, table: &TensorTable, budget: u64) -> Built {
    build_with(config, table, budget, |_| {})
}

/// [`build`] with `adjust` applied to each weight of the lookup first.
fn build_with(config: ModelConfig, table: &TensorTable, budget: u64, adjust: impl Fn(&mut WeightRef)) -> Built {
    let config = Arc::new(config);
    let residency = residency(&config, table, &settings(8192), budget).unwrap();
    let weights = Described(
        residency
            .device
            .iter()
            .filter_map(|placement| {
                let key = object_key(&placement.name, 64)?;
                let mut weight = WeightRef {
                    name: placement.name.clone(),
                    shape: placement.shape.clone(),
                    dtype: placement.dtype,
                    format: placement.format,
                    layout: placement.layout,
                    ptr: DevicePtr::NULL,
                    bytes: placement.bytes,
                    residence: Residence::Device,
                    trellis: None,
                };
                adjust(&mut weight);
                Some((key, weight))
            })
            .collect(),
    );
    let formats = Formats::new(
        Arc::new(TrellisLinear::from_settings(
            &TrellisKernelSettings::default(),
            70,
            2048,
        )),
        Arc::new(Nvfp4Linear::with_native_route(true, 70)),
    );
    let plan = Plan::build(&config, &weights, &residency, &formats, None, None).unwrap();
    Built {
        config,
        residency,
        plan,
    }
}

use StageKind::{
    Argmax, AttentionCausal, CopyRows, Embed, GateUpSwiglu, GdnConvolution, GdnGatedRmsNorm, GdnProjectControl,
    GdnRecurrence, KvAppend, Linear, MtpStem, QkNormRope, ResidualAdd, ResidualRmsNorm, RmsNormUnitOffset,
    SelectedToken, Swiglu,
};

/// The stages of one layer of the fused views, as `prefillView` leaves them: the layer's last stage is the residual
/// add fused with the next layer's input norm, or the residual add alone after the last layer.
fn fused_layer(gdn: bool, last: bool) -> Vec<StageKind> {
    let mut stages = if gdn {
        vec![
            GdnProjectControl,
            Linear,
            Linear,
            GdnConvolution,
            GdnRecurrence,
            GdnGatedRmsNorm,
            Linear,
        ]
    } else {
        vec![Linear, Linear, QkNormRope, KvAppend, AttentionCausal, Linear]
    };
    stages.extend([ResidualRmsNorm, Linear, Swiglu, Linear]);
    stages.push(if last { ResidualAdd } else { ResidualRmsNorm });
    stages
}

/// An NVFP4 gate/up weight and its SwiGLU are one node of every base view, and a weight of another format keeps its
/// linear and its SwiGLU as two.
#[test]
fn an_nvfp4_gate_up_projection_is_one_node_with_its_swiglu() {
    let built = build_with(config(), &rco_table(), 15 << 30, |weight| {
        if weight.name.ends_with("/mlp/gate_up") {
            weight.format = WeightFormat::Nvfp4;
            weight.layout = WeightLayout::RowSplitK128V1;
        }
    });
    for view in [View::Decode, View::PrefillChunk, View::Verify { rows: 5 }] {
        let kinds = built.plan.kinds(view).unwrap();
        assert_eq!(
            kinds.iter().filter(|kind| **kind == GateUpSwiglu).count(),
            64,
            "{view:?}"
        );
        assert!(!kinds.contains(&Swiglu), "{view:?}");
    }
    let kinds = self::built().plan.kinds(View::PrefillChunk).unwrap();
    assert!(!kinds.contains(&GateUpSwiglu));
}

#[test]
fn decode_view_stage_order_matches_java() {
    let built = built();
    let mut expected = vec![Embed, RmsNormUnitOffset];
    for (index, kind) in built.config.layer_kinds.iter().enumerate() {
        let gdn = *kind == LayerKind::GatedDeltaNet;
        expected.extend(fused_layer(gdn, index + 1 == built.config.layer_kinds.len()));
    }
    expected.extend([RmsNormUnitOffset, Linear, Argmax, CopyRows]);
    assert_eq!(expected.len(), 2 + 48 * 12 + 16 * 11 + 4);
    for view in [
        View::Decode,
        View::Verify { rows: 5 },
        View::Verify { rows: 9 },
        View::PrefillChunk,
    ] {
        assert_eq!(built.plan.kinds(view).unwrap(), expected, "{view:?}");
    }
}

#[test]
fn the_dependencies_of_the_decode_view_are_javas() {
    let built = built();
    let deps = built.plan.dependencies(View::Decode).unwrap();
    // 0 embedding, 1 the first input norm, then layer 0 (GDN): the joint projection and control, the query/key and
    // value/z projections, convolution, recurrence, gated norm, output, residual and norm, gate/up, SwiGLU, down,
    // and the residual fused with layer 1's input norm.
    let layer_0: Vec<Vec<usize>> = vec![
        vec![],
        vec![0],
        vec![1],
        vec![1],
        vec![1],
        vec![3, 4],
        vec![2, 5],
        vec![6, 4],
        vec![7],
        vec![0, 8],
        vec![9],
        vec![10],
        vec![11],
        vec![9, 12],
    ];
    assert_eq!(deps[..14], layer_0[..]);
    // Layer 1 starts at 14 and reads the fused node 13.
    assert_eq!(deps[14], vec![13]);
    assert_eq!(deps[15], vec![13]);
    assert_eq!(deps[16], vec![13]);
    assert_eq!(deps[17], vec![15, 16]);
    assert_eq!(deps[21], vec![13, 20], "the mixer's residual reads the layer's input");
    // Layer 3 is the first attention layer, from 38.
    let attention = 2 + 3 * 12;
    assert_eq!(deps[attention], vec![attention - 1], "query/key");
    assert_eq!(deps[attention + 1], vec![attention - 1], "gate/value");
    assert_eq!(deps[attention + 2], vec![attention], "Q/K norm and RoPE");
    assert_eq!(deps[attention + 3], vec![attention + 2, attention + 1], "append");
    assert_eq!(
        deps[attention + 4],
        vec![attention + 2, attention + 1, attention + 3],
        "attention"
    );
    assert_eq!(deps[attention + 5], vec![attention + 4]);
    // The tail: the last residual add, the final norm, the head, the selection.
    let count = deps.len();
    assert_eq!(deps[count - 3], vec![count - 4]);
    assert_eq!(deps[count - 2], vec![count - 3]);
    assert_eq!(deps[count - 1], vec![count - 2]);
    // Every edge points back, and the dependencies are among the edges.
    let edges = built.plan.edges(View::Decode).unwrap();
    for (stage, producers) in edges.iter().enumerate() {
        assert!(producers.iter().all(|producer| *producer < stage));
        assert!(deps[stage].iter().all(|dependency| producers.contains(dependency)));
    }
}

#[test]
fn the_mtp_views_are_the_unfused_layer() {
    let built = built();
    let expected = vec![
        Embed,
        MtpStem,
        Linear,
        RmsNormUnitOffset,
        Linear,
        Linear,
        QkNormRope,
        KvAppend,
        AttentionCausal,
        Linear,
        ResidualAdd,
        RmsNormUnitOffset,
        Linear,
        Swiglu,
        Linear,
        ResidualAdd,
        RmsNormUnitOffset,
        Linear,
        Argmax,
        SelectedToken,
    ];
    for view in [
        View::Draft { rows: 1 },
        View::Draft { rows: 8 },
        View::CatchUp { rows: 9 },
    ] {
        assert_eq!(built.plan.kinds(view).unwrap(), expected, "{view:?}");
    }
    let deps = built.plan.dependencies(View::Draft { rows: 1 }).unwrap();
    let wanted: Vec<Vec<usize>> = vec![
        vec![],
        vec![0],
        vec![1],
        vec![2],
        vec![3],
        vec![3],
        vec![4],
        vec![6, 5],
        vec![6, 5, 7],
        vec![8],
        vec![2, 9],
        vec![10],
        vec![11],
        vec![12],
        vec![13],
        vec![10, 14],
        vec![15],
        vec![16],
        vec![17],
        vec![18],
    ];
    assert_eq!(deps, wanted);
    assert!(built.plan.drafts());
}

#[test]
fn the_trellis_value_projection_has_a_scratch_region_of_its_own_in_decode_type_views() {
    let built = built();
    for (view, decode_type) in [
        (View::Decode, true),
        (View::Verify { rows: 5 }, true),
        (View::Verify { rows: 9 }, true),
        (View::PrefillChunk, false),
    ] {
        let kinds = built.plan.kinds(view).unwrap();
        let regions = built.plan.scratch_regions(view).unwrap();
        // Stages 2.. of layer 0: the second linear (index 4) is the value/z projection.
        assert_eq!(kinds[4], Linear);
        assert_eq!(regions[3], Some(0), "query/key: {view:?}");
        assert_eq!(regions[4], Some(usize::from(decode_type)), "value/z: {view:?}");
        // The LM head is NVFP4: it takes scratch only in the multi-row views.
        let head = regions.len() - 3;
        let multi_row = matches!(view, View::PrefillChunk | View::Verify { rows: 9 });
        assert_eq!(regions[head].is_some(), multi_row, "head: {view:?}");
    }
    let draft = built.plan.scratch_regions(View::Draft { rows: 3 }).unwrap();
    assert!(
        draft.iter().all(Option::is_none),
        "the MTP layer is NVFP4 and the draft is not multi-row"
    );
    let catch_up = built.plan.scratch_regions(View::CatchUp { rows: 12 }).unwrap();
    assert!(catch_up.iter().any(Option::is_some));
}

#[test]
fn the_stage_bound_covers_every_view_of_the_real_plan() {
    let built = built();
    let bound = Plan::stage_bound();
    let counts: Vec<usize> = [
        View::Decode,
        View::Verify { rows: 9 },
        View::PrefillChunk,
        View::Draft { rows: 1 },
        View::CatchUp { rows: 9 },
    ]
    .iter()
    .map(|view| built.plan.stages(*view).unwrap().len())
    .collect();
    let largest = *counts.iter().max().unwrap();
    assert!(largest <= bound, "{counts:?} against {bound}");
    // The bound takes the kind of layer with more stages for all 64, so it is above the mixed model's count but near it.
    assert!(bound < 2 * largest, "{counts:?} against {bound}");
}

#[test]
fn fan_out_width_is_plan_width() {
    let built = built();
    let plan = &built.plan;
    let widths: Vec<usize> = [
        View::Decode,
        View::Verify { rows: 9 },
        View::PrefillChunk,
        View::Draft { rows: 1 },
        View::CatchUp { rows: 9 },
    ]
    .iter()
    .map(|view| plan.width(*view).unwrap())
    .collect();
    assert_eq!(plan.fan_out_width(), *widths.iter().max().unwrap());
    assert!(plan.fan_out_width() >= 2, "a GDN layer fans out: {widths:?}");
    assert_eq!(
        plan.width(View::Decode),
        Some(3),
        "the joint projection, query/key and value/z run at once"
    );
    assert_eq!(plan.fan_out_width(), 3);
    assert_eq!(
        Plan::lane_width(false),
        plan.fan_out_width(),
        "a model without a drafter asks for the lanes of its own plan, no more"
    );
    // Every graph names lanes within the pool the width sizes: the root the home lane, each other stage the one lane of its chain.
    for view in [View::Decode, View::PrefillChunk, View::Draft { rows: 2 }] {
        let spec = plan.spec(view).unwrap();
        assert!(spec.validate().is_ok());
        let stages = spec.stages();
        assert_eq!(
            stages[0].lanes,
            vec![LaneId(0)],
            "{view:?}: the root enters on the home lane"
        );
        let pool = plan.fan_out_width() as u16;
        assert!(
            stages[1..]
                .iter()
                .all(|stage| matches!(stage.lanes.as_slice(), [LaneId(lane)] if *lane < pool)),
            "{view:?}"
        );
    }
    // The selection is the one sink, and the embedding the one root.
    assert_eq!(plan.roots(View::Decode).unwrap(), vec![0]);
    assert_eq!(
        plan.sink(View::Decode).unwrap(),
        plan.stages(View::Decode).unwrap().len() - 1
    );
}

#[test]
fn a_verification_selects_every_row_and_a_decode_the_last() {
    // The stage kinds are alike; the selection differs, so the two views have stages of their own.
    let built = built();
    let decode = built.plan.stages(View::Decode).unwrap();
    let verify = built.plan.stages(View::Verify { rows: 5 }).unwrap();
    let last = decode.len() - 1;
    assert!(!Arc::ptr_eq(&decode[last].stage, &verify[last].stage));
    assert_eq!(built.residency.draft_depth, 4);
    assert_eq!(built.plan.verified_rows(), 5);
}

/// The stages every chain of `edges` leads to the last one from: all of them, for a funnel.
fn ancestors_of_last(edges: &[Vec<usize>]) -> Vec<bool> {
    let mut reaches = vec![false; edges.len()];
    *reaches.last_mut().unwrap() = true;
    for stage in (0..edges.len()).rev() {
        if reaches[stage] {
            for &producer in &edges[stage] {
                reaches[producer] = true;
            }
        }
    }
    reaches
}

#[test]
fn every_stage_is_an_ancestor_of_the_sink_in_every_view() {
    let plan = &built().plan;
    for view in [
        View::Decode,
        View::Verify { rows: 5 },
        View::Verify { rows: 9 },
        View::PrefillChunk,
        View::Draft { rows: 1 },
        View::CatchUp { rows: 9 },
    ] {
        let edges = plan.edges(view).unwrap();
        let sink = plan.sink(view).unwrap();
        assert_eq!(sink, edges.len() - 1, "{view:?}");
        let reaches = ancestors_of_last(edges);
        let loose: Vec<usize> = (0..edges.len()).filter(|stage| !reaches[*stage]).collect();
        assert!(
            loose.is_empty(),
            "{view:?}: stages {loose:?} are not ancestors of the sink, so its marker would not cover them"
        );
        assert_eq!(plan.roots(view).unwrap(), vec![0], "{view:?}");
    }
}

/// The drafter's taps are ordered behind the sink in every view, also a tap of the last layer, which no later layer
/// writes after.
#[test]
fn every_stage_is_an_ancestor_of_the_sink_with_a_tap_of_the_last_layer() {
    let mut config = dflash2_config();
    config.dflash2.as_mut().unwrap().taps = vec![5, 19, 33, 47, 63];
    let plan = build(config, &dflash2_table_without(true, |_| false), 40 << 30).plan;
    for view in [
        View::Decode,
        View::Verify { rows: 5 },
        View::PrefillChunk,
        View::Context { rows: 7 },
        View::Block,
    ] {
        let edges = plan.edges(view).unwrap();
        let sink = plan.sink(view).unwrap();
        assert_eq!(sink, edges.len() - 1, "{view:?}");
        let reaches = ancestors_of_last(edges);
        let loose: Vec<usize> = (0..edges.len()).filter(|stage| !reaches[*stage]).collect();
        assert!(
            loose.is_empty(),
            "{view:?}: stages {loose:?} are not ancestors of the sink, so its marker would not cover them"
        );
    }
}

/// The views of a plan with the DFlash2 drafter: the base views with the tap copies, and the drafter's own.
#[test]
fn a_plan_with_the_dflash2_drafter_has_its_views_each_ordered_behind_one_sink_and_fits_the_lanes() {
    let plan = &built_with_drafter().plan;
    assert!(plan.dflash2() && plan.drafts());
    let views = [
        View::Decode,
        View::Verify { rows: 7 },
        View::PrefillChunk,
        View::Context { rows: 1 },
        View::Context { rows: 7 },
        View::Context { rows: 512 },
        View::Block,
    ];
    for view in views {
        let edges = plan
            .edges(view)
            .unwrap_or_else(|| panic!("{view:?}: the plan has the view"));
        let sink = plan.sink(view).unwrap();
        assert_eq!(sink, edges.len() - 1, "{view:?}");
        let reaches = ancestors_of_last(edges);
        let loose: Vec<usize> = (0..edges.len()).filter(|stage| !reaches[*stage]).collect();
        assert!(
            loose.is_empty(),
            "{view:?}: stages {loose:?} are not ancestors of the sink, so its marker would not cover them"
        );
        assert_eq!(plan.roots(view).unwrap(), vec![0], "{view:?}");
        let width = plan.width(view).unwrap();
        assert!(width <= Plan::lane_width(true), "{view:?} fans out {width} wide");
    }
    assert_eq!(
        Plan::lane_width(true),
        plan.fan_out_width(),
        "a model with the drafter asks for the lanes of its own plan: a tap copy runs beside the next layer's three projections"
    );
    // The tap copies are in the base views, and the drafter's views are not the MTP's.
    let taps = plan
        .kinds(View::Decode)
        .unwrap()
        .iter()
        .filter(|kind| **kind == StageKind::DrafterTap)
        .count();
    assert_eq!(taps, built_with_drafter().config.dflash2.as_ref().unwrap().taps.len());
    assert!(plan.edges(View::Draft { rows: 1 }).is_none());
}

/// A stage that records the lane the graph gave it.
struct Records {
    index: usize,
    lanes: Arc<Vec<AtomicU32>>,
}

impl Stage<()> for Records {
    fn run(&self, _quantum: &(), cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        self.lanes[self.index].store(u32::from(cx.lane.map_or(u16::MAX, |lane| lane.0)), Ordering::Release);
        Ok(Submitted::done())
    }
}

/// The lane RustEE's graph gives each stage of the plan's graph of `view`, run on a lattice of its own over lanes that
/// do nothing.
fn placed_by_rustee(plan: &Plan, view: View) -> Vec<u16> {
    let spec = plan.spec(view).unwrap();
    let count = spec.stages().len();
    let lanes = Arc::new((0..count).map(|_| AtomicU32::new(u32::MAX)).collect::<Vec<_>>());
    let stages: Vec<Arc<dyn Stage<()>>> = (0..count)
        .map(|index| {
            Arc::new(Records {
                index,
                lanes: Arc::clone(&lanes),
            }) as Arc<dyn Stage<()>>
        })
        .collect();
    let settings = host_settings();
    let host = HostRuntime::start(&settings, AsyncIoOptions::default(), |frame, _reason| drop(frame)).unwrap();
    let names: Vec<String> = (0..plan.fan_out_width()).map(|lane| format!("lane {lane}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let (pool, _timelines) = FakeTimeline::pool(&names);
    let finished = Handoff::new();
    let done = Arc::clone(&finished);
    let graph = StageGraph::new(
        spec,
        stages,
        GraphRuntime {
            lanes: pool,
            clock: Clock::wall(),
            retries: Arc::new(RetryCounts::default()),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        host.lattice(),
        NonZeroUsize::MIN,
        move |(), outcome| done.send(outcome),
    )
    .unwrap();
    drop(graph.start((), [], Some(0)).unwrap());
    assert_eq!(finished.wait(Duration::from_secs(60)), Ok(QuantumOutcome::Completed));
    graph.complete_gracefully();
    host.close();
    lanes.iter().map(|lane| lane.load(Ordering::Acquire) as u16).collect()
}

const VIEWS: [View; 6] = [
    View::Decode,
    View::Verify { rows: 5 },
    View::Verify {
        rows: DECODE_MAX_ROWS + 1,
    },
    View::PrefillChunk,
    View::Draft { rows: 2 },
    View::CatchUp { rows: 9 },
];

/// The lane RustEE gives each stage of each of [`VIEWS`], run once for the tests of this file: every test reads the same
/// placement, so the runtime and the graph of a view are started once.
fn placements() -> &'static [Vec<u16>] {
    static PLACED: OnceLock<Vec<Vec<u16>>> = OnceLock::new();
    PLACED.get_or_init(|| {
        VIEWS
            .iter()
            .map(|view| placed_by_rustee(&built().plan, *view))
            .collect()
    })
}

#[test]
fn rustee_places_every_fan_out_on_distinct_lanes_and_every_stage_on_its_chain() {
    let plan = &built().plan;
    for (view, placed) in VIEWS.into_iter().zip(placements()) {
        let path = plan.path_predecessors(view).unwrap();
        let edges = plan.edges(view).unwrap();
        let order = Order::new(edges);
        assert_eq!(placed[0], 0, "{view:?}: the root runs on the home lane");
        for (stage, predecessor) in path.iter().enumerate() {
            if let Some(predecessor) = predecessor {
                assert_eq!(
                    placed[stage], placed[*predecessor],
                    "{view:?}: stage {stage} continues {predecessor}"
                );
            }
        }
        // The successors of a stage that no edge orders among themselves run on lanes of their own.
        let mut siblings_seen = 0;
        for (producer, _) in edges.iter().enumerate() {
            let successors: Vec<usize> = (0..edges.len()).filter(|&s| edges[s].contains(&producer)).collect();
            for (i, &a) in successors.iter().enumerate() {
                for &b in &successors[i + 1..] {
                    if !order.reaches(a, b) && !order.reaches(b, a) {
                        siblings_seen += 1;
                        assert_ne!(
                            placed[a], placed[b],
                            "{view:?}: siblings {a} and {b} of {producer} share a lane"
                        );
                    }
                }
            }
        }
        assert!(
            siblings_seen > 0 || matches!(view, View::PrefillChunk),
            "{view:?}: no fan-out found"
        );
    }
}

#[test]
fn no_view_reaches_the_fallback_that_makes_two_stages_that_can_overlap_share_a_lane() {
    let plan = &built().plan;
    for (view, placed) in VIEWS.into_iter().zip(placements()) {
        let edges = plan.edges(view).unwrap();
        let order = Order::new(edges);
        for a in 0..edges.len() {
            for b in a + 1..edges.len() {
                if !order.reaches(a, b) {
                    assert_ne!(
                        placed[a], placed[b],
                        "{view:?}: stages {a} and {b} can overlap and share a lane"
                    );
                }
            }
        }
    }
}

/// The stages that come before each stage by a chain of edges.
struct Order {
    /// `before[to]` has the bit of every stage that comes before `to`.
    before: Vec<Vec<u64>>,
}

impl Order {
    /// The closure of `edges` (`edges[node]` lists the nodes before it).
    fn new(edges: &[Vec<usize>]) -> Order {
        let words = edges.len().div_ceil(64);
        let mut before = vec![vec![0u64; words]; edges.len()];
        let mut done = vec![false; edges.len()];
        for root in 0..edges.len() {
            // Depth first: an entry `(node, next)` has merged the nodes before `node` up to its edge `next - 1`.
            let mut stack = vec![(root, 0usize)];
            while let Some((node, next)) = stack.pop() {
                if done[node] && next == 0 {
                    continue;
                }
                if next > 0 {
                    let direct = edges[node][next - 1];
                    let mut merged = take(&mut before[node]);
                    merged[direct / 64] |= 1 << (direct % 64);
                    for (word, other) in merged.iter_mut().zip(&before[direct]) {
                        *word |= other;
                    }
                    before[node] = merged;
                }
                let Some(&direct) = edges[node].get(next) else {
                    done[node] = true;
                    continue;
                };
                stack.push((node, next + 1));
                if !done[direct] {
                    stack.push((direct, 0));
                }
            }
        }
        Order { before }
    }

    /// Whether `from` comes before `to`.
    fn reaches(&self, from: usize, to: usize) -> bool {
        self.before[to][from / 64] & (1 << (from % 64)) != 0
    }
}

/// A second run of each view gives the placement of the first: RustEE places a stage by the shape of the graph alone (its
/// tests `a_longer_branch_continues_the_lane_whatever_its_place_in_the_edge_order` and
/// `a_fixed_placement_is_a_function_of_the_stage_and_overrides_the_continued_lane` in `euhedral-graph`), so one repeat of
/// the plan's own graphs is enough.
#[test]
fn no_view_uses_more_lanes_than_the_fan_out_width_and_placement_is_the_same_every_call() {
    let plan = &built().plan;
    let width = plan.fan_out_width() as u16;
    for (view, first) in VIEWS.into_iter().zip(placements()) {
        let used: BTreeSet<u16> = first.iter().copied().collect();
        assert!(used.iter().all(|lane| *lane < width), "{view:?}: {used:?} of {width}");
        assert_eq!(&placed_by_rustee(plan, view), first, "{view:?}: placement varied");
    }
}

#[test]
fn a_run_of_stages_that_each_wait_only_for_the_one_before_is_one_stage_of_the_graph_a_quantum_runs() {
    let plan = &built().plan;
    for view in [
        View::Decode,
        View::Verify { rows: 5 },
        View::PrefillChunk,
        View::Draft { rows: 2 },
    ] {
        let nodes = plan.stages(view).unwrap().len();
        let units = plan.unit_stages(view).unwrap().len();
        let width = plan.fan_out_width();
        let spec = plan.spec_homed(view, 0, width).unwrap().unwrap();
        assert!(spec.validate().is_ok(), "{view:?}");
        assert_eq!(
            spec.stages().len(),
            units,
            "{view:?}: one stage of the graph for each unit"
        );
        assert!(units < nodes, "{view:?}: some stages are fused");
        let home_spec = plan.spec(view).unwrap();
        assert_eq!(home_spec.stages().len(), nodes);
        assert_eq!(
            spec.stages()[0].lanes,
            vec![LaneId(0)],
            "{view:?}: the root stays on the home lane"
        );
        let sink = spec.stages().len() - 1;
        assert!(
            spec.stages()[sink].lanes == home_spec.stages()[nodes - 1].lanes,
            "{view:?}: the selection ends the last unit, on its lane"
        );
    }
    // The decode view of the RCO artifact: 758 stages in 289 units. Each gated delta-net layer keeps its fan-out (the
    // control projection and the two linears) and its joins (the convolution, then the recurrence with everything
    // after it up to the next layer's norm) as separate stages.
    assert_eq!(plan.stages(View::Decode).unwrap().len(), 758);
    assert_eq!(plan.unit_stages(View::Decode).unwrap().len(), 289);
}

/// Every pair of stages one of which is ordered before the other by the stage edges is still ordered when the stages
/// are fused: in one unit in that order, or in units the unit edges order.
#[test]
fn fusing_stages_into_units_keeps_every_ordering_of_the_decode_view() {
    let plan = &built().plan;
    for view in [View::Decode, View::Verify { rows: 5 }, View::PrefillChunk] {
        let edges = plan.edges(view).unwrap();
        let units = plan.units(view).unwrap();
        let unit_edges = plan.unit_edges(view).unwrap();
        let mut unit_of = vec![usize::MAX; edges.len()];
        let mut position = vec![0usize; edges.len()];
        for (unit, nodes) in units.iter().enumerate() {
            assert!(
                nodes.windows(2).all(|pair| pair[0] < pair[1]),
                "{view:?}: a unit runs in order"
            );
            for (at, &node) in nodes.iter().enumerate() {
                assert_eq!(unit_of[node], usize::MAX, "{view:?}: stage {node} is in two units");
                unit_of[node] = unit;
                position[node] = at;
            }
        }
        assert!(
            unit_of.iter().all(|&unit| unit != usize::MAX),
            "{view:?}: every stage is in a unit"
        );
        // The units before each unit, by any chain of unit edges.
        let mut before: Vec<Vec<bool>> = Vec::with_capacity(units.len());
        for (unit, predecessors) in unit_edges.iter().enumerate() {
            let mut reach = vec![false; units.len()];
            for &predecessor in predecessors {
                assert!(predecessor < unit, "{view:?}: unit edges point to earlier units");
                reach[predecessor] = true;
                for (flag, &other) in reach.iter_mut().zip(&before[predecessor]) {
                    *flag |= other;
                }
            }
            before.push(reach);
        }
        // The stages before each stage, by any chain of stage edges.
        let mut below: Vec<Vec<bool>> = Vec::with_capacity(edges.len());
        for predecessors in edges {
            let mut reach = vec![false; edges.len()];
            for &predecessor in predecessors {
                reach[predecessor] = true;
                for (flag, &other) in reach.iter_mut().zip(&below[predecessor]) {
                    *flag |= other;
                }
            }
            below.push(reach);
        }
        for (later, reach) in below.iter().enumerate() {
            for (earlier, _) in reach.iter().enumerate().filter(|&(_, &ordered)| ordered) {
                let (a, b) = (unit_of[earlier], unit_of[later]);
                if a == b {
                    assert!(
                        position[earlier] < position[later],
                        "{view:?}: {earlier} before {later}"
                    );
                } else {
                    assert!(
                        before[b][a],
                        "{view:?}: stage {earlier} is no longer before stage {later}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_row_copy_ends_each_base_view_after_the_selection_and_no_draft_view_has_one() {
    let built = built();
    for view in [
        View::Decode,
        View::Verify { rows: 5 },
        View::Verify { rows: 9 },
        View::PrefillChunk,
    ] {
        let kinds = built.plan.kinds(view).unwrap();
        let copies = kinds.iter().filter(|kind| **kind == CopyRows).count();
        assert_eq!(copies, 1, "{view:?}");
        let argmax = kinds.iter().position(|kind| *kind == Argmax).unwrap();
        assert_eq!(kinds[argmax + 1], CopyRows, "{view:?}: the copy follows the selection");
    }
    for view in [
        View::Draft { rows: 1 },
        View::Draft { rows: 8 },
        View::CatchUp { rows: 9 },
    ] {
        let kinds = built.plan.kinds(view).unwrap();
        assert!(!kinds.contains(&CopyRows), "{view:?}: a draft is never sampled");
    }
}
