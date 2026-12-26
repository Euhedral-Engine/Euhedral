use super::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use test_host::host_settings;

use std::time::{Duration, Instant};

use euhedral_gpu::fake::FakeGpu;
use euhedral_gpu::{StreamOptions, open_shared_lanes};
use euhedral_graph::LanePool;
use euhedral_io::AsyncIoOptions;

use crate::recipe::Quantization;

/// A checkpoint of two text layers, the second of full attention, where each object has its own shape.
struct Checkpoint {
    shapes: HashMap<String, (u64, u64)>,
}

const HIDDEN: u64 = 512;

fn layer_names(layer: usize) -> Vec<String> {
    let roles = if layer == 1 {
        [
            "attention/query_key",
            "attention/gate_value",
            "attention/output",
            "mlp/gate_up",
            "mlp/down",
        ]
    } else {
        ["gdn/query_key", "gdn/value_z", "gdn/output", "mlp/gate_up", "mlp/down"]
    };
    roles.iter().map(|role| format!("text/layers/{layer}/{role}")).collect()
}

fn checkpoint() -> Checkpoint {
    let mut names = layer_names(0);
    names.extend(layer_names(1));
    names.extend(MTP_OBJECTS.iter().map(|name| name.to_string()));
    names.push(OUTPUT_HEAD.to_string());
    let shapes = names
        .into_iter()
        .zip(1..)
        .map(|(name, index)| (name, (64 * index, 128 * index)))
        .collect();
    Checkpoint { shapes }
}

impl ObjectShapes for Checkpoint {
    fn layers(&self) -> usize {
        2
    }

    fn hidden(&self) -> u64 {
        HIDDEN
    }

    fn layer_objects(&self, layer: usize) -> Result<Vec<String>, CalibrateError> {
        Ok(layer_names(layer))
    }

    fn rows_columns(&self, name: &str) -> Result<(u64, u64), CalibrateError> {
        self.shapes
            .get(name)
            .copied()
            .ok_or_else(|| CalibrateError::Invalid(format!("unknown object {name}")))
    }
}

/// The shapes of groups of (name, rows, columns), each in the format `recipe` gives its name.
fn expected(recipe: &Recipe, groups: &[Vec<(String, u64, u64)>]) -> Vec<Vec<ObjectShape>> {
    let shape = |(name, rows, k): &(String, u64, u64)| ObjectShape {
        rows: *rows,
        k: *k,
        format: rounded(recipe.format(name).unwrap()),
    };
    groups.iter().map(|group| group.iter().map(shape).collect()).collect()
}

/// The group of `names`, in their checkpoint shapes.
fn group(checkpoint: &Checkpoint, names: &[String]) -> Vec<(String, u64, u64)> {
    names
        .iter()
        .map(|name| {
            let (rows, k) = checkpoint.shapes[name];
            (name.clone(), rows, k)
        })
        .collect()
}

#[test]
fn a_runs_lanes_round_its_layers_mtp_block_and_heads_in_their_shapes() {
    let checkpoint = checkpoint();
    let layers = [group(&checkpoint, &layer_names(0)), group(&checkpoint, &layer_names(1))];
    let mtp_layer = [
        "mtp/layer/attention/query_key_gate_value",
        "mtp/layer/attention/output",
        "mtp/layer/mlp/gate_up",
        "mtp/layer/mlp/down",
    ]
    .map(String::from);
    let mtp = [
        group(&checkpoint, &mtp_layer),
        vec![(INPUT_PROJECTION.to_string(), HIDDEN, 2 * HIDDEN)],
    ];
    let heads = [
        group(&checkpoint, &[OUTPUT_HEAD.to_string()]),
        vec![(DRAFT_HEAD.to_string(), 7, HIDDEN)],
    ];

    let recipe = Recipe::new(Quantization::Nvfp4, false, None).unwrap();
    let whole = [&layers[..], &mtp[..], &heads[..]].concat();
    assert_eq!(
        lane_groups(&checkpoint, &recipe, false, false, 7).unwrap(),
        expected(&recipe, &whole)
    );
    let no_mtp = [&layers[..], &heads[..]].concat();
    assert_eq!(
        lane_groups(&checkpoint, &recipe, false, true, 7).unwrap(),
        expected(&recipe, &no_mtp)
    );
    let trellis = Recipe::new(Quantization::Trellis, false, None).unwrap();
    assert_eq!(
        lane_groups(&checkpoint, &trellis, true, false, 7).unwrap(),
        expected(&trellis, &heads)
    );
}

#[test]
fn an_object_the_checkpoint_does_not_know_fails_the_groups() {
    let mut checkpoint = checkpoint();
    checkpoint.shapes.remove("text/layers/1/mlp/down");
    let recipe = Recipe::new(Quantization::Nvfp4, false, None).unwrap();
    assert!(lane_groups(&checkpoint, &recipe, false, false, 7).is_err());
    assert!(lane_groups(&checkpoint, &recipe, true, false, 7).is_ok());
}

#[test]
fn an_unset_pinned_budget_is_the_warm_set_and_a_trellis_run_keeps_its_floor() {
    assert!(matches!(lane_pinned_budget(None, 5 << 20, false), Ok(bytes) if bytes == 5 << 20));
    assert!(matches!(
        lane_pinned_budget(None, 5 << 20, true),
        Ok(TRELLIS_PINNED_BYTES)
    ));
    let large = TRELLIS_PINNED_BYTES + 1;
    assert!(matches!(lane_pinned_budget(None, large, true), Ok(bytes) if bytes == large));
}

#[test]
fn a_set_pinned_budget_below_the_warm_set_is_refused_naming_both() {
    assert!(matches!(lane_pinned_budget(Some(8192), 8192, false), Ok(8192)));
    assert!(matches!(lane_pinned_budget(Some(1 << 30), 8192, true), Ok(bytes) if bytes == 1 << 30));
    match lane_pinned_budget(Some(8191), 8192, false) {
        Err(CalibrateError::Invalid(text)) => assert!(text.contains("8191") && text.contains("8192"), "{text}"),
        other => panic!("not refused: {other:?}"),
    }
}

/// What a layer's wait needs: a marker the fake device has not reached, a pool behind it and the host.
struct Wait {
    gpu: Arc<FakeGpu>,
    host: Arc<HostRuntime>,
    after: Arc<AfterMarker>,
    marker: Marker,
    lanes: Arc<LanePool>,
}

fn wait() -> Wait {
    let gpu = FakeGpu::new();
    let lanes = open_shared_lanes(&gpu, &[("layer", StreamOptions::default())]).unwrap();
    let host =
        Arc::new(HostRuntime::start(&host_settings(), AsyncIoOptions::default(), |frame, _| drop(frame)).unwrap());
    let after = AfterMarker::new(&host, &gpu, &lanes.queues, 1).unwrap();
    let lane = Arc::clone(lanes.pool.lane(LaneId(0)).expect("lane 0"));
    let ((), marker) = lane.submit_marked(|_| Ok(())).unwrap();
    Wait {
        gpu,
        host,
        after,
        marker,
        lanes: lanes.queues,
    }
}

/// A chain whose end is reported to the returned handoff.
fn chain() -> (Once<()>, Arc<Handoff<Result<(), CalibrateError>>>) {
    let ended = Handoff::new();
    let report = Arc::clone(&ended);
    (single(Box::new(move |result| report.send(result))), ended)
}

const HANG: Duration = Duration::from_secs(60);

#[test]
fn a_wait_the_closing_host_refuses_ends_the_chain_with_the_failure() {
    let wait = wait();
    wait.host.close_gracefully(Instant::now() + HANG);
    let drained = Handoff::new();
    let tell = Arc::clone(&drained);
    assert!(wait.host.on_complete(Box::new(move || tell.send(()))).is_ok());
    drained.wait(HANG).expect("the host never drained");
    let (then, ended) = chain();
    let drops = Arc::new(AtomicUsize::new(0));
    after_or_end(&wait.after, wait.marker, &then, Loan(Arc::clone(&drops)), |_| {
        panic!("the work ran")
    });
    assert!(matches!(
        ended.wait(HANG).expect("the chain never ended"),
        Err(CalibrateError::Failed(_))
    ));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
}

#[test]
fn a_wait_dropped_before_the_device_reached_it_ends_the_chain_with_the_failure() {
    let wait = wait();
    let (then, ended) = chain();
    let drops = Arc::new(AtomicUsize::new(0));
    after_or_end(&wait.after, wait.marker, &then, Loan(Arc::clone(&drops)), |_| {
        panic!("the work ran")
    });
    let Wait { after, .. } = wait;
    drop(after);
    assert!(matches!(
        ended.wait(HANG).expect("the chain never ended"),
        Err(CalibrateError::Failed(_))
    ));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
}

#[test]
fn a_wait_the_device_reached_runs_its_work_and_leaves_the_chain_to_it() {
    let wait = wait();
    let (then, ended) = chain();
    let done = Arc::clone(&then);
    let drops = Arc::new(AtomicUsize::new(0));
    after_or_end(&wait.after, wait.marker, &then, Loan(Arc::clone(&drops)), move |loan| {
        drop(loan);
        end(&done, Ok(()));
    });
    wait.gpu.run_until_idle();
    assert!(matches!(ended.wait(HANG).expect("the chain never ended"), Ok(())));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

struct Loan(Arc<AtomicUsize>);

impl Drop for Loan {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn an_unreached_marker_on_a_dead_lane_ends_the_chain_and_keeps_its_loan() {
    let wait = wait();
    let (then, ended) = chain();
    let drops = Arc::new(AtomicUsize::new(0));
    let successor = Arc::clone(&then);
    after_or_end(&wait.after, wait.marker, &then, Loan(Arc::clone(&drops)), move |_| {
        end(&successor, Ok(()))
    });
    wait.lanes.declare_dead();
    assert!(matches!(
        ended.wait(HANG).expect("the chain never ended"),
        Err(CalibrateError::Failed(_))
    ));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
}
