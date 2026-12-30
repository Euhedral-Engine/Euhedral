use euhedral_gpu::fake::{FakeGpu, FakeOp};
use euhedral_gpu::{LaneEnqueue, StreamOptions, open_shared_lanes};
use euhedral_graph::LaneId;
use euhedral_inference_cuda::SubmitMode;
use euhedral_inference_cuda::lanes::LaneTable;

use super::*;
use crate::stages::{Unmarked, submit_on};

struct Input {
    marker: Option<Marker>,
    unmarked: Unmarked,
}

impl StageQuantum for Input {
    fn lanes(&self) -> &LaneTable {
        panic!("these stages submit on a fake lane")
    }

    fn submit_mode(&self) -> SubmitMode {
        panic!("the wait has no CUDA launch mode")
    }

    fn failed_markers(&self) -> &Unmarked {
        &self.unmarked
    }

    fn check_prepared(&self) -> Result<(), StageError> {
        Ok(())
    }
}

impl EmbedInput for Input {
    fn rows(&self) -> usize {
        1
    }

    fn ids(&self) -> DevicePtr {
        DevicePtr::NULL
    }

    fn preparation(&self) -> Option<Marker> {
        self.marker
    }
}

#[test]
fn flash_embedding_submits_a_wait_for_its_other_lanes_preparation_marker() {
    let gpu = FakeGpu::new();
    let lanes = open_shared_lanes(
        &gpu,
        &[("embed", StreamOptions::default()), ("owner", StreamOptions::default())],
    )
    .unwrap();
    let embed = lanes.pool.lane(LaneId(0)).unwrap();
    let owner = lanes.pool.lane(LaneId(1)).unwrap();
    let pages = gpu.alloc(1);
    let result = gpu.alloc(1);
    let marker = submit_on(&**owner, [], &Unmarked::new(2), |queue| {
        // SAFETY: the fake page stays allocated through the embedding submission.
        unsafe { queue.memset(pages, 1, 1) }.map_err(fatal)
    })
    .unwrap();
    let shape = StreamShape::new(64, 4).unwrap();
    // SAFETY: the embedding test only asks which marker the stage waits on and never dereferences these placeholders.
    let base = unsafe { DevicePtr::from_raw(0x10_0000) };
    let regions = FlashRegions::over(base, 1, shape, ScratchSizes::default()).unwrap();
    let stage = EmbedStreams::new(
        Weight {
            address: base,
            bytes: 128,
        },
        1,
        shape,
        regions,
    )
    .unwrap();
    let input = Input {
        marker: Some(marker),
        unmarked: Unmarked::new(2),
    };
    let waits = Launch::waits(&stage, &input);
    submit_on(&**embed, waits, input.failed_markers(), |queue| {
        // SAFETY: both fake buffers remain allocated through the end of the test.
        unsafe { queue.memset(result, 2, 1) }.map_err(fatal)
    })
    .unwrap();
    gpu.run_until_idle();
    let log = gpu.log();
    let publication = log
        .iter()
        .position(|op| {
            *op == FakeOp::Mark {
                lane: 1,
                value: marker.value,
            }
        })
        .unwrap();
    let waiting = log
        .iter()
        .position(|op| {
            *op == FakeOp::Await {
                lane: 0,
                value: marker.value,
            }
        })
        .unwrap();
    let consumer = log.iter().position(|op| *op == FakeOp::Memset { lane: 0 }).unwrap();
    assert!(publication < waiting && waiting < consumer);
    assert!(
        Launch::waits(
            &stage,
            &Input {
                marker: None,
                unmarked: Unmarked::new(2)
            }
        )
        .is_empty()
    );
}
