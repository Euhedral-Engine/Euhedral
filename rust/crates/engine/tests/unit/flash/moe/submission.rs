use super::*;
use crate::flash::moe::testing::{Source, layer};
use crate::stages::{Unmarked, submit_on};
use euhedral_gpu::fake::{FakeGpu, FakeLaneEnqueue, FakeOp};
use euhedral_gpu::{LaneEnqueue, StreamOptions, open_shared_lanes};
use euhedral_graph::LaneId;

#[test]
fn a_resident_submission_retires_the_accepted_prefix_without_queuing_dependents() {
    let layer = Arc::new(layer(Arc::new(Source::default()), false));
    let stage = MoeDeviceSubmission::new(&layer);
    for refusal in [Some(1), Some(2), Some(3), None] {
        let gpu = FakeGpu::new();
        let scratch = gpu.alloc(1);
        let lanes = open_shared_lanes(&gpu, &[("home", StreamOptions::default())]).unwrap();
        let home = lanes.pool.lane(LaneId(0)).unwrap();
        let failed = Unmarked::new(1);
        let enqueue = |queue: &mut FakeLaneEnqueue<'_>, part: u8| {
            // SAFETY: The one-byte fake allocation lives through retirement of the home lane.
            unsafe { queue.memset(scratch, part, 1) }.map_err(fatal)?;
            if refusal == Some(part) {
                return Err(fatal(format!("refused after {part}")));
            }
            Ok(())
        };
        let submitted = submit_on(&**home, [], &failed, |queue| {
            stage.submit(
                queue,
                |_, queue| enqueue(queue, 1),
                |_, queue| enqueue(queue, 2),
                |_, queue| enqueue(queue, 3),
            )
        });
        let marker = if let Some(part) = refusal {
            assert!(matches!(submitted, Err(StageError::Fatal(message)) if message == format!("refused after {part}")));
            failed
                .latest(LaneId(0))
                .expect("retirement marker for the accepted prefix")
        } else {
            assert_eq!(failed.latest(LaneId(0)), None);
            submitted.unwrap().value
        };
        let last = refusal.unwrap_or(3);
        gpu.run_until_idle();
        assert_eq!(gpu.read(scratch, 1), [last]);
        let mut expected = vec![FakeOp::Memset { lane: 0 }; usize::from(last)];
        expected.push(FakeOp::Mark { lane: 0, value: marker });
        assert_eq!(gpu.log(), expected);
    }
}
