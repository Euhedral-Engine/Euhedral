use std::cell::Cell;
use std::rc::Rc;

use std::time::Duration;

use euhedral_core::frames::{Failure, FrameBox};
use euhedral_core::generics::{AbstractExecutor, LatticeReceiver, LatticeSource, LatticeTerminal};
use euhedral_core::impls::DefaultExecutor;
use euhedral_data_structures::queues::{MpscQueue, Multi, Producer};
use euhedral_graph::testing::{FakeTimeline, StepClock};
use euhedral_graph::{
    Clock, DEFAULT_RETRY_BACKSTOP, GraphRuntime, QueueId, Stage, StageCx, StageError, StageGraph, StageGraphSpec,
    StageSpec, Submitted,
};

use super::*;

struct Loan {
    bytes: Rc<Cell<[u8; 2]>>,
    available: Rc<Cell<bool>>,
}

impl Drop for Loan {
    fn drop(&mut self) {
        self.available.set(true);
        self.bytes.set([99, 99]);
    }
}

#[test]
fn an_admission_refusal_keeps_both_upload_sources_through_the_preparation_fence() {
    for record_failed in [true, false] {
        let marker = Marker::new(QueueId::next(), LaneId(0), 2);
        let table = Rc::new(Cell::new([1, 2]));
        let token = Rc::new(Cell::new([3, 4]));
        let available = Rc::new(Cell::new(false));
        let take = |bytes: &Rc<_>| Loan {
            bytes: Rc::clone(bytes),
            available: Rc::clone(&available),
        };
        let loans = [take(&table), take(&token)];
        let mut held = if record_failed {
            Unsettled::after_submit_error(true, || Some(marker), loans)
        } else {
            Some(Unsettled::new(Some(marker), loans))
        };
        let gate = Cell::new(false);
        let confirm = |seen| seen == marker && gate.get();
        assert!(!Unsettled::reap(&mut held, confirm));
        assert!(!available.get());

        assert_eq!([table.get(), token.get()], [[1, 2], [3, 4]]);
        gate.set(true);
        assert!(Unsettled::reap(&mut held, confirm));
        assert!(available.get());
        assert!(!Unsettled::reap(&mut held, confirm));
    }
}

#[test]
fn unreported_repair_work_stays_owned_until_its_lane_confirms_the_matching_marker() {
    let marker = Marker::new(QueueId::next(), LaneId(0), 3);
    let available = Rc::new(Cell::new(false));
    let mut held = Some(Unsettled::new(
        Some(marker),
        Loan {
            bytes: Rc::new(Cell::new([1, 2])),
            available: Rc::clone(&available),
        },
    ));
    assert!(!Unsettled::reap(&mut held, |seen| seen.value == 2));
    assert!(!available.get());
    assert!(Unsettled::reap(&mut held, |seen| seen == marker));
    assert!(available.get());
}

#[test]
fn a_failed_marker_record_without_replacement_quarantines_the_sources() {
    let available = Rc::new(Cell::new(false));
    let mut held = Unsettled::after_submit_error(
        true,
        || None,
        Loan {
            bytes: Rc::new(Cell::new([1, 2])),
            available: Rc::clone(&available),
        },
    );
    assert!(!Unsettled::reap(&mut held, |_| true));
    assert!(!available.get());
    // This fake lane is now terminal; disarm the test keeper without leaking the fake loan.
    drop(held.as_mut().unwrap().held.take());
    assert!(available.get());
}

#[test]
fn a_busy_lane_that_never_called_preparation_needs_no_replacement_fence() {
    let available = Rc::new(Cell::new(false));
    let loan = Loan {
        bytes: Rc::new(Cell::new([1, 2])),
        available: Rc::clone(&available),
    };
    assert!(Unsettled::after_submit_error(false, || panic!("work never ran"), loan).is_none());
    assert!(available.get());
}

struct FrameReceiver(Producer<FrameBox, Multi>);

impl LatticeTerminal for FrameReceiver {
    fn add_upstream(&self, _upstream: Arc<dyn LatticeSource>) {}
}

impl LatticeReceiver for FrameReceiver {
    fn push(&self, frame: FrameBox) {
        assert!(self.0.offer(frame).is_ok());
    }

    fn on_complete(&self) {}

    fn on_error(&self, _failure: Failure) {}
}

struct UnreachedEmbed;

impl Stage<()> for UnreachedEmbed {
    fn run(&self, _: &(), _: &StageCx<'_>) -> Result<Submitted, StageError> {
        panic!("Embed ran after the graph was killed");
    }
}

#[test]
fn an_admitted_graph_abandoned_before_embedding_does_not_retire_its_uploads() {
    let clock = StepClock::new();
    let (lanes, timelines) = FakeTimeline::pool_stepped(&["owner", "compute"], &clock);
    let owner = timelines[0].submit(Duration::from_nanos(10), &[]);
    let mut spec = StageGraphSpec::new();
    spec.stage(StageSpec {
        name: "Embed",
        lanes: vec![LaneId(1)],
    });
    let retirements = MpscQueue::<QuantumOutcome>::bounded(4);
    let retired = retirements.producer();
    let mut received = retirements.consumer();
    let graph = StageGraph::new_unattached(
        spec,
        vec![Arc::new(UnreachedEmbed)],
        GraphRuntime {
            lanes: Arc::clone(&lanes),
            clock: Clock::stepped(Arc::clone(&clock)),
            retries: Arc::default(),
            retry_backstop: DEFAULT_RETRY_BACKSTOP,
        },
        move |(), outcome| assert!(retired.offer(outcome).is_ok()),
    )
    .unwrap();
    let frames = MpscQueue::<FrameBox>::bounded(16);
    let mut queued = frames.consumer();
    let source = graph.source().unwrap();
    Arc::clone(&source).add_downstream(Arc::new(FrameReceiver(frames.producer())));
    drop(graph.start((), Vec::new(), Some(0)).unwrap());
    let table = Rc::new(Cell::new([1, 2]));
    let input = Rc::new(Cell::new([3, 4]));
    let available = Rc::new(Cell::new(false));
    let loan = |bytes: &Rc<_>| Loan {
        bytes: Rc::clone(bytes),
        available: Rc::clone(&available),
    };
    let mut active = Some(Unsettled::new(Some(owner), [loan(&table), loan(&input)]));
    let mut abandoned = None;
    let confirmed = |marker| lanes.reached(marker);

    graph.kill_all_and_complete();
    loop {
        let mut frame = None;
        source.pull(&mut |next| frame = Some(next), &mut |_| false, 1);
        if frame.is_none() {
            source.request(1);
            frame = queued.poll();
        }
        let Some(frame) = frame else { break };
        DefaultExecutor::new().run(frame);
    }
    assert!(matches!(received.poll(), Some(QuantumOutcome::Killed)));
    assert!(!confirmed(owner));
    finish_preparation(&mut active, &mut abandoned, false, confirmed);
    assert!(active.is_none());
    assert!(!Unsettled::reap(&mut abandoned, confirmed));
    assert!(!available.get());
    assert_eq!([table.get(), input.get()], [[1, 2], [3, 4]]);

    clock.advance_to(10);
    assert!(Unsettled::reap(&mut abandoned, confirmed));
    assert!(available.get());
    assert!(!Unsettled::reap(&mut abandoned, confirmed));
}
