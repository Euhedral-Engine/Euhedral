use euhedral_graph::testing::{FakeTimeline, GateEvent, StageHarness};

use super::*;

#[test]
fn only_resident_prompt_chunks_at_least_the_baseline_width_issue_on_separate_frames() {
    let width = PREFILL_CHUNK_TOKENS as usize;
    for rows in [1, 2, 16, width - 1, width, 868, 7936] {
        assert!(!gather_in_frame(false, rows));
        assert_eq!(gather_in_frame(true, rows), rows >= width);
    }
}

struct Part {
    records: Option<usize>,
    published: PartSlots<u8>,
    pending: Arc<Handoff<GatherEnd>>,
}

impl Part {
    fn new(records: Option<usize>) -> Self {
        Self {
            records,
            published: PartSlots::new(PARTS),
            pending: Handoff::new(),
        }
    }
}

impl Stage<bool> for Part {
    fn run(&self, refuse: &bool, cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        let ids = self.records.map(|count| vec![0; count]);
        run_part(cx, 0, ids.as_deref(), &self.published, |end| {
            if *refuse {
                return Err(fatal("loan refused"));
            }
            self.pending.send(end);
            Ok(())
        })
    }
}

fn harness() -> StageHarness {
    let (pool, _) = FakeTimeline::pool(&["host"]);
    StageHarness::new(pool)
}

#[test]
fn a_published_part_completes_its_reoffered_frame_without_another_read() {
    let graph = harness();
    let part = Part::new(Some(512));
    let first = graph.run(&part, &false);
    assert!(first.contract_breach().is_none() && first.held);
    assert!(matches!(first.result, Err(StageError::Held)));
    assert!(graph.gate_events().is_empty());
    part.published.publish(0, 7).unwrap();
    part.pending.take().unwrap()(Ok(()));
    assert_eq!(graph.gate_events(), [GateEvent::Released]);
    let reoffered = graph.run(&part, &true);
    assert!(reoffered.result.is_ok() && !reoffered.held);
    assert_eq!(graph.gate_events(), [GateEvent::Released]);
    assert_eq!(part.published.get(0), Some(&7));
}

#[test]
fn an_empty_part_finishes_immediately_and_missing_ids_fail_before_taking_a_gate() {
    let graph = harness();
    let empty = graph.run(&Part::new(Some(0)), &true);
    assert!(empty.result.is_ok() && !empty.held);
    let missing = graph.run(&Part::new(None), &true);
    assert!(!missing.held);
    assert!(matches!(missing.result, Err(StageError::Fatal(why)) if why.contains("before the n-gram ids")));
    assert!(graph.gate_events().is_empty());
}

#[test]
fn a_refused_start_or_failed_read_fails_the_held_part_once() {
    for refuse in [false, true] {
        let graph = harness();
        let part = Part::new(Some(512));
        let run = graph.run(&part, &refuse);
        assert!(run.contract_breach().is_none() && run.held);
        assert!(matches!(run.result, Err(StageError::Held)));
        if !refuse {
            assert!(graph.gate_events().is_empty());
            part.pending.take().unwrap()(Err(fatal("read failed")));
        }
        let reason = if refuse { "loan refused" } else { "read failed" };
        assert_eq!(graph.gate_events(), [GateEvent::Failed(fatal(reason))]);
        assert!(part.pending.take().is_none());
        assert!(part.published.get(0).is_none());
    }
}

#[cfg(target_os = "linux")]
#[path = "pulse_seat.rs"]
mod pulse_seat;
