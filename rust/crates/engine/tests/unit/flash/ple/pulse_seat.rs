use std::mem::take;
use std::sync::atomic::{AtomicUsize, Ordering};

use euhedral_core::{generics::AbstractExecutor, impls::DefaultExecutor};
use euhedral_data_structures::sync::ClaimCell;
use euhedral_io::{Continuation, IoDoneOwned, IoMemory};

use super::*;

type Read = (direct::Slot<Vec<u8>>, Continuation<IoDoneOwned<direct::Slot<Vec<u8>>>>);

struct PreparedPart {
    parts: PartSlots<Vec<u8>>,
    completion: prepared::PartGate,
}

impl Stage<()> for PreparedPart {
    fn run(&self, (): &(), cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        run_prepared_part(cx, 0, &self.parts, &self.completion)
    }
}

fn prepare(issued: &Arc<AtomicUsize>, cancel: CancelHandle) -> (Arc<PreparedPart>, Vec<Read>) {
    let part = Arc::new(PreparedPart {
        parts: PartSlots::new(PARTS),
        completion: prepared::PartGate::new(),
    });
    let published = Arc::clone(&part);
    let pending = Arc::new(ClaimCell::new(Vec::new()));
    let disk = Arc::clone(&pending);
    let issued = Arc::clone(issued);
    direct::burst::split(
        vec![0; 3 * direct::WIDTH],
        vec![(3, 128), (1, 0)],
        vec![0, 2],
        vec![0, 0, 1],
        cancel,
        move |_, _, slot, then| {
            issued.fetch_add(1, Ordering::Relaxed);
            disk.try_claim().unwrap().push((slot, then));
            Ok(())
        },
        Box::new(move |result| match result {
            Ok(loan) => {
                published.parts.publish(0, loan).unwrap();
                published.completion.settle(Ok(()));
            }
            Err(error) => published.completion.settle(Err(error)),
        }),
    )
    .unwrap();
    let reads = take(&mut *pending.try_claim().unwrap());
    assert_eq!(reads.len(), 2);
    (part, reads)
}

fn complete((mut slot, then): Read, value: u8) {
    // SAFETY: The burst planner gives this fake disk exclusive ownership of the checked record range.
    unsafe { slot.as_mut_ptr().write_bytes(value, direct::WIDTH) };
    DefaultExecutor::new().run(then(IoDoneOwned {
        buf: Some(slot),
        filled: direct::WIDTH,
        result: Ok(direct::WIDTH),
    }));
}

#[test]
fn pending_and_ready_parts_use_the_same_checked_burst_without_resubmission() {
    let issued = Arc::new(AtomicUsize::new(0));
    for (index, pending) in [true, false].into_iter().enumerate() {
        let graph = harness();
        let (part, mut reads) = prepare(&issued, CancelHandle::default());
        if pending {
            let initial = graph.run(part.as_ref(), &());
            assert!(initial.contract_breach().is_none() && initial.held);
            assert!(graph.gate_events().is_empty());
        }
        complete(reads.pop().unwrap(), 20);
        assert!(part.parts.get(0).is_none());
        complete(reads.pop().unwrap(), 10);
        assert_eq!(graph.gate_events().len(), usize::from(pending));
        let completed = graph.run(part.as_ref(), &());
        assert!(completed.result.is_ok() && !completed.held);
        let rows = part.parts.get(0).unwrap().as_chunks::<{ direct::WIDTH }>().0;
        assert_eq!(rows, &[[10; direct::WIDTH], [10; direct::WIDTH], [20; direct::WIDTH]]);
        assert_eq!(issued.load(Ordering::Relaxed), (index + 1) * 2);
    }
}

#[test]
fn cancel_drains_accepted_reads_before_failing_the_pulse_gate() {
    let issued = Arc::new(AtomicUsize::new(0));
    let graph = harness();
    let cancel = CancelHandle::default();
    let (part, mut reads) = prepare(&issued, cancel.clone());
    assert!(graph.run(part.as_ref(), &()).held);
    cancel.cancel();
    complete(reads.pop().unwrap(), 20);
    assert!(graph.gate_events().is_empty());
    complete(reads.pop().unwrap(), 10);
    assert!(matches!(graph.gate_events().as_slice(), [GateEvent::Failed(_)]));
    assert!(part.parts.get(0).is_none());
    assert_eq!(issued.load(Ordering::Relaxed), 2);
}

#[test]
fn published_bytes_do_not_release_the_stage_before_the_offer_gate_settles() {
    let graph = harness();
    let part = PreparedPart {
        parts: PartSlots::new(PARTS),
        completion: prepared::PartGate::new(),
    };
    assert!(part.parts.publish(0, vec![1, 2, 3]).is_ok());
    let pending = graph.run(&part, &());
    assert!(pending.held && graph.gate_events().is_empty());
    part.completion.settle(Ok(()));
    assert_eq!(graph.gate_events(), [GateEvent::Released]);
    let reoffered = graph.run(&part, &());
    assert!(reoffered.result.is_ok() && !reoffered.held);
}

type OrdinaryRead = ((usize, u64), Read);

struct OrdinaryPart {
    table: NgramRows,
    parts: Arc<PartSlots<Vec<u8>>>,
    pending: Arc<ClaimCell<Vec<OrdinaryRead>>>,
    cancel: CancelHandle,
}

impl Stage<()> for OrdinaryPart {
    fn run(&self, (): &(), cx: &StageCx<'_>) -> Result<Submitted, StageError> {
        let ids = [1, 0, 1];
        run_part(cx, 0, Some(&ids), &self.parts, |end| {
            let plan = owned_plan(&self.table, &ids, part_range(ids.len(), 0), GatherReads::Direct)?;
            let parts = Arc::clone(&self.parts);
            let pending = Arc::clone(&self.pending);
            plan.submit_linux(
                vec![0; ids.len() * direct::WIDTH],
                self.cancel.clone(),
                move |shard, offset, slot, then| {
                    pending.try_claim().unwrap().push(((shard, offset), (slot, then)));
                    Ok(())
                },
                Box::new(move |result| end(publish_owned(&parts, 0, result))),
            )
            .map_err(fatal)
        })
    }
}

#[test]
fn ordinary_identity_gather_drains_duplicate_reads_before_publish_or_cancel() {
    for cancelled in [false, true] {
        let graph = harness();
        let shard: Arc<dyn ShardBytes> = Arc::new(MemoryShard(vec![0; 256]));
        let part = OrdinaryPart {
            table: NgramRows::fp8(vec![shard], 2, 2, 128, 1.0).unwrap(),
            parts: Arc::new(PartSlots::new(PARTS)),
            pending: Arc::new(ClaimCell::new(Vec::new())),
            cancel: CancelHandle::default(),
        };
        assert!(graph.run(&part, &()).held);
        let mut reads = take(&mut *part.pending.try_claim().unwrap());
        assert_eq!(
            reads.iter().map(|(address, _)| *address).collect::<Vec<_>>(),
            [(0, 128), (0, 0), (0, 128)]
        );
        if cancelled {
            part.cancel.cancel();
        }
        complete(reads.pop().unwrap().1, 31);
        complete(reads.pop().unwrap().1, 20);
        assert!(graph.gate_events().is_empty());
        assert!(part.parts.get(0).is_none());
        complete(reads.pop().unwrap().1, 12);
        if cancelled {
            assert!(matches!(graph.gate_events().as_slice(), [GateEvent::Failed(_)]));
            assert!(part.parts.get(0).is_none());
        } else {
            assert_eq!(graph.gate_events(), [GateEvent::Released]);
            assert!(graph.run(&part, &()).result.is_ok());
            let records = part.parts.get(0).unwrap().as_chunks::<{ direct::WIDTH }>().0;
            assert_eq!(
                records,
                &[[12; direct::WIDTH], [20; direct::WIDTH], [31; direct::WIDTH]]
            );
            assert!(part.pending.try_claim().unwrap().is_empty());
        }
    }
}
