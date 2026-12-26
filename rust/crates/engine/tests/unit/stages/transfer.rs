use std::io;
use std::sync::Mutex;

use euhedral_graph::testing::{FakeTimeline, GateEvent, StageHarness};

use super::*;
use crate::residency::disk::{ReadDone, ReadPort, ReadSpec};
use euhedral_inference_model::residency::offload::WindowGeometry;

/// What a ledger told the reader, in order.
#[derive(Default)]
struct Told(Mutex<Vec<String>>);

impl Release for Told {
    fn slot_freed(&self, slot: usize, ticket: u64) {
        self.0.lock().unwrap().push(format!("free {slot} for {ticket}"));
    }

    fn abandon(&self, ticket: u64) {
        self.0.lock().unwrap().push(format!("abandon {ticket}"));
    }
}

impl Told {
    fn told(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

#[test]
fn a_copy_that_ended_hands_its_slot_back_once() {
    let (ledger, told) = (DiskLedger::new(7, vec![2].into()), Told::default());
    ledger.attempt(0);
    ledger.submitted(0);
    ledger.freed(0, &told);
    ledger.freed(0, &told);
    assert_eq!(told.told(), ["free 2 for 7"]);
}

#[test]
fn the_end_abandons_once_and_frees_only_the_slots_it_asked_for() {
    let (ledger, told) = (DiskLedger::new(3, vec![0, 1, 2].into()), Told::default());
    ledger.attempt(0);
    ledger.submitted(0);
    ledger.attempt(1);
    // The third use never reached its gate: the reader has not handed it a slot.
    ledger.end(&told);
    ledger.end(&told);
    assert_eq!(told.told(), ["abandon 3", "free 1 for 3"]);
    ledger.freed(0, &told);
    assert_eq!(told.told(), ["abandon 3", "free 1 for 3", "free 0 for 3"]);
}

#[test]
fn a_slot_never_copied_is_freed_behind_the_copy_that_still_holds_it() {
    // Two uses of one window slot: the second asked for it and never copied, the first is still being copied.
    let (ledger, told) = (DiskLedger::new(5, vec![4, 4].into()), Told::default());
    ledger.attempt(0);
    ledger.submitted(0);
    ledger.attempt(1);
    ledger.end(&told);
    assert_eq!(told.told(), ["abandon 5"], "nothing frees the slot under the copy");
    ledger.freed(0, &told);
    assert_eq!(told.told(), ["abandon 5", "free 4 for 5", "free 4 for 5"]);
}

#[test]
fn a_failed_read_is_kept_for_the_copy_that_would_have_used_it() {
    let ledger = DiskLedger::new(1, vec![0].into());
    assert_eq!(ledger.failure(), None);
    ledger.fail("short read".to_string());
    ledger.fail("second".to_string());
    assert_eq!(ledger.failure(), Some("short read"));
}

/// A port that records the reads it is asked for and ends none.
#[derive(Default)]
struct Recording(Mutex<Vec<u64>>);

impl ReadPort for Arc<Recording> {
    fn start(&self, spec: ReadSpec, _done: ReadDone) -> io::Result<()> {
        self.0.lock().unwrap().push(spec.offset);
        Ok(())
    }
    fn has_direct(&self) -> bool {
        false
    }
    fn file_len(&self) -> u64 {
        u64::MAX
    }
}

fn use_at(slot: usize, file_offset: u64) -> DiskUse {
    DiskUse {
        name: format!("w@{file_offset}"),
        file_offset,
        bytes: 100,
        slot,
    }
}

#[test]
fn quanta_register_their_reads_in_the_order_they_start() {
    let geometry = WindowGeometry {
        slots: 2,
        slot_bytes: 4096,
    };
    let kill = Arc::new(AtomicBool::new(false));
    for (first, second) in [(0x1000, 0x2000), (0x2000, 0x1000)] {
        let port = Arc::new(Recording::default());
        let reader = DiskReader::new(
            Arc::new(Arc::clone(&port)),
            geometry,
            Box::new(|work| {
                work();
                true
            }),
        );
        let tier = DiskTier::detached(reader, geometry);
        // Two quanta of different sequences read the same window slot: the one that started first is read first,
        // and the other waits behind its copy.
        let a = tier.register(&[use_at(0, first)], &kill).unwrap();
        let b = tier.register(&[use_at(0, second)], &kill).unwrap();
        assert_eq!(
            (a.ticket(), b.ticket()),
            (0, 1),
            "tickets follow the order of registration"
        );
        assert_eq!(
            *port.0.lock().unwrap(),
            [first],
            "the second quantum's read waits for the slot"
        );
    }
}

/// A port whose reads end when the test says.
#[derive(Default)]
struct Reads {
    pending: Mutex<Vec<(usize, ReadDone)>>,
    started: Mutex<usize>,
}

impl ReadPort for Arc<Reads> {
    fn start(&self, spec: ReadSpec, done: ReadDone) -> io::Result<()> {
        *self.started.lock().unwrap() += 1;
        self.pending.lock().unwrap().push((spec.slot, done));
        Ok(())
    }
    fn has_direct(&self) -> bool {
        false
    }
    fn file_len(&self) -> u64 {
        u64::MAX
    }
}

impl Reads {
    fn started(&self) -> usize {
        *self.started.lock().unwrap()
    }

    /// Ends the oldest read of `slot` as moving `moved` bytes, or failing.
    fn end(&self, slot: usize, result: io::Result<usize>) {
        let done = {
            let mut pending = self.pending.lock().unwrap();
            let index = pending
                .iter()
                .position(|(held, _)| *held == slot)
                .expect("a read of the slot");
            pending.remove(index).1
        };
        done(result);
    }
}

/// A tier over `slots` window slots, a quantum's copy of its first use, and the harness that takes its gates.
struct Copying {
    reads: Arc<Reads>,
    tier: Arc<DiskTier>,
    harness: StageHarness,
    kill: Arc<AtomicBool>,
}

/// The copy as a stage of the harness, over the ledger a quantum would carry.
struct Probe<'a> {
    copy: &'a DiskTransfer,
    ledger: Option<&'a Arc<DiskLedger>>,
}

impl Stage<()> for Probe<'_> {
    fn run(&self, _: &(), _: &StageCx<'_>) -> Result<Submitted, StageError> {
        Ok(Submitted::done())
    }

    fn pass_gate(&self, _: &(), gate: GateRef<'_>) -> bool {
        self.copy.claim(self.ledger.map(|ledger| &**ledger), gate)
    }
}

impl Copying {
    fn new() -> Copying {
        let geometry = WindowGeometry {
            slots: 1,
            slot_bytes: 4096,
        };
        let reads = Arc::new(Reads::default());
        let reader = DiskReader::new(
            Arc::new(Arc::clone(&reads)),
            geometry,
            Box::new(|work| {
                work();
                true
            }),
        );
        let (lanes, _) = FakeTimeline::pool(&["lane"]);
        Copying {
            reads,
            tier: DiskTier::detached(reader, geometry),
            harness: StageHarness::new(lanes),
            kill: Arc::new(AtomicBool::new(false)),
        }
    }

    fn register(&self) -> Arc<DiskLedger> {
        self.tier.register(&[use_at(0, 0)], &self.kill).unwrap()
    }

    fn copy(&self) -> DiskTransfer {
        DiskTransfer::new(Arc::clone(&self.tier), &use_at(0, 0), 0, DevicePtr::NULL)
    }

    /// The claim of the copy: `true` when its stage may be published at once.
    fn claim(&self, copy: &DiskTransfer, ledger: Option<&Arc<DiskLedger>>) -> bool {
        let passed = self.harness.pass_gate(&Probe { copy, ledger }, &());
        assert!(!(passed.open && passed.held), "a claim that opens takes no gate");
        passed.open
    }
}

#[test]
fn a_copy_is_published_when_its_bytes_are_in_and_waits_for_them_otherwise() {
    let rig = Copying::new();
    let (ledger, copy) = (rig.register(), rig.copy());
    assert!(!rig.claim(&copy, Some(&ledger)), "the read is still out");
    assert!(rig.harness.gate_events().is_empty());
    rig.reads.end(0, Ok(100));
    assert_eq!(rig.harness.gate_events(), [GateEvent::Released]);
    // A second quantum's read arrives before its copy asks: the claim is ready at once.
    rig.tier.reader().slot_freed(0, ledger.ticket());
    let next = rig.register();
    rig.reads.end(0, Ok(100));
    assert!(rig.claim(&copy, Some(&next)));
}

#[test]
fn a_copy_of_a_quantum_with_no_registered_reads_is_failed_at_its_gate_and_refused_at_its_run() {
    let rig = Copying::new();
    let copy = rig.copy();
    assert!(!rig.claim(&copy, None));
    assert!(matches!(
        rig.harness.gate_events().as_slice(),
        [GateEvent::Failed(StageError::Fatal(why))] if why.contains("no disk reads")
    ));
    assert!(matches!(copy.admit(None), Err(StageError::Fatal(why)) if why.contains("no disk reads")));
}

#[test]
fn a_copy_of_a_failed_read_is_failed_at_its_gate_whether_it_waited_or_came_late() {
    for waited in [true, false] {
        let rig = Copying::new();
        let (ledger, copy) = (rig.register(), rig.copy());
        if waited {
            assert!(!rig.claim(&copy, Some(&ledger)));
        }
        rig.reads.end(0, Err(io::Error::other("no disk")));
        if !waited {
            assert!(!rig.claim(&copy, Some(&ledger)), "a failed read is never ready");
        }
        assert!(
            matches!(
                rig.harness.gate_events().as_slice(),
                [GateEvent::Failed(StageError::Fatal(why))] if why.contains("no disk")
            ),
            "waited: {waited}: {:?}",
            rig.harness.gate_events()
        );
    }
}

#[test]
fn a_copy_does_not_run_once_a_read_of_its_quantum_failed() {
    let rig = Copying::new();
    let (ledger, copy) = (rig.register(), rig.copy());
    assert!(copy.admit(Some(&ledger)).is_ok());
    ledger.fail("the artifact ended".to_string());
    assert!(matches!(copy.admit(Some(&ledger)), Err(StageError::Fatal(why)) if why == "the artifact ended"));
}

#[test]
fn a_queued_copy_that_ended_hands_its_window_slot_to_the_next_read() {
    let rig = Copying::new();
    let (first, copy) = (rig.register(), rig.copy());
    let _second = rig.register();
    rig.reads.end(0, Ok(100));
    assert_eq!(rig.reads.started(), 1, "the slot is the first copy's until it ends");
    assert!(rig.claim(&copy, Some(&first)));
    copy.queued(&first, None);
    assert_eq!(rig.reads.started(), 2);
}

#[test]
fn the_end_of_a_quantum_fails_the_copy_that_waits_and_frees_the_slot_for_the_next() {
    let rig = Copying::new();
    let (first, copy) = (rig.register(), rig.copy());
    let _second = rig.register();
    assert!(!rig.claim(&copy, Some(&first)));
    copy.ended(Some(&first));
    assert!(matches!(
        rig.harness.gate_events().as_slice(),
        [GateEvent::Failed(StageError::Fatal(_))]
    ));
    // The read in flight is discarded when it arrives, and the next quantum's read follows it.
    rig.reads.end(0, Ok(100));
    assert_eq!(rig.reads.started(), 2);
    copy.ended(None);
}

#[path = "disk_write.rs"]
mod disk_write;
