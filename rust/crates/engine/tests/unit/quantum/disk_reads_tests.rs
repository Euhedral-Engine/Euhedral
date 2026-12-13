use std::io;
use std::sync::Mutex;

use super::*;
use crate::residency::disk::{DiskReader, ReadDone, ReadPort, ReadSpec};
use euhedral_inference_model::residency::offload::WindowGeometry;

/// A port that records the offsets of the reads started and ends them when told.
#[derive(Default)]
struct Started(Mutex<Vec<u64>>, Mutex<Vec<ReadDone>>);

impl Started {
    fn end_oldest(&self, bytes: usize) {
        let done = self.1.lock().unwrap().remove(0);
        done(Ok(bytes));
    }
}

impl ReadPort for Arc<Started> {
    fn start(&self, spec: ReadSpec, done: ReadDone) -> io::Result<()> {
        self.0.lock().unwrap().push(spec.offset);
        self.1.lock().unwrap().push(done);
        Ok(())
    }
    fn has_direct(&self) -> bool {
        false
    }
    fn file_len(&self) -> u64 {
        u64::MAX
    }
}

fn tier() -> (Arc<DiskTier>, Arc<Started>) {
    let geometry = WindowGeometry {
        slots: 1,
        slot_bytes: 4096,
    };
    let port = Arc::new(Started::default());
    let reader = DiskReader::new(
        Arc::new(Arc::clone(&port)),
        geometry,
        Box::new(|work| {
            work();
            true
        }),
    );
    (DiskTier::detached(reader, geometry), port)
}

fn use_at(file_offset: u64) -> DiskUse {
    DiskUse {
        name: format!("w@{file_offset}"),
        file_offset,
        bytes: 100,
        slot: 0,
    }
}

fn kill() -> Arc<AtomicBool> {
    Arc::default()
}

#[test]
fn a_view_with_no_disk_use_or_a_plan_with_no_tier_registers_nothing() {
    let (tier, port) = tier();
    assert!(register_reads(Some(&tier), &[], &kill()).unwrap().is_none());
    assert!(register_reads(None, &[use_at(0x1000)], &kill()).unwrap().is_none());
    assert!(port.0.lock().unwrap().is_empty());
}

#[test]
fn quanta_register_their_reads_in_the_order_they_start() {
    let (tier, port) = tier();
    let first = register_reads(Some(&tier), &[use_at(0x1000)], &kill())
        .unwrap()
        .unwrap();
    let second = register_reads(Some(&tier), &[use_at(0x2000)], &kill())
        .unwrap()
        .unwrap();
    assert_eq!((first.1.ticket(), second.1.ticket()), (0, 1));
    assert_eq!(*port.0.lock().unwrap(), [0x1000], "the second waits for the slot");
}

#[test]
fn a_quantum_refused_after_its_reads_registered_ends_them_and_one_started_keeps_them() {
    let (tier, port) = tier();
    let refused = register_reads(Some(&tier), &[use_at(0x1000)], &kill()).unwrap();
    let waiting = register_reads(Some(&tier), &[use_at(0x2000)], &kill()).unwrap();
    let started: Result<(), StartError> = Ok(());
    end_reads_if_refused(&waiting, &started);
    end_reads_if_refused(&None, &Err::<(), _>(StartError::Closed));
    port.end_oldest(100);
    assert_eq!(
        *port.0.lock().unwrap(),
        [0x1000],
        "the first quantum's bytes still wait for its copy"
    );
    // Refused, the first quantum reads no more: its slot is free again once its read has ended.
    let failed: Result<(), StartError> = Err(StartError::Prepare("no record".to_string()));
    end_reads_if_refused(&refused, &failed);
    assert_eq!(*port.0.lock().unwrap(), [0x1000, 0x2000]);
}
