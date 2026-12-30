use super::*;

#[test]
fn a_complete_record_is_available_after_the_last_part_despite_a_mismatched_directory_checksum() {
    let mut rig = Rig::new();
    let expert = id(0, 1);
    let mut records = rig.banks[0].records().to_vec();
    records[1].crc32 ^= 1;
    rig.banks[0] = bank("bank0", records);

    let port = FakePort::new(&rig, true);
    let source = source(&rig, &port, 3);
    let memory = arena(&rig, 1);
    let probe = Arc::new(Probe::default());
    let started = read(&source, &memory, 0, expert, None, &no_cancel(), &probe).expect("started");
    assert!(matches!(started, Started::Reading));

    port.release(2, Fault::None);
    port.release(0, Fault::None);
    assert!(memory.is_leased(0));
    assert_eq!(probe.calls(), 0);

    port.release(0, Fault::None);
    assert!(!memory.is_leased(0));
    assert_eq!(probe.calls(), 1);
    assert_eq!(probe.outcome.get(), Some(&ReadOutcome::Complete));
    assert_eq!(slot_prefix(&memory, 0, rig.record(expert).len()), rig.record(expert));
}
