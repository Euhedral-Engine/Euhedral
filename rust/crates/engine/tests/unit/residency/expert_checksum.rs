use std::io::ErrorKind;

use super::*;

#[test]
fn a_verified_record_reports_corruption_after_all_parts_release_the_loan() {
    for corrupt in [false, true] {
        let rig = Rig::new();
        let expert = id(0, 1);
        let mut port = FakePort::new(&rig, true);
        if corrupt {
            let offset = rig.layout().record(expert).expect("record").offset as usize;
            Arc::get_mut(&mut port).expect("unshared fake").bytes[offset + 4096] ^= 1;
        }
        let source = source(&rig, &port, 3).verify_records();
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
        if corrupt {
            assert!(matches!(
                probe.outcome.get(),
                Some(ReadOutcome::Failed(ExpertError::Read {
                    kind: ErrorKind::InvalidData,
                    ..
                }))
            ));
        } else {
            assert_eq!(probe.outcome.get(), Some(&ReadOutcome::Complete));
        }
    }
}
