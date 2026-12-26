use super::*;

#[test]
fn a_discarded_expert_read_completion_fails_the_load_once_and_releases_its_returned_buffer() {
    let rig = Rig::new();
    let port = FakePort::new(&rig, true);
    let source = source(&rig, &port, 2);
    let memory = arena(&rig, 1);
    let probe = Arc::new(Probe::default());
    read(&source, &memory, 0, id(0, 0), None, &no_cancel(), &probe).expect("started");

    let Held { memory: part, then, .. } = locked(&port.held).remove(0).unwrap();
    let len = part.len();
    drop(then(IoDoneOwned {
        buf: Some(part),
        result: Ok(len),
        filled: len,
    }));
    assert_eq!(probe.calls(), 0);
    port.release_all();
    assert_eq!(probe.calls(), 1);
    assert!(matches!(
        probe.outcome.get(),
        Some(ReadOutcome::Failed(ExpertError::Read {
            kind: io::ErrorKind::Interrupted,
            ..
        }))
    ));
    assert!(!memory.is_leased(0));
}

#[test]
fn an_expert_read_callback_dropped_before_its_frame_still_settles_the_load() {
    let rig = Rig::new();
    let port = FakePort::new(&rig, true);
    let source = source(&rig, &port, 2);
    let memory = arena(&rig, 1);
    let probe = Arc::new(Probe::default());
    read(&source, &memory, 0, id(0, 0), None, &no_cancel(), &probe).expect("started");

    let Held { memory: part, then, .. } = locked(&port.held).remove(0).unwrap();
    forget(part);
    drop(then);
    assert_eq!(probe.calls(), 0);
    port.release_all();
    assert_eq!(probe.calls(), 1);
    assert_eq!(probe.outcome.get(), Some(&ReadOutcome::Lost));
    assert!(
        memory.is_leased(0),
        "the missing callback never confirmed return of the write part"
    );
}
