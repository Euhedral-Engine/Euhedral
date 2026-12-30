use super::*;

#[test]
fn inline_and_deferred_admission_keep_their_own_server_authorities() {
    let queue = MpscQueue::<Message>::new(4);
    let prefix_scopes = Arc::new(Mutex::new(Vec::new()));
    let fake = Fake {
        refuse: true,
        external_retired: true,
        dropped: Arc::new(AtomicBool::new(false)),
        prefix_scopes: Some(Arc::clone(&prefix_scopes)),
    };
    let limits = Limits {
        vocabulary: 8,
        capacity: 64,
        chunk: 2,
    };
    let engine = FlashEngine::over(fake, limits, &queue, Box::new(run_inline));
    let told = Arc::new(Mutex::new(Vec::new()));
    let first = Arc::new(());
    let second = Arc::new(());
    let longer = || {
        let mut request = request(&told);
        request.prompt.push(3);
        request
    };
    assert!(
        engine
            .generate_scoped(longer(), CancelHandle::default(), Some(Arc::clone(&first)))
            .is_ok()
    );
    assert!(
        engine
            .mailbox
            .try_with(|_| {
                assert!(
                    engine
                        .generate_scoped(longer(), CancelHandle::default(), Some(Arc::clone(&second)))
                        .is_ok()
                );
                assert_eq!(prefix_scopes.lock().unwrap().len(), 1);
            })
            .is_ok()
    );
    engine.mailbox.drive();
    assert!(engine.generate(longer(), CancelHandle::default()).is_ok());
    let observed = prefix_scopes.lock().unwrap();
    let [inline, deferred] = observed.as_slice() else {
        panic!("expected inline and deferred authority")
    };
    assert!(Arc::ptr_eq(inline, &first));
    assert!(Arc::ptr_eq(deferred, &second));
    assert_eq!(told.lock().unwrap().len(), 3);
}
