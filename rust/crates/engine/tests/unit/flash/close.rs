use std::thread;

use super::*;

#[test]
fn a_running_request_retains_its_sequence_and_reports_that_it_is_active() {
    let (engine, dropped, _queue) = engine(false, Box::new(run_inline));
    let told = Arc::new(Mutex::new(Vec::new()));
    assert!(engine.generate(request(&told), CancelHandle::default()).is_ok());

    assert_eq!(engine.close_for_model(Duration::ZERO), Err(CloseRefusal::Active));
    assert!(!dropped.load(Ordering::SeqCst));
    assert!(told.lock().unwrap().is_empty());
}

#[test]
fn an_idle_sequence_with_unconfirmed_external_work_is_retained() {
    let (engine, dropped, _queue) = engine_with_external_retirement(false, false, Box::new(run_inline));

    assert_eq!(
        engine.close_for_model(Duration::ZERO),
        Err(CloseRefusal::ExternalRetirement)
    );
    assert!(!dropped.load(Ordering::SeqCst));
}

#[test]
fn a_spent_close_while_the_idle_owner_is_claimed_leaves_it_in_the_mailbox() {
    let (engine, dropped, _queue) = engine(false, Box::new(run_inline));
    let mailbox = Arc::clone(&engine.mailbox);
    mailbox
        .with(|_| {
            let outcome = thread::spawn(move || engine.close_for_model(Duration::ZERO))
                .join()
                .unwrap();
            assert_eq!(outcome, Err(CloseRefusal::Deadline));
        })
        .unwrap();

    assert!(mailbox.idle_now());
    assert!(!dropped.load(Ordering::SeqCst));
}
