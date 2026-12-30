use super::*;

#[test]
fn a_refused_owner_nudge_delivers_the_launch_failure_once_before_generate_returns() {
    let caller = std::thread::current().id();
    let told = Arc::new(Mutex::new(Vec::new()));
    let (engine, _, _queue) = engine(true, Box::new(|_| false));
    let mut request = request(&told);
    request.listener = Box::new(CallerListener {
        caller,
        told: Told(Arc::clone(&told)),
    });

    assert!(engine.generate(request, CancelHandle::default()).is_ok());
    assert!(matches!(told.lock().unwrap().as_slice(), [failure] if failure.contains("no lane")));
}

struct CallerListener {
    caller: std::thread::ThreadId,
    told: Told,
}

impl GenerationListener for CallerListener {
    fn prefill_done(&mut self, _: Instant) {}
    fn token(&mut self, _: u32, _: Instant) {}
    fn quantum(&mut self, _: QuantumEvent) {}

    fn finished(&mut self, outcome: GenerationOutcome) {
        assert_eq!(std::thread::current().id(), self.caller);
        self.told.finished(outcome);
    }
}
