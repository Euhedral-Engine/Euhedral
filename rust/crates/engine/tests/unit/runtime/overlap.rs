use super::*;

struct HeldLayer {
    drained: Arc<Handoff<()>>,
    ended: Mutex<Option<Callback>>,
    drains: AtomicU64,
    forces: AtomicU64,
}

impl Default for HeldLayer {
    fn default() -> Self {
        Self {
            drained: Handoff::new(),
            ended: Mutex::new(None),
            drains: AtomicU64::new(0),
            forces: AtomicU64::new(0),
        }
    }
}

impl Drains for HeldLayer {
    fn drain(&self) {
        self.drains.fetch_add(1, Ordering::AcqRel);
    }

    fn when_drained(&self, callback: Callback) -> Result<(), Callback> {
        *self.ended.lock().unwrap() = Some(callback);
        self.drained.send(());
        Ok(())
    }

    fn force(&self) {
        self.forces.fetch_add(1, Ordering::AcqRel);
    }
}

fn start_close(teardown: &Arc<Teardown>, closing: Closing) -> (Arc<Handoff<Ended>>, thread::JoinHandle<()>) {
    let result = Handoff::new();
    let send = Arc::clone(&result);
    let teardown = Arc::clone(teardown);
    let worker = thread::spawn(move || send.send(teardown.close_by(closing)));
    (result, worker)
}

#[test]
fn a_second_graceful_close_keeps_the_first_deadline_and_shares_its_result() {
    let (host, tasks, _, _) = host_and_tasks(|frame, _reason| drop(frame));
    let teardown = Teardown::new(host, tasks);
    let held = Arc::new(HeldLayer::default());
    let joined = Handoff::new();
    teardown.joined.set(Arc::clone(&joined)).unwrap();
    teardown.hold_layers(vec![Arc::clone(&held) as Arc<dyn Drains>]);

    let (first, leader) = start_close(&teardown, Closing::within(HANG));
    held.drained
        .wait(HANG)
        .expect("the first graceful close never reached the held layer");
    let (second, follower) = start_close(&teardown, Closing::Within(Instant::now()));
    joined
        .wait(HANG)
        .expect("the second graceful close did not join the first");
    assert!(!first.is_set());
    assert!(!second.is_set());
    assert_eq!(held.drains.load(Ordering::Acquire), 1);
    assert_eq!(held.forces.load(Ordering::Acquire), 0);

    let retired = held.ended.lock().unwrap().take().unwrap();
    retired();
    assert_eq!(
        first.wait(HANG).expect("the first graceful close never finished"),
        Ended::Graceful
    );
    assert_eq!(
        second.wait(HANG).expect("the joined graceful close never finished"),
        Ended::Graceful
    );
    assert_eq!(teardown.close_by(Closing::Forced), Ended::Graceful);
    leader.join().unwrap();
    follower.join().unwrap();
}

#[test]
fn a_forced_close_overrides_a_held_graceful_close_and_shares_its_result() {
    let (host, tasks, _, _) = host_and_tasks(|frame, _reason| drop(frame));
    let teardown = Teardown::new(host, tasks);
    let top = Arc::new(HeldLayer::default());
    let bottom = Arc::new(HeldLayer::default());
    teardown.hold_layers(vec![
        Arc::clone(&top) as Arc<dyn Drains>,
        Arc::clone(&bottom) as Arc<dyn Drains>,
    ]);

    let (first, leader) = start_close(&teardown, Closing::within(HANG));
    top.drained
        .wait(HANG)
        .expect("the graceful close never reached the top layer");
    let (second, force) = start_close(&teardown, Closing::Forced);
    assert_eq!(
        second
            .wait(HANG)
            .expect("the forced close waited for graceful retirement"),
        Ended::Forced
    );
    assert_eq!(
        first
            .wait(HANG)
            .expect("the graceful caller did not receive the forced result"),
        Ended::Forced
    );

    let retired = top.ended.lock().unwrap().take().unwrap();
    retired();
    assert_eq!(top.forces.load(Ordering::Acquire), 1);
    assert_eq!(bottom.forces.load(Ordering::Acquire), 1);
    assert_eq!(bottom.drains.load(Ordering::Acquire), 0);
    assert_eq!(teardown.close_by(Closing::within(HANG)), Ended::Forced);
    leader.join().unwrap();
    force.join().unwrap();
}
