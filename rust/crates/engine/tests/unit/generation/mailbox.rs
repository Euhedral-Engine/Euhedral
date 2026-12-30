use super::*;
use std::hint::black_box;
use std::mem;
use std::panic;
use std::sync::Barrier;
use std::sync::atomic::AtomicUsize;
use std::thread;
use std::time::Instant;

use euhedral_data_structures::queues::MpscQueue;

use crate::state::Flight;
use euhedral_inference_runtime::Handoff;

use super::super::source::may_end;

/// How long a posted message may wait for its turn before the test fails.
const BOUND: Duration = Duration::from_secs(1);

/// A hand-off that tells the test the delivery entered, and one that releases it.
type Gate = (Arc<Handoff<()>>, Arc<Handoff<()>>);
type Work = Box<dyn FnOnce() + Send>;
type Queued = (Arc<Mailbox<Probe>>, Arc<Address<Probe>>, Consumer<Work, Single>);

/// What a test owner does in a turn.
struct Probe {
    inbox: Consumer<usize, Single>,
    /// Each message handled, by value.
    handled: Vec<u32>,
    /// Whether a turn is running now.
    inside: AtomicBool,
    /// Turns that found another running.
    overlaps: Arc<AtomicUsize>,
    /// The number of messages handled.
    total: Arc<AtomicUsize>,
    /// The number of turns.
    turns: Arc<AtomicUsize>,
    /// Sent once `total` reaches the number a round waits for.
    goals: Vec<(usize, Arc<Handoff<()>>)>,
    /// Burn this many iterations after the inbox is empty, so that a post can land late in the turn.
    linger: usize,
    /// Finish (ending the owner's work) when this message is handled.
    last: Option<usize>,
    done: Option<Arc<Done>>,
    /// The listener of a request in flight: told only when the owner abandons it.
    flying: Option<Arc<Done>>,
    address: Option<Arc<Address<Probe>>>,
    /// What a claim from inside the turn got.
    claimed_inside: Option<Arc<AtomicBool>>,
    /// Set to whether `ask` and `close` from inside the turn answered nothing, at once.
    asked_inside: Option<Arc<AtomicBool>>,
    /// A request is in flight.
    busy: bool,
    /// Turns that post a message to the owner from inside the turn, which they are the holder of.
    repost: usize,
    /// The turn panics, after it took in what arrived.
    panics: bool,
    /// `shut` ends the request in flight (its listener is told); else it ignores the cancel.
    obeys_shut: bool,
    /// The number of times `shut` was called.
    shuts: Arc<AtomicUsize>,
    /// The listener of the request `shut` ends.
    listener: Option<Arc<Done>>,
    /// The marker `shut` leaves after the outcomes.
    marker: Option<Arc<Done>>,
}

struct Done {
    address: Arc<Address<Probe>>,
    admitted: Arc<Handoff<bool>>,
    /// The delivery panics.
    panics: bool,
    /// The delivery tells that it entered, then waits to be released: a listener that blocks in `finished`.
    gate: Option<Gate>,
    /// The shutdown's marker, not an outcome.
    barrier: Option<Arc<Handoff<()>>>,
}

impl Probe {
    fn new(inbox: Consumer<usize, Single>) -> Probe {
        Probe {
            inbox,
            handled: Vec::new(),
            inside: AtomicBool::new(false),
            overlaps: Arc::new(AtomicUsize::new(0)),
            total: Arc::new(AtomicUsize::new(0)),
            turns: Arc::new(AtomicUsize::new(0)),
            goals: Vec::new(),
            linger: 0,
            last: None,
            done: None,
            flying: None,
            address: None,
            claimed_inside: None,
            asked_inside: None,
            busy: false,
            repost: 0,
            panics: false,
            obeys_shut: true,
            shuts: Arc::new(AtomicUsize::new(0)),
            listener: None,
            marker: None,
        }
    }
}

impl Turn for Probe {
    type Message = usize;
    type Finished = Arc<Done>;

    fn turn(&mut self) {
        if self.inside.swap(true, Ordering::SeqCst) {
            self.overlaps.fetch_add(1, Ordering::SeqCst);
        }
        self.turns.fetch_add(1, Ordering::SeqCst);
        let mut ended = false;
        while let Some(message) = self.inbox.poll() {
            self.handled.push(message as u32);
            ended |= self.last == Some(message);
            let total = self.total.fetch_add(1, Ordering::SeqCst) + 1;
            for (goal, handoff) in &self.goals {
                if *goal == total {
                    handoff.send(());
                }
            }
        }
        for step in 0..self.linger {
            black_box(step);
        }
        if let Some(address) = &self.address {
            if let Some(seen) = &self.claimed_inside
                && let Some(mailbox) = address.mailbox()
            {
                seen.store(mailbox.with(|_| ()).is_some(), Ordering::SeqCst);
            }
            if let Some(refused) = &self.asked_inside
                && let Some(mailbox) = address.mailbox()
            {
                let (asked, closed) = (mailbox.ask(false, |_| ()), mailbox.close());
                refused.store(asked.is_none() && closed.is_none(), Ordering::SeqCst);
            }
            if self.repost > 0 {
                self.repost -= 1;
                address.post(1_000_000);
            }
        }
        assert!(!self.panics, "the turn panicked");
        if ended {
            self.last = None;
        } else {
            self.done = None;
        }
        self.inside.store(false, Ordering::SeqCst);
    }

    fn take_finished(&mut self) -> Vec<Arc<Done>> {
        self.done.take().into_iter().chain(self.marker.take()).collect()
    }

    fn into_barrier(finished: Arc<Done>) -> Result<Arc<Handoff<()>>, Arc<Done>> {
        match &finished.barrier {
            Some(barrier) => Ok(Arc::clone(barrier)),
            None => Err(finished),
        }
    }

    fn abandon(&mut self, _why: &str) -> Vec<Arc<Done>> {
        self.busy = false;
        self.done.take().into_iter().chain(self.flying.take()).collect()
    }

    fn deliver(finished: Arc<Done>) {
        assert!(!finished.panics, "the listener panicked");
        if let Some((entered, release)) = &finished.gate {
            entered.send(());
            release.wait(BOUND).expect("the test releases the listener");
        }
        // A listener that starts the next request from here: it needs the claim.
        let admitted = finished
            .address
            .mailbox()
            .is_some_and(|mailbox| mailbox.with(|_| ()).is_some());
        finished.admitted.send(admitted);
    }

    fn shut(&mut self, idle: Arc<Handoff<()>>) {
        self.shuts.fetch_add(1, Ordering::SeqCst);
        if self.busy && !self.obeys_shut {
            // A request that never acknowledges the cancel: the signal never comes.
            return;
        }
        if self.busy {
            self.busy = false;
            self.done = self.listener.take();
        }
        // As the owner does: the marker follows the outcomes, in the same list.
        self.marker = Some(Arc::new(Done {
            address: Address::new(),
            admitted: Handoff::new(),
            panics: false,
            gate: None,
            barrier: Some(idle),
        }));
    }

    fn idle(&self) -> bool {
        !self.busy
    }
}

/// A mailbox whose hand-offs to a worker run on a thread of their own.
fn threaded(probe: impl FnOnce(Consumer<usize, Single>) -> Probe) -> (Arc<Mailbox<Probe>>, Arc<Address<Probe>>) {
    mailbox_of(
        probe,
        Box::new(|work: Work| {
            thread::spawn(work);
            true
        }),
    )
}

/// A mailbox whose hand-offs wait in a queue for the test to run.
fn queued(probe: impl FnOnce(Consumer<usize, Single>) -> Probe) -> Queued {
    let handoffs = MpscQueue::<Work>::new(8);
    let producer = handoffs.producer();
    let (mailbox, address) = mailbox_of(probe, Box::new(move |work: Work| producer.offer(work).is_ok()));
    (mailbox, address, handoffs.consumer())
}

fn mailbox_of(
    probe: impl FnOnce(Consumer<usize, Single>) -> Probe,
    spawn: Spawn,
) -> (Arc<Mailbox<Probe>>, Arc<Address<Probe>>) {
    let queue = MpscQueue::<usize>::new(8);
    let producer = queue.producer();
    let owner = probe(queue.consumer());
    let mailbox = Arc::new(Mailbox::new(owner, producer, spawn));
    let address = Address::new();
    address.set(&mailbox);
    (mailbox, address)
}

#[test]
fn messages_from_8_threads_are_each_handled_once_and_turns_never_overlap() {
    const POSTERS: usize = 8;
    const EACH: usize = 10_000;
    let all = Handoff::new();
    let (mailbox, _address) = threaded(|inbox| {
        let mut probe = Probe::new(inbox);
        probe.goals = vec![(POSTERS * EACH, Arc::clone(&all))];
        probe
    });
    let (overlaps, total) = mailbox
        .with(|probe| (Arc::clone(&probe.overlaps), Arc::clone(&probe.total)))
        .expect("free");
    for poster in 0..POSTERS {
        let mailbox = Arc::clone(&mailbox);
        thread::spawn(move || {
            for message in 0..EACH {
                mailbox.post(poster * EACH + message);
            }
        });
    }
    // Detached posters: a lost message fails here at the bound instead of hanging a join.
    assert!(
        all.wait(Duration::from_secs(10)).is_ok(),
        "only {} of {} messages were handled",
        total.load(Ordering::SeqCst),
        POSTERS * EACH
    );
    assert_eq!(overlaps.load(Ordering::SeqCst), 0, "two turns overlapped");
    assert_eq!(total.load(Ordering::SeqCst), POSTERS * EACH);
    // The last handled message's turn may still be running on a poster: the claim is taken when it ends.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut handled = loop {
        if let Some(handled) = mailbox.with(|probe| mem::take(&mut probe.handled)) {
            break handled;
        }
        assert!(
            Instant::now() < deadline,
            "the claim was never given back after the last turn"
        );
    };
    handled.sort_unstable();
    assert!(
        handled.iter().copied().eq(0..(POSTERS * EACH) as u32),
        "a message was lost or handled twice"
    );
}

#[test]
fn a_post_that_races_the_end_of_a_turn_is_handled() {
    const ROUNDS: usize = 2_000;
    const POSTERS: usize = 3;
    let goals: Vec<Arc<Handoff<()>>> = (0..ROUNDS).map(|_| Handoff::new()).collect();
    let (mailbox, _address) = threaded(|inbox| {
        let mut probe = Probe::new(inbox);
        probe.linger = 300;
        probe.goals = goals
            .iter()
            .enumerate()
            .map(|(round, goal)| ((round + 1) * POSTERS, Arc::clone(goal)))
            .collect();
        probe
    });
    let start = Arc::new(Barrier::new(POSTERS + 1));
    for poster in 0..POSTERS {
        let (mailbox, start) = (Arc::clone(&mailbox), Arc::clone(&start));
        // Detached: a round that fails leaves the posters at the barrier, and the test must not wait for them.
        thread::spawn(move || {
            for round in 0..ROUNDS {
                start.wait();
                mailbox.post(round * POSTERS + poster);
            }
        });
    }
    for (round, goal) in goals.iter().enumerate() {
        start.wait();
        assert!(
            goal.wait(BOUND).is_ok(),
            "round {round}: a message was posted and no turn ran for it"
        );
    }
}

#[test]
fn the_claim_is_free_when_pending_is_loaded_after_a_release() {
    let (mailbox, _address, _handoffs) = queued(Probe::new);
    let held = Arc::new(AtomicUsize::new(0));
    let looks = Arc::new(AtomicUsize::new(0));
    let (held_by_look, looks_by_look) = (Arc::clone(&held), Arc::clone(&looks));
    mailbox.on_look(move |claimed| {
        looks_by_look.fetch_add(1, Ordering::SeqCst);
        if claimed {
            held_by_look.fetch_add(1, Ordering::SeqCst);
        }
    });
    mailbox.post(1);
    assert!(looks.load(Ordering::SeqCst) > 0, "no look was made");
    assert_eq!(
        held.load(Ordering::SeqCst),
        0,
        "pending was loaded while the claim was held: a post that lost the claim after the load is stranded"
    );
}

#[test]
fn a_claim_from_outside_while_a_turn_runs_is_refused() {
    let (mailbox, address, _handoffs) = queued(Probe::new);
    let seen = Arc::new(AtomicBool::new(true));
    mailbox
        .with(|probe| {
            probe.address = Some(Arc::clone(&address));
            probe.claimed_inside = Some(Arc::clone(&seen));
        })
        .expect("free");
    mailbox.post(1);
    assert!(!seen.load(Ordering::SeqCst), "a claim was granted during a turn");
    assert!(mailbox.with(|_| ()).is_some(), "the claim is free after the turn");
}

#[test]
fn a_finished_outcome_is_delivered_after_the_claim_is_released() {
    let (mailbox, address, _handoffs) = queued(Probe::new);
    let admitted = Handoff::new();
    mailbox
        .with(|probe| {
            probe.last = Some(7);
            probe.done = Some(Arc::new(Done {
                address: Arc::clone(&address),
                admitted: Arc::clone(&admitted),
                panics: false,
                gate: None,
                barrier: None,
            }));
        })
        .expect("free");
    mailbox.post(7);
    assert_eq!(
        admitted.wait(BOUND),
        Ok(true),
        "the listener could not start the next request from the outcome"
    );
}

#[test]
fn a_message_that_arrives_while_a_thread_outside_holds_the_claim_goes_to_a_worker() {
    let (mailbox, _address, handoffs) = queued(Probe::new);
    let poster = Arc::clone(&mailbox);
    mailbox.with(move |_| poster.post(5)).expect("free");
    assert_eq!(
        mailbox.with(|probe| probe.handled.len()),
        Some(0),
        "the claimer ran the turn"
    );
    let mut handoffs = handoffs;
    let work = handoffs.poll().expect("the waiting message was handed to a worker");
    work();
    assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![5]));
}

#[test]
fn a_drive_runs_a_bounded_number_of_turns_and_hands_the_rest_to_a_worker() {
    let (mailbox, address, mut handoffs) = queued(Probe::new);
    let turns = mailbox
        .with(|probe| {
            probe.address = Some(Arc::clone(&address));
            probe.repost = TURNS_PER_DRIVE + 1;
            Arc::clone(&probe.turns)
        })
        .expect("free");
    mailbox.post(1);
    assert_eq!(
        turns.load(Ordering::SeqCst),
        TURNS_PER_DRIVE,
        "the frame ran more than its turns"
    );
    handoffs.poll().expect("the rest was handed to a worker")();
    assert_eq!(
        turns.load(Ordering::SeqCst),
        TURNS_PER_DRIVE + 2,
        "the hand-off ran the rest"
    );
    assert!(handoffs.poll().is_none(), "nothing is left to hand on");
}

#[test]
fn a_panic_in_a_claimers_work_hands_a_waiting_message_to_a_worker() {
    let (mailbox, _address, mut handoffs) = queued(Probe::new);
    let poster = Arc::clone(&mailbox);
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        mailbox.with(move |_| {
            poster.post(3);
            panic!("the inspecting closure panicked");
        })
    }));
    assert!(result.is_err(), "the panic was swallowed");
    handoffs.poll().expect("the waiting message was handed to a worker")();
    assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![3]));
}

#[test]
fn a_panic_in_a_delivery_hands_a_waiting_message_to_a_worker() {
    let (mailbox, address, mut handoffs) = queued(Probe::new);
    mailbox
        .with(|probe| {
            probe.last = Some(7);
            probe.done = Some(Arc::new(Done {
                address: Arc::clone(&address),
                admitted: Handoff::new(),
                panics: true,
                gate: None,
                barrier: None,
            }));
            // A turn that posts while it holds the claim leaves a message waiting after its release.
            probe.address = Some(Arc::clone(&address));
            probe.repost = 1;
        })
        .expect("free");
    let result = panic::catch_unwind(AssertUnwindSafe(|| mailbox.post(7)));
    assert!(result.is_err(), "the panic was swallowed");
    handoffs.poll().expect("the waiting message was handed to a worker")();
    assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![7, 1_000_000]));
}

#[test]
fn a_thread_outside_is_refused_while_a_request_is_in_flight_and_admitted_when_idle() {
    let (mailbox, _address, _handoffs) = queued(Probe::new);
    mailbox.with(|probe| probe.busy = true).expect("free");
    assert!(mailbox.ask(true, |_| ()).is_none(), "looked at the owner mid-request");
    assert!(mailbox.close().is_none(), "ended the owner mid-request");
    mailbox
        .with(|probe| probe.busy = false)
        .expect("the refusals gave the claim back");
    assert!(mailbox.ask(true, |_| ()).is_some());
    assert!(mailbox.close().is_some());
}

#[test]
fn idle_now_runs_the_cancel_a_worker_never_ran_and_answers_without_waiting() {
    // The hand-off to a worker waits in the queue for good: the lattice is closed.
    let (mailbox, _address, _handoffs) = queued(Probe::new);
    mailbox.with(|probe| probe.busy = true).expect("free");
    let shuts = mailbox.with(|probe| Arc::clone(&probe.shuts)).expect("free");
    let told = mailbox.stopping().expect("posted from outside a turn");
    assert_eq!(shuts.load(Ordering::SeqCst), 0, "the cancel ran without a worker");
    assert!(
        mailbox.idle_now(),
        "the cancel was not run, or the owner is not idle after it"
    );
    assert_eq!(shuts.load(Ordering::SeqCst), 1);
    assert!(told.wait(Duration::ZERO).is_ok(), "the owner's end was not reported");
}

#[test]
fn idle_now_is_false_while_a_request_runs_and_when_called_from_inside_a_turn() {
    let (mailbox, _address, _handoffs) = queued(Probe::new);
    mailbox.with(|probe| probe.busy = true).expect("free");
    assert!(!mailbox.idle_now(), "a request in flight was called idle");
    mailbox.with(|probe| probe.busy = false).expect("free");
    let held = mailbox.with(|_| {
        let other = Arc::clone(&mailbox);
        other.idle_now()
    });
    assert_eq!(held, Some(false), "a call from inside a turn was called idle");
    assert!(mailbox.idle_now());
}

#[test]
fn close_within_zero_does_not_wait_for_a_claim_another_holds() {
    let (mailbox, _address, _handoffs) = queued(Probe::new);
    let seen = mailbox.with(|_| {
        let other = Arc::clone(&mailbox);
        thread::spawn(move || other.close_within(Duration::ZERO))
            .join()
            .expect("the closer ended")
            .is_none()
    });
    assert_eq!(
        seen,
        Some(true),
        "a close with no time left took the owner from under the claim"
    );
}

#[test]
fn a_stop_with_a_request_in_flight_cancels_it_and_returns_after_the_listener_was_told_once() {
    let (mailbox, address) = threaded(Probe::new);
    let admitted = Handoff::new();
    let shuts = mailbox
        .with(|probe| {
            probe.busy = true;
            probe.listener = Some(Arc::new(Done {
                address: Arc::clone(&address),
                admitted: Arc::clone(&admitted),
                panics: false,
                gate: None,
                barrier: None,
            }));
            Arc::clone(&probe.shuts)
        })
        .expect("free");
    assert!(mailbox.stop(BOUND), "the request did not end");
    assert_eq!(shuts.load(Ordering::SeqCst), 1);
    assert!(admitted.is_set(), "stop returned before the listener was told");
    let owner = mailbox.close().expect("the owner is idle after the stop");
    assert!(!owner.busy);
    assert!(owner.listener.is_none() && owner.done.is_none(), "told more than once");
}

#[test]
fn a_stop_waits_for_an_outcome_that_another_thread_is_telling() {
    // The poster's thread takes the turn and blocks in the listener; every hand-off to a worker waits for the
    // test, which runs it where it stands, so the stop's turn is over when this thread has run it.
    let (mailbox, address, mut handoffs) = queued(Probe::new);
    let (entered, release, told) = (Handoff::new(), Handoff::new(), Handoff::new());
    mailbox
        .with(|probe| {
            // The request ends in the turn the message starts; its listener blocks in `finished`.
            probe.last = Some(1);
            probe.done = Some(Arc::new(Done {
                address: Arc::clone(&address),
                admitted: Arc::clone(&told),
                panics: false,
                gate: Some((Arc::clone(&entered), Arc::clone(&release))),
                barrier: None,
            }));
        })
        .expect("free");
    let poster = Arc::clone(&mailbox);
    thread::spawn(move || poster.post(1));
    entered.wait(BOUND).expect("the listener is being told");
    let idle = mailbox.stopping().expect("a thread outside the owner");
    run_frames(&mut handoffs);
    // The owner took the stop while the listener's call is still running: the stop waits for that call.
    assert!(
        !idle.is_set(),
        "the stop was told the owner idle while a listener was still in `finished`"
    );
    release.send(());
    assert_eq!(idle.wait(BOUND), Ok(()), "the stop was never told the owner idle");
    assert!(told.is_set(), "the listener's call had not ended");
}

#[test]
fn a_stop_of_a_request_that_ignores_the_cancel_returns_at_the_bound_and_the_owner_stays() {
    let (mailbox, _address) = threaded(Probe::new);
    mailbox
        .with(|probe| {
            probe.busy = true;
            probe.obeys_shut = false;
        })
        .expect("free");
    let bound = Duration::from_millis(100);
    assert!(!mailbox.stop(bound));
    assert!(mailbox.close().is_none(), "the owner left while a request runs");
}

#[test]
fn a_stop_from_inside_a_turn_is_refused_at_once() {
    let (mailbox, _address, _handoffs) = queued(Probe::new);
    let held = Arc::clone(&mailbox);
    // A stop that waited for itself would wait out an hour: the hand-off names it.
    let stopped = Handoff::new();
    let answer = Arc::clone(&stopped);
    thread::spawn(move || {
        answer.send(
            mailbox
                .with(move |_| held.stop(Duration::from_secs(3600)))
                .expect("free"),
        );
    });
    assert_eq!(stopped.wait(BOUND), Ok(false), "the stop waited for itself");
}

#[test]
fn a_stop_with_nothing_running_returns_at_once() {
    let (mailbox, _address) = threaded(Probe::new);
    assert!(mailbox.stop(BOUND));
    assert!(mailbox.close().is_some());
    assert!(mailbox.stop(BOUND), "a closed mailbox has nothing running");
}

#[test]
fn a_closed_mailbox_takes_no_turn_and_refuses_claims() {
    let (mailbox, _address, _handoffs) = queued(Probe::new);
    assert!(mailbox.close().is_some());
    assert!(mailbox.close().is_none());
    assert!(mailbox.with(|_| ()).is_none());
    // A message to a closed mailbox ends the call rather than looping on a message nobody takes.
    mailbox.post(1);
}

#[test]
fn a_close_that_races_posts_ends_them_all() {
    const POSTERS: usize = 4;
    let ended = Handoff::new();
    let count = Arc::new(AtomicUsize::new(0));
    let (mailbox, _address) = threaded(Probe::new);
    for _ in 0..POSTERS {
        let (mailbox, ended, count) = (Arc::clone(&mailbox), Arc::clone(&ended), Arc::clone(&count));
        thread::spawn(move || {
            for message in 0..5_000 {
                mailbox.post(message);
            }
            if count.fetch_add(1, Ordering::SeqCst) + 1 == POSTERS {
                ended.send(());
            }
        });
    }
    // The claim may be held by a post's turn: the close is posted to the owner and answered after that turn.
    let owner = mailbox
        .close()
        .expect("the close was applied although a turn held the claim");
    assert!(owner.idle());
    assert!(
        ended.wait(Duration::from_secs(10)).is_ok(),
        "a post did not return after the close"
    );
}

/// The next frame handed to a worker, within the bound.
fn next_frame(handoffs: &mut Consumer<Work, Single>) -> Work {
    let deadline = Instant::now() + BOUND;
    loop {
        if let Some(frame) = handoffs.poll() {
            return frame;
        }
        assert!(Instant::now() < deadline, "no frame was handed to a worker");
        thread::yield_now();
    }
}

/// Runs every frame handed to a worker, and those they hand on.
fn run_frames(handoffs: &mut Consumer<Work, Single>) {
    while let Some(frame) = handoffs.poll() {
        frame();
    }
}

/// A thread outside makes `call` while a stray turn holds the claim (the claim is held by this thread, which stands
/// for the turn), the turn ends, and a worker runs what the caller posted. Returns what `call` returned.
fn while_held<T: Send + 'static>(
    mailbox: &Arc<Mailbox<Probe>>,
    handoffs: &mut Consumer<Work, Single>,
    call: impl FnOnce(Arc<Mailbox<Probe>>) -> T + Send + 'static,
) -> T {
    let mut caller = None;
    let mut frame = None;
    let held = Arc::clone(mailbox);
    mailbox
        .with(|_| {
            assert!(held.with(|_| ()).is_none(), "the claim is held");
            let mailbox = Arc::clone(&held);
            caller = Some(thread::spawn(move || call(mailbox)));
            // The caller's frame arrives while the claim is held: it found it held and posted.
            frame = Some(next_frame(handoffs));
        })
        .expect("free");
    frame.expect("a frame")();
    run_frames(handoffs);
    caller.expect("a caller").join().expect("the caller returned")
}

#[test]
fn a_request_begun_while_a_stray_turn_holds_the_claim_is_admitted() {
    let (mailbox, _address, mut handoffs) = queued(Probe::new);
    let admitted = Handoff::<bool>::new();
    let answer = Arc::clone(&admitted);
    // The listener of a request that just ended starts the next one while a stray turn holds the claim.
    let begin = |probe: &mut Probe| {
        let free = !probe.busy;
        probe.busy = true;
        free
    };
    let held = Arc::clone(&mailbox);
    mailbox
        .with(move |_| match held.try_with(begin) {
            Ok(_) => panic!("the claim was not held"),
            Err(begin) => held.defer(move |probe| {
                if let Some(probe) = probe {
                    answer.send(begin(probe));
                }
                Vec::new()
            }),
        })
        .expect("free");
    run_frames(&mut handoffs);
    assert_eq!(
        admitted.wait(BOUND),
        Ok(true),
        "the request was refused for a held claim"
    );
    assert_eq!(mailbox.with(|probe| probe.busy), Some(true));
    // A request that finds one running is refused: by the owner's state.
    let refused = Handoff::<bool>::new();
    let answer = Arc::clone(&refused);
    mailbox.defer(move |probe| {
        if let Some(probe) = probe {
            answer.send(begin(probe));
        }
        Vec::new()
    });
    run_frames(&mut handoffs);
    assert_eq!(refused.wait(BOUND), Ok(false));
}

#[test]
fn an_inspection_while_a_stray_turn_holds_the_claim_sees_the_state() {
    let (mailbox, _address, mut handoffs) = queued(Probe::new);
    mailbox.with(|probe| probe.handled.push(42)).expect("free");
    let idle = while_held(&mailbox, &mut handoffs, |mailbox| {
        mailbox.ask(true, |probe| probe.handled.clone())
    });
    assert_eq!(idle, Some(vec![42]), "an idle owner was not looked at");
    mailbox.with(|probe| probe.busy = true).expect("free");
    let busy = while_held(&mailbox, &mut handoffs, |mailbox| {
        mailbox.ask(true, |probe| probe.handled.clone())
    });
    assert_eq!(busy, None, "a running request was looked at");
}

#[test]
fn a_close_while_a_stray_turn_holds_the_claim_takes_the_owner() {
    let (mailbox, _address, mut handoffs) = queued(Probe::new);
    let owner = while_held(&mailbox, &mut handoffs, |mailbox| mailbox.close());
    assert!(owner.is_some(), "the close was dropped");
    assert!(mailbox.with(|_| ()).is_none(), "the mailbox is closed");
}

#[test]
fn a_withdrawal_while_the_claim_is_held_is_applied() {
    let (mailbox, _address, mut handoffs) = queued(Probe::new);
    mailbox.with(|probe| probe.busy = true).expect("free");
    let held = Arc::clone(&mailbox);
    let applied = Handoff::new();
    let applying = Arc::clone(&applied);
    mailbox
        .with(move |_| {
            held.tell(move |probe| {
                probe.busy = false;
                applying.send(());
            });
        })
        .expect("free");
    run_frames(&mut handoffs);
    // Observed before any claim of the test's own could run the operation.
    assert!(
        applied.wait(BOUND).is_ok(),
        "the worker's drive did not run the withdrawal"
    );
    assert_eq!(
        mailbox.with(|probe| probe.busy),
        Some(false),
        "the withdrawal was dropped"
    );
}

#[test]
fn a_hand_off_no_worker_takes_strands_nothing() {
    let (mailbox, _address) = mailbox_of(Probe::new, Box::new(|_| false));
    mailbox.with(|probe| probe.busy = true).expect("free");
    let held = Arc::clone(&mailbox);
    // An operation and a message arrive while the claim is held: the release finds no worker and runs them itself.
    let applied = Handoff::new();
    let applying = Arc::clone(&applied);
    mailbox
        .with(move |_| {
            held.tell(move |probe| {
                probe.busy = false;
                applying.send(());
            });
            held.post(5);
        })
        .expect("free");
    // Observed before any claim of the test's own could run the operation.
    assert!(
        applied.wait(BOUND).is_ok(),
        "the release did not run the operation itself"
    );
    assert_eq!(
        mailbox.with(|probe| (probe.busy, probe.handled.clone())),
        Some((false, vec![5]))
    );
    // A post that finds the claim free and no worker is run by the poster.
    let applied = Handoff::new();
    let applying = Arc::clone(&applied);
    mailbox.defer(move |probe| {
        if let Some(probe) = probe {
            probe.busy = true;
        }
        applying.send(());
        Vec::new()
    });
    assert!(
        applied.wait(BOUND).is_ok(),
        "the poster did not run the operation itself"
    );
    assert_eq!(mailbox.with(|probe| probe.busy), Some(true));
}

#[test]
fn a_panic_past_the_owners_handling_tells_the_listener_and_frees_the_claim() {
    let (mailbox, address, _handoffs) = queued(Probe::new);
    let admitted = Handoff::new();
    mailbox
        .with(|probe| {
            probe.panics = true;
            probe.done = Some(Arc::new(Done {
                address: Arc::clone(&address),
                admitted: Arc::clone(&admitted),
                panics: false,
                gate: None,
                barrier: None,
            }));
        })
        .expect("free");
    let result = panic::catch_unwind(AssertUnwindSafe(|| mailbox.post(1)));
    assert!(result.is_err(), "the panic was swallowed");
    assert_eq!(
        admitted.wait(BOUND),
        Ok(true),
        "the listener was not told, or the claim was still held when it was"
    );
}

#[test]
fn a_request_posted_to_a_closed_mailbox_tells_its_listener_once() {
    let (mailbox, address, mut handoffs) = queued(Probe::new);
    assert!(mailbox.close().is_some());
    let admitted = Handoff::new();
    let told = Arc::new(Done {
        address: Arc::clone(&address),
        admitted: Arc::clone(&admitted),
        panics: false,
        gate: None,
        barrier: None,
    });
    // The claim is held (by a turn) when the request is posted, and the owner is closed when it is run.
    let claim = mailbox.owner.try_claim().expect("free");
    mailbox.defer(move |owner| {
        assert!(owner.is_none(), "the owner was not closed");
        vec![told]
    });
    drop(claim);
    run_frames(&mut handoffs);
    assert!(
        admitted.wait(BOUND).is_ok(),
        "the listener of a refused request was not told"
    );
    assert!(admitted.take().is_none(), "the listener was told twice");
    run_frames(&mut handoffs);
    assert!(admitted.take().is_none(), "the listener was told twice");
}

#[test]
fn an_ask_after_a_close_answers_at_once() {
    let (mailbox, _address, mut handoffs) = queued(Probe::new);
    assert!(mailbox.close().is_some());
    assert_eq!(mailbox.ask(true, |probe| probe.busy), None);
    // The owner is closed while the claim is held: the posted operation is dropped by the next drive, which answers.
    let claim = mailbox.owner.try_claim().expect("free");
    let asked = Arc::clone(&mailbox);
    let asker = thread::spawn(move || {
        let start = Instant::now();
        (asked.ask(true, |probe| probe.busy), start.elapsed())
    });
    let frame = next_frame(&mut handoffs);
    drop(claim);
    frame();
    let (answer, waited) = asker.join().expect("the asker returned");
    assert_eq!(answer, None);
    assert!(waited < BOUND, "the asker waited for the bound");
    assert!(mailbox.close().is_none());
}

#[test]
fn an_operation_posted_while_a_drive_ends_a_closed_owner_is_run() {
    let (mailbox, _address) = mailbox_of(
        Probe::new,
        Box::new(|work: Work| {
            work();
            true
        }),
    );
    assert!(mailbox.close().is_some());
    let told = Handoff::new();
    let (poster, answer) = (Arc::clone(&mailbox), Arc::clone(&told));
    // The poster finds the claim held by the drive, after the drive drained the operations.
    let posted = AtomicBool::new(false);
    mailbox.on_closed_gap(move || {
        if posted.swap(true, Ordering::SeqCst) {
            return;
        }
        let answer = Arc::clone(&answer);
        poster.defer(move |owner| {
            assert!(owner.is_none(), "the owner was not closed");
            answer.send(());
            Vec::new()
        });
    });
    mailbox.drive();
    assert!(
        told.wait(BOUND).is_ok(),
        "an operation posted between the drain and the release of a closed owner was stranded"
    );
}

#[test]
fn an_ask_or_close_from_inside_a_turn_answers_nothing_at_once() {
    let (mailbox, address, _handoffs) = queued(Probe::new);
    let refused = Arc::new(AtomicBool::new(false));
    mailbox
        .with(|probe| {
            probe.address = Some(Arc::clone(&address));
            probe.asked_inside = Some(Arc::clone(&refused));
        })
        .expect("free");
    mailbox.post(1);
    assert!(
        refused.load(Ordering::SeqCst),
        "a thread holding the claim was answered"
    );
    // From inside an operation, too; and the mark is gone once the claim is released.
    let held = Arc::clone(&mailbox);
    let inside = mailbox
        .with(move |_| (held.ask(false, |_| ()), held.close()))
        .expect("free");
    assert!(inside.0.is_none() && inside.1.is_none());
    assert_eq!(mailbox.ask(false, |_| 7), Some(7));
}

#[test]
fn an_operation_that_panics_after_it_began_a_request_tells_the_listener_it_failed_once() {
    let (mailbox, address, mut handoffs) = queued(Probe::new);
    let admitted = Handoff::new();
    let done = Arc::new(Done {
        address: Arc::clone(&address),
        admitted: Arc::clone(&admitted),
        panics: false,
        gate: None,
        barrier: None,
    });
    // The claim is held when the operation is posted, as for a request begun from a listener.
    let claim = mailbox.owner.try_claim().expect("free");
    mailbox.defer(move |owner| {
        // A begin that took in its request and then panicked.
        let owner = owner.expect("open");
        owner.busy = true;
        owner.flying = Some(done);
        panic!("the begin panicked");
    });
    drop(claim);
    run_frames(&mut handoffs);
    assert!(admitted.wait(BOUND).is_ok(), "the listener was not told");
    assert!(admitted.take().is_none(), "the listener was told twice");
    run_frames(&mut handoffs);
    assert!(admitted.take().is_none(), "the listener was told twice");
}

#[test]
fn an_operation_that_panics_does_not_abandon_the_request_in_flight() {
    let (mailbox, address, mut handoffs) = queued(Probe::new);
    let admitted = Handoff::new();
    mailbox
        .with(|probe| {
            probe.busy = true;
            probe.flying = Some(Arc::new(Done {
                address: Arc::clone(&address),
                admitted: Arc::clone(&admitted),
                panics: false,
                gate: None,
                barrier: None,
            }));
        })
        .expect("free");
    let claim = mailbox.owner.try_claim().expect("free");
    mailbox.defer(|_| panic!("a begin that was refused panicked"));
    drop(claim);
    run_frames(&mut handoffs);
    assert!(admitted.take().is_none(), "the request in flight was told it failed");
    assert_eq!(
        mailbox.with(|probe| (probe.busy, probe.flying.is_some())),
        Some((true, true)),
        "the request in flight was abandoned"
    );
}

#[test]
fn a_claim_on_one_mailbox_does_not_refuse_an_ask_on_another() {
    let (first, _first_address, _first_handoffs) = queued(Probe::new);
    let (second, _second_address, _second_handoffs) = queued(Probe::new);
    let other = Arc::clone(&second);
    let answers = first
        .with(move |_| (other.ask(false, |_| 7), other.close().is_some()))
        .expect("free");
    assert_eq!(answers, (Some(7), true));
}

#[test]
fn a_hand_off_no_worker_takes_runs_every_waiting_turn_without_recursing() {
    let (mailbox, address) = mailbox_of(Probe::new, Box::new(|_| false));
    let turns = mailbox
        .with(|probe| {
            probe.address = Some(Arc::clone(&address));
            probe.repost = 100;
            Arc::clone(&probe.turns)
        })
        .expect("free");
    mailbox.post(1);
    assert_eq!(turns.load(Ordering::SeqCst), 101, "a waiting turn was left");
    // With the claim held, several messages wait for the release to find no worker.
    let held = Arc::clone(&mailbox);
    mailbox
        .with(move |_| (2..7).for_each(|message| held.post(message)))
        .expect("free");
    assert_eq!(mailbox.with(|probe| probe.handled.len()), Some(101 + 5));
    // Nothing waits: a hand-off finds nothing to do and returns.
    mailbox.hand_on();
}

/// An owner that ends its request when told to stop, but, like the engine's, only once the sequence has nothing in
/// flight: the outcome is told, and the sequence is given back, then.
struct Ending {
    inbox: Consumer<bool, Single>,
    flight: Arc<Flight>,
    stopped: bool,
    running: bool,
    /// Whether the sequence is back in the pool.
    free: Arc<AtomicBool>,
    outcomes: Vec<Arc<AtomicUsize>>,
    told: Arc<AtomicUsize>,
}

impl Turn for Ending {
    type Message = bool;
    type Finished = Arc<AtomicUsize>;

    fn turn(&mut self) {
        while let Some(stop) = self.inbox.poll() {
            self.stopped |= stop;
        }
        if self.running && self.stopped && may_end(0, &self.flight) {
            self.running = false;
            self.free.store(true, Ordering::SeqCst);
            self.outcomes.push(Arc::clone(&self.told));
        }
    }

    fn take_finished(&mut self) -> Vec<Self::Finished> {
        mem::take(&mut self.outcomes)
    }

    fn abandon(&mut self, _why: &str) -> Vec<Self::Finished> {
        Vec::new()
    }

    fn deliver(finished: Self::Finished) {
        finished.fetch_add(1, Ordering::SeqCst);
    }

    fn shut(&mut self, _idle: Arc<Handoff<()>>) {}

    fn into_barrier(finished: Self::Finished) -> Result<Arc<Handoff<()>>, Self::Finished> {
        Err(finished)
    }

    fn idle(&self) -> bool {
        !self.running
    }
}

#[test]
fn a_cancelled_request_is_told_and_its_sequence_freed_only_once_its_last_quantum_is_dropped() {
    let queue = MpscQueue::<bool>::new(8);
    let producer = queue.producer();
    let flight = Arc::new(Flight::default());
    let (free, told) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
    let owner = Ending {
        inbox: queue.consumer(),
        flight: Arc::clone(&flight),
        stopped: false,
        running: true,
        free: Arc::clone(&free),
        outcomes: Vec::new(),
        told: Arc::clone(&told),
    };
    let mailbox = Arc::new(Mailbox::new(owner, producer, Box::new(|_| false)));
    let address = Address::new();
    address.set(&mailbox);
    let wake = Arc::clone(&address);
    flight.on_settled(move || wake.post(false));
    // A quantum of the request is in flight (a restore's references count as one).
    let quantum = flight.begin();
    let second = flight.begin();
    address.post(true);
    assert!(
        !free.load(Ordering::SeqCst),
        "the cancelled request's sequence is not offered again"
    );
    assert_eq!(told.load(Ordering::SeqCst), 0, "its outcome is not told");
    drop(second);
    assert_eq!(told.load(Ordering::SeqCst), 0, "one quantum still flies");
    drop(quantum);
    assert!(free.load(Ordering::SeqCst), "the last drop freed the sequence");
    assert_eq!(told.load(Ordering::SeqCst), 1, "and told the outcome, once");
}

#[test]
fn a_frame_event_hands_off_the_turn_and_a_held_claim_leaves_the_event_pending() {
    let (mailbox, address, mut handoffs) = queued(Probe::new);
    address.post_from_frame(3);
    assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![]));
    run_frames(&mut handoffs);
    assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![3]));

    mailbox
        .with(|probe| {
            address.post_from_frame(7);
            handoffs.poll().expect("the event offered a turn")();
            assert_eq!(probe.handled, [3]);
        })
        .expect("the first owner claim is free");
    run_frames(&mut handoffs);
    assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![3, 7]));
}

#[test]
fn a_frame_event_is_still_handled_once_when_the_drive_offer_is_refused() {
    let (mailbox, address) = mailbox_of(Probe::new, Box::new(|_| false));
    address.post_from_frame(5);
    assert_eq!(mailbox.with(|probe| probe.handled.clone()), Some(vec![5]));
}

#[test]
fn a_retirement_handoff_that_lost_its_closer_leaves_the_owner_available() {
    let (mailbox, _address, mut handoffs) = queued(Probe::new);
    let reply = Handoff::new();
    assert!(reply.abandon().is_none());

    mailbox.post_operation(Operation::WithdrawableClose(reply));
    run_frames(&mut handoffs);

    assert!(mailbox.idle_now());
    assert!(mailbox.close_with_withdrawal(Duration::ZERO).is_ok());
}
