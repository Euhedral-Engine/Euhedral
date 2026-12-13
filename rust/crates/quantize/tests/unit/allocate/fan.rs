use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread;

use std::time::Instant;

use euhedral_inference_settings::{Auto, CpuList, load_for_tool};

use super::*;
use crate::rig::Rig;

fn rig() -> Rig {
    let mut settings = load_for_tool(&[], &|_| None).unwrap();
    // Two workers: a test host does not need a lattice worker per core, and starting and closing one does.
    settings.host.cpus = Auto::Value(CpuList::parse("0-1").unwrap());
    Rig::start(&settings).unwrap()
}

/// The deadline for a step that must happen; a run that reaches it is hung, and its failure says which step.
const HANG: Duration = Duration::from_secs(30);
/// The wave bound of the test that must hear of a lost task at once: far under `HANG`.
const SHORT_WAVE: Duration = Duration::from_secs(5);

type Job<T> = Box<dyn FnOnce() -> T + Send>;

#[test]
fn answers_come_back_in_the_order_the_tasks_were_given() {
    let rig = rig();
    let fan = HostFan::new(Arc::clone(rig.host()), 3, HANG).unwrap();
    let tasks: Vec<Job<usize>> = (0..10usize).map(|i| Box::new(move || i * i) as Job<usize>).collect();
    assert_eq!(fan.map(tasks).unwrap(), (0..10usize).map(|i| i * i).collect::<Vec<_>>());
    assert_eq!(fan.map(Vec::<Job<usize>>::new()).unwrap(), Vec::<usize>::new());
    rig.stop();
}

/// A gate the tasks wait at until the test opens it; the deadline is only for a hang, with a message that says
/// what never happened.
struct Gate {
    state: Mutex<(usize, bool)>,
    changed: Condvar,
}

impl Gate {
    fn new() -> Arc<Gate> {
        Arc::new(Gate {
            state: Mutex::new((0, false)),
            changed: Condvar::new(),
        })
    }

    /// A task arrives and waits for the gate to open.
    fn arrive_and_wait(&self) {
        let mut state = self.state.lock().unwrap();
        state.0 += 1;
        self.changed.notify_all();
        let (state, timeout) = self.changed.wait_timeout_while(state, HANG, |state| !state.1).unwrap();
        assert!(!timeout.timed_out() && state.1, "the gate was never opened");
    }

    /// Waits until `count` tasks have arrived.
    fn await_arrivals(&self, count: usize) {
        let state = self.state.lock().unwrap();
        let (state, timeout) = self
            .changed
            .wait_timeout_while(state, HANG, |state| state.0 < count)
            .unwrap();
        assert!(
            !timeout.timed_out() && state.0 >= count,
            "only {} of {count} tasks of the first wave started",
            state.0
        );
    }

    fn open(&self) {
        self.state.lock().unwrap().1 = true;
        self.changed.notify_all();
    }
}

#[test]
fn a_wave_is_not_offered_before_the_one_before_it_is_joined() {
    let mut settings = load_for_tool(&[], &|_| None).unwrap();
    // Workers enough that a task offered too early would start while the first wave still holds the gate.
    settings.host.task_parallelism = 3;
    settings.host.cpus = Auto::Value(CpuList::parse("0-1").unwrap());
    let rig = Rig::start(&settings).unwrap();
    let (sinks, count) = (1, 4);
    let fan = Arc::new(HostFan::new(Arc::clone(rig.host()), sinks, HANG).unwrap());
    let gate = Gate::new();
    let opened = Arc::new(AtomicBool::new(false));
    let tasks: Vec<Job<bool>> = (0..count)
        .map(|index| {
            let (gate, opened) = (Arc::clone(&gate), Arc::clone(&opened));
            Box::new(move || {
                if index < sinks {
                    gate.arrive_and_wait();
                }
                // Only the first wave runs before the gate opens.
                index < sinks || opened.load(Ordering::Acquire)
            }) as Job<bool>
        })
        .collect();
    let running = {
        let fan = Arc::clone(&fan);
        thread::spawn(move || fan.map(tasks))
    };
    gate.await_arrivals(sinks);
    opened.store(true, Ordering::Release);
    gate.open();
    let answers = running.join().unwrap().unwrap();
    assert_eq!(
        answers,
        vec![true; count],
        "a task outside the first wave started before the gate opened"
    );
    rig.stop();
}

#[test]
fn a_fan_without_sinks_or_without_time_is_refused() {
    let rig = rig();
    for (sinks, wave, named) in [(0, HANG, "sink"), (1, Duration::ZERO, "wave bound")] {
        let refusal = HostFan::new(Arc::clone(rig.host()), sinks, wave).err().unwrap();
        assert!(
            matches!(&refusal, SearchFailure::Host(why) if why.contains(named)),
            "{refusal}"
        );
    }
    rig.stop();
}

#[test]
fn a_panicking_task_fails_the_wave_at_once_naming_the_cause() {
    let rig = rig();
    let fan = HostFan::new(Arc::clone(rig.host()), 2, SHORT_WAVE).unwrap();
    let tasks: Vec<Job<usize>> = vec![
        Box::new(|| 1usize),
        Box::new(|| panic!("a task's own panic")),
        Box::new(|| 3),
    ];
    let refusal = fan.map(tasks).unwrap_err();
    assert!(
        matches!(&refusal, SearchFailure::Host(why) if why.contains("panicked")),
        "{refusal}"
    );
    // The host still takes work after a task was lost.
    assert_eq!(fan.map(vec![Box::new(|| 7usize) as Job<usize>]).unwrap(), [7]);
    rig.stop();
}

#[test]
fn a_task_dropped_before_it_ran_sends_its_loss() {
    let done = Handoff::<Result<usize, Lost>>::new();
    drop(Slot::new(&done));
    assert_eq!(done.wait(HANG).unwrap(), Err(Lost), "no loss was sent");
    let done = Handoff::<Result<usize, Lost>>::new();
    Slot::new(&done).send(5);
    assert_eq!(done.wait(HANG).unwrap(), Ok(5), "the answer was replaced by a loss");
}

#[test]
fn a_host_that_has_stopped_refuses_the_wave() {
    let rig = rig();
    let host = Arc::clone(rig.host());
    rig.stop();
    let refusal = HostFan::new(host, 2, HANG)
        .unwrap()
        .map(vec![Box::new(|| 1usize) as Job<usize>])
        .unwrap_err();
    assert!(matches!(refusal, SearchFailure::Host(_)), "{refusal}");
}

/// A graceful close of the host waits for a map in flight: the wave it has yet to offer is still taken after the
/// close began, and the host reports its close only once the map has returned.
#[test]
fn a_graceful_close_of_the_host_waits_for_the_map_and_its_later_waves() {
    let rig = rig();
    let host = Arc::clone(rig.host());
    let fan = Arc::new(HostFan::new(Arc::clone(&host), 1, HANG).unwrap());
    let gate = Gate::new();
    let tasks: Vec<Job<usize>> = (0..2usize)
        .map(|index| {
            let gate = Arc::clone(&gate);
            Box::new(move || {
                if index == 0 {
                    gate.arrive_and_wait();
                }
                index
            }) as Job<usize>
        })
        .collect();
    let running = {
        let fan = Arc::clone(&fan);
        thread::spawn(move || fan.map(tasks))
    };
    gate.await_arrivals(1);
    let closed = Handoff::new();
    let sender = Arc::clone(&closed);
    rig.after_close(move || sender.send(())).unwrap();
    host.close_gracefully(Instant::now() + HANG);
    assert!(!closed.is_set(), "the host closed while a map was in flight");
    gate.open();
    assert_eq!(running.join().unwrap().unwrap(), [0, 1]);
    closed.wait(HANG).expect("the host never reported its close");
    rig.stop();
}

/// A forced close of the host while a task waits ends the map's wait at once with the loss of the tasks the pool
/// dropped, or lets the running task finish: either way the map returns and never waits for its bound.
#[test]
fn a_forced_close_of_the_host_ends_a_map_whose_task_is_cut_off() {
    let rig = rig();
    let host = Arc::clone(rig.host());
    let fan = Arc::new(HostFan::new(Arc::clone(&host), 1, HANG).unwrap());
    let gate = Gate::new();
    let tasks: Vec<Job<usize>> = (0..2usize)
        .map(|index| {
            let gate = Arc::clone(&gate);
            Box::new(move || {
                if index == 0 {
                    gate.arrive_and_wait();
                }
                index
            }) as Job<usize>
        })
        .collect();
    let running = {
        let fan = Arc::clone(&fan);
        thread::spawn(move || fan.map(tasks))
    };
    gate.await_arrivals(1);
    host.close();
    gate.open();
    // The second wave is offered after the force: the pool refuses it.
    let refusal = running.join().unwrap().unwrap_err();
    assert!(matches!(refusal, SearchFailure::Host(_)), "{refusal}");
    rig.stop();
}
