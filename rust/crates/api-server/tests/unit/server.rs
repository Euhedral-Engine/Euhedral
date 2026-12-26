//! The forced stop's order: admission is forced only by the transport's report that it killed its connections, whether
//! that report runs or is dropped. The transport is a fake that holds its report until the test lets it go; admission
//! and its entries are real.
#![allow(
    clippy::expect_used,
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "test fixture: the test thread is not a lattice worker; it waits on a channel with a bound"
)]

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use euhedral_core::config::{FragmentConfig, LatticeConfig};
use euhedral_core::impls::{BaseCloneableObject, DefaultExecutor};
use euhedral_graph::testing::StepClock;
use euhedral_hardware_utils::affinity;
use euhedral_inference_api_protocol::ApiError;

use super::*;
use crate::admission::{Entry, Interruption, Slot};
use crate::scripted::ScriptedBackend;

/// How long the test waits for something that must happen before it calls it a hang.
const HANG_GUARD: Duration = Duration::from_secs(60);

#[derive(Debug, PartialEq, Eq)]
enum Event {
    Started(usize),
    Interrupting(usize),
    Refused(usize, ApiError),
    Interrupted(usize, Interruption),
    /// The stop's own report: `true` when it ran, `false` when it was dropped unrun.
    Stopped(bool),
}

/// An entry that reports what admission did to it and keeps its slot until it is interrupted.
struct Probe {
    name: usize,
    events: Sender<Event>,
    slot: Mutex<Option<Slot>>,
    interrupt_gate: Option<Mutex<Receiver<()>>>,
}

impl Entry for Probe {
    fn start(&self, slot: Slot) {
        *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(slot);
        self.events.send(Event::Started(self.name)).ok();
    }

    fn refuse(&self, error: ApiError) {
        self.events.send(Event::Refused(self.name, error)).ok();
    }

    fn interrupt(&self, why: Interruption) {
        if let Some(gate) = &self.interrupt_gate {
            self.events.send(Event::Interrupting(self.name)).ok();
            gate.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .recv_timeout(HANG_GUARD)
                .expect("the test never released interrupt delivery");
        }
        self.events.send(Event::Interrupted(self.name, why)).ok();
        if self.interrupt_gate.is_none() {
            drop(self.slot.lock().unwrap_or_else(PoisonError::into_inner).take());
        }
    }
}

/// A transport whose kill report waits for the test: it is held from `stop_now` until [`report`](Fake::report) runs
/// it or [`lose`](Fake::lose) drops it.
#[derive(Default)]
struct Fake {
    report: Mutex<Option<FrameBox>>,
    sink: Mutex<Option<Arc<QueueIngestSink>>>,
}

impl Fake {
    /// The held report runs on a worker, as the transport's does once its connections are reaped.
    fn report(&self) {
        let report = self.held();
        let sink = self.sink.lock().unwrap_or_else(PoisonError::into_inner).clone();
        drop(sink.expect("a sink").offer(report));
    }

    /// The held report is dropped unrun.
    fn lose(&self) {
        drop(self.held());
    }

    fn held(&self) -> FrameBox {
        self.report
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .expect("the kill was asked for")
    }
}

impl Transport for Fake {
    fn stop(&self, stopped: FrameBox) {
        drop(stopped);
    }

    fn stop_now(&self, stopped: FrameBox) {
        *self.report.lock().unwrap_or_else(PoisonError::into_inner) = Some(stopped);
    }
}

struct Rig {
    lattice: Arc<ControlPlaneLattice>,
    backend: Arc<ScriptedBackend>,
    sink: Arc<QueueIngestSink>,
    timers: Arc<Timers>,
    admission: Admission,
    transport: Fake,
    events: Receiver<Event>,
    sender: Sender<Event>,
}

impl Rig {
    /// Admission with room for two running entries, over a fake transport.
    fn new() -> Rig {
        let cloneable = BaseCloneableObject::new(FragmentConfig::default(), DefaultExecutor::new());
        let mut config = LatticeConfig::new(Arc::new(cloneable));
        config.name = "api-server-stop".into();
        config.shard_name = "api-server-stop".into();
        config.allowed_cpus = affinity::base_mask().iter().take(2).collect();
        config.shutdown_timeout = HANG_GUARD;
        config.startup_timeout = HANG_GUARD;
        let lattice = ControlPlaneLattice::new(config).expect("a lattice");
        lattice.start().expect("a started lattice");
        let backend = ScriptedBackend::on(&lattice);
        backend.set_max_active(2);
        let sink = Arc::new(QueueIngestSink::new());
        lattice.add_upstream(sink.delegate()).expect("the sink is attached");
        let timers =
            Arc::new(Timers::attach(&lattice, Clock::stepped(StepClock::new())).expect("the timers are attached"));
        // The timers read a clock nothing steps: no limit passes.
        let admission = Admission::new(backend.clone(), &Limits::default(), sink.clone(), timers.clone());
        let transport = Fake::default();
        *transport.sink.lock().unwrap_or_else(PoisonError::into_inner) = Some(sink.clone());
        let (sender, events) = channel();
        Rig {
            lattice,
            backend,
            sink,
            timers,
            admission,
            transport,
            events,
            sender,
        }
    }

    fn offer(&self, name: usize) {
        self.admission.offer(Arc::new(Probe {
            name,
            events: self.sender.clone(),
            slot: Mutex::new(None),
            interrupt_gate: None,
        }));
    }

    fn next(&self) -> Event {
        self.events
            .recv_timeout(HANG_GUARD)
            .expect("admission never told an entry, nor the stop its end")
    }

    /// The next `count` events, in a fixed order: events of separate frames arrive in either order.
    fn next_set(&self, count: usize) -> Vec<Event> {
        let mut events: Vec<_> = (0..count).map(|_| self.next()).collect();
        events.sort_by_key(|event| format!("{event:?}"));
        events
    }

    /// Asks the forced stop; its report tells the test whether it ran.
    fn kill(&self) {
        let told = self.sender.clone();
        kill_on(
            &self.transport,
            &self.admission,
            &self.sink,
            once_or_refused(move |ran| drop(told.send(Event::Stopped(ran)))),
        );
    }

    fn finish(self) {
        self.timers.complete();
        self.sink.complete_gracefully();
        self.backend.release();
        self.lattice.close();
        let strays: Vec<_> = self.events.try_iter().collect();
        assert!(strays.is_empty(), "events nobody expected: {strays:?}");
    }
}

#[test]
fn a_forced_stop_interrupts_nothing_until_the_transport_reports_its_connections_killed() {
    let rig = Rig::new();
    rig.offer(0);
    assert_eq!(rig.next(), Event::Started(0));
    rig.kill();
    // Admission runs its commands in the order they were posted: an offer posted after the kill is admitted, so no
    // force was posted before it.
    rig.offer(1);
    assert_eq!(
        rig.next(),
        Event::Started(1),
        "admission was forced before the transport reported its connections killed"
    );
    rig.transport.report();
    assert_eq!(
        rig.next_set(2),
        vec![
            Event::Interrupted(0, Interruption::Shutdown),
            Event::Interrupted(1, Interruption::Shutdown),
        ]
    );
    assert_eq!(rig.next(), Event::Stopped(true));
    rig.finish();
}

#[test]
fn a_kill_report_the_transport_drops_still_forces_admission_and_drops_the_stops_report() {
    let rig = Rig::new();
    rig.offer(0);
    assert_eq!(rig.next(), Event::Started(0));
    rig.kill();
    // The dropped report runs here, on the dropping thread: it forces admission, and the stop's own report is dropped
    // with it.
    rig.transport.lose();
    // Posted after the dropped report forced admission: refused, as every offer of a forced stop is.
    rig.offer(1);
    // The interrupt of request 0 is posted to a worker, so it can arrive before or after the stop's report: the three
    // events are read as a set, and a left-open admission would show as `Started(1)` in it.
    assert_eq!(
        rig.next_set(3),
        vec![
            Event::Interrupted(0, Interruption::Shutdown),
            Event::Refused(1, ApiError::shutting_down()),
            Event::Stopped(false),
        ]
    );
    rig.finish();
}

#[test]
fn a_forced_stop_reports_after_interrupt_delivery_while_the_generation_still_holds_its_slot() {
    let rig = Rig::new();
    let (release, gate) = channel();
    let entry = Arc::new(Probe {
        name: 0,
        events: rig.sender.clone(),
        slot: Mutex::new(None),
        interrupt_gate: Some(Mutex::new(gate)),
    });
    rig.admission.offer(entry.clone());
    assert_eq!(rig.next(), Event::Started(0));
    rig.kill();
    rig.transport.report();
    assert_eq!(rig.next(), Event::Interrupting(0));
    release.send(()).unwrap();
    assert_eq!(rig.next(), Event::Interrupted(0, Interruption::Shutdown));
    assert_eq!(rig.next(), Event::Stopped(true));
    assert!(entry.slot.lock().unwrap().is_some());
    drop(entry.slot.lock().unwrap().take());
    rig.finish();
}
