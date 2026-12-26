// The host runtime's lifecycle on a real lattice: start refusals, spawn, a graceful close that waits for the pool's
// frames, running ones included, and their follow-ups and I/O, a continuation the ended pool refuses reaching the dead
// letters, a forced close that drops them, a forced close of a graceful one through a shared handle, either close
// inside a frame, and the drop. The tests observe the runtime through its completion, which runs when the lattice's
// close starts. The order and once-only steps of the closes are proved over fake layers in `closing.rs`, the
// admission count in `admission.rs`.

use std::sync::atomic::AtomicBool;
#[allow(
    clippy::disallowed_types,
    reason = "the gate below blocks one worker on a lock the test opens"
)]
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use euhedral_core::frames::FrameBox;
use euhedral_hardware_utils::affinity;
use euhedral_inference_settings::{CpuList, ModelSettings};

use super::*;
use crate::Handoff;

/// The longest a test waits for work that must finish; a miss means the work never happened.
const HANG: Duration = Duration::from_secs(60);

/// A deadline no test reaches.
fn far() -> Instant {
    Instant::now() + HANG
}

/// Settings of a model-less runtime with four workers, so it starts and closes in milliseconds. (The test-only helper
/// that spreads such settings over the machine is above this crate's layer.)
fn settings() -> Settings {
    let mut settings = Settings::with_model(ModelSettings::default());
    let cpus: Vec<String> = affinity::base_mask()
        .iter()
        .take(4)
        .map(|cpu| cpu.to_string())
        .collect();
    settings.host.cpus = Auto::Value(CpuList::parse(&cpus.join(",")).expect("a CPU list"));
    settings
}

/// A dead-letter handler that drops the frame, which tells its closure it never ran.
fn drop_letter(frame: FrameBox, _reason: DeadLetterReason) {
    drop(frame);
}

fn started() -> HostRuntime {
    HostRuntime::start(&settings(), AsyncIoOptions::default(), drop_letter).expect("the runtime starts")
}

/// A runtime with one worker, which takes one frame at a time. Only workers visit the pool, so while that worker is
/// inside a frame the pool's partitions are not visited and a graceful close stays at the pool.
fn one_worker() -> HostRuntime {
    let mut settings = settings();
    // A CPU this process may run on: the one the test thread is on now.
    let cpu = affinity::current_cpu().unwrap_or(0);
    settings.host.cpus = Auto::Value(CpuList::parse(&cpu.to_string()).expect("a CPU list"));
    settings.host.max_batch_size = Auto::Value(1);
    HostRuntime::start(&settings, AsyncIoOptions::default(), drop_letter).expect("the runtime starts on one CPU")
}

/// What the tests on two workers use; Windows has no test that does.
#[cfg(unix)]
mod pair {
    use euhedral_core::control_plane::{ControlPlaneLattice, UtilizationListener, UtilizationSource};
    use euhedral_hardware_utils::monitor::{HardwareUtilization, HardwareUtilizationParts, MonitorError};
    use euhedral_hardware_utils::topology::TopologyMapper;
    use euhedral_hardware_utils::topology::source::{CoreKind, LogicalCpu, TopologyInput, normalize};
    use euhedral_hardware_utils::util::CpuSet;

    use super::*;

    /// The frames a test offers at once so that their seeds spread them over every partition.
    pub(super) const FOLLOW_UPS: usize = 16;

    /// The frames a test offers one at a time to a partition, each a chance for its worker to find it empty.
    pub(super) const EMPTY_VISITS: usize = 16;

    /// The utilization a lattice in a test follows: fixed, never published again.
    struct FixedUtilization(Arc<HardwareUtilization>);

    impl UtilizationSource for FixedUtilization {
        fn utilization(&self) -> Option<Arc<HardwareUtilization>> {
            Some(Arc::clone(&self.0))
        }

        fn subscribe(&self, _listener: UtilizationListener) {}

        fn start(&self) -> Result<(), MonitorError> {
            Ok(())
        }

        fn close(&self) {}
    }

    /// A runtime with two partitions on two workers, each taking one frame at a time. The lattice sees the first two CPUs
    /// this process may run on as two cores of one socket, whatever the host's topology, so it starts a worker on each
    /// even when the host's two are SMT siblings.
    pub(super) fn two_workers() -> HostRuntime {
        let cpus = affinity::base_mask().iter().take(2).collect::<Vec<_>>();
        assert_eq!(cpus.len(), 2, "the test needs two CPUs this process may run on");
        let topology = normalize(TopologyInput {
            provider: "fallback".to_string(),
            cpus: cpus
                .iter()
                .map(|&cpu| LogicalCpu {
                    id: cpu,
                    socket_key: "fallback:package:0".to_string(),
                    die_key: "fallback:die:0".to_string(),
                    core_key: format!("fallback:core:{cpu:08x}"),
                    kind: CoreKind::Unknown,
                })
                .collect(),
            caches: Vec::new(),
        })
        .expect("two cores of one socket are a valid topology");
        let allowed = cpus.iter().copied().collect::<CpuSet>();
        let utilization = HardwareUtilization::new(HardwareUtilizationParts {
            quota_cpus: cpus.len() as f64,
            global_effective_cpus: allowed.clone(),
            ..Default::default()
        });
        let mut settings = settings();
        settings.host.max_batch_size = Auto::Value(1);
        settings.host.task_parallelism = 2;
        let lattice = ControlPlaneLattice::with_source(
            lattice_config(&settings),
            Arc::new(TopologyMapper::with_topology(topology, &allowed)),
            Arc::new(FixedUtilization(Arc::new(utilization))),
        );
        let runtime = HostRuntime::on_lattice(lattice, &settings, AsyncIoOptions::default(), drop_letter)
            .expect("the runtime starts on two cores");
        assert_eq!(
            runtime.lattice().active_workers(),
            2,
            "the lattice started a worker on each of the two cores"
        );
        runtime
    }
}

#[cfg(unix)]
use pair::{EMPTY_VISITS, FOLLOW_UPS, two_workers};

#[test]
fn start_refuses_zero_task_parallelism_naming_the_value() {
    let mut settings = settings();
    settings.host.task_parallelism = 0;
    let error =
        HostRuntime::start(&settings, AsyncIoOptions::default(), drop_letter).expect_err("zero partitions are refused");
    assert!(matches!(error, StartError::TaskParallelism(0)), "refused as {error:?}");
    assert!(
        error.to_string().contains("got 0"),
        "the message names the value: {error}"
    );
}

#[test]
fn start_refuses_cpus_that_leave_no_worker_naming_the_value() {
    let mut settings = settings();
    settings.host.cpus = Auto::Value(CpuList::parse("100000").expect("a CPU list"));
    let error = HostRuntime::start(&settings, AsyncIoOptions::default(), drop_letter).expect_err("no worker can run");
    assert!(matches!(error, StartError::NoWorkers { .. }), "refused as {error:?}");
    assert!(
        error.to_string().contains("100000"),
        "the message names the value: {error}"
    );
}

/// A gate a worker blocks on until the test opens it. A worker cannot wait on a `Handoff` (only threads outside the
/// lattice may), so the gate is a lock and a condition variable; the wait has a hang deadline.
#[allow(
    clippy::disallowed_types,
    reason = "the test blocks one worker on a gate it opens itself"
)]
struct Gate {
    open: Mutex<bool>,
    changed: Condvar,
}

#[allow(
    clippy::disallowed_types,
    clippy::disallowed_methods,
    reason = "the test blocks one worker on a gate it opens itself, with a hang deadline"
)]
impl Gate {
    fn new() -> Arc<Gate> {
        Arc::new(Gate {
            open: Mutex::new(false),
            changed: Condvar::new(),
        })
    }

    fn open(&self) {
        *self.open.lock().expect("the gate's lock") = true;
        self.changed.notify_all();
    }

    /// Whether the gate opened within the hang deadline.
    fn wait(&self) -> bool {
        let open = self.open.lock().expect("the gate's lock");
        let (open, _) = self
            .changed
            .wait_timeout_while(open, HANG, |open| !*open)
            .expect("the gate's lock");
        *open
    }
}

/// Opens a gate when dropped, so a failed assertion cannot leave a worker blocked.
struct Release(Arc<Gate>);

impl Drop for Release {
    fn drop(&mut self) {
        self.0.open();
    }
}

/// Starts a frame that blocks the only worker until `gate` opens, and returns once it runs.
fn block_worker(runtime: &HostRuntime, gate: &Arc<Gate>) {
    let started = Handoff::new();
    let (sender, gate) = (Arc::clone(&started), Arc::clone(gate));
    let spawned = runtime.spawn_unordered(move |ran| {
        sender.send(ran);
        assert!(
            gate.wait(),
            "the gate never opened: the test did not release the worker"
        );
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    assert!(
        started.wait(HANG).expect("the blocking frame started"),
        "the blocking frame ran"
    );
}

/// Registers the runtime's completion; it sends what `probe` says at the moment it runs.
fn completion_probe(runtime: &HostRuntime, probe: impl FnOnce() -> bool + Send + 'static) -> Arc<Handoff<bool>> {
    let heard = Handoff::new();
    let sender = Arc::clone(&heard);
    assert!(
        runtime.on_complete(Box::new(move || sender.send(probe()))).is_ok(),
        "the first registration is taken"
    );
    heard
}

/// Spawns a frame that reports whether it ran, and returns its report.
fn spawn_reporting(runtime: &HostRuntime) -> Arc<Handoff<bool>> {
    let report = Handoff::new();
    let sender = Arc::clone(&report);
    assert!(
        runtime.spawn_unordered(move |ran| sender.send(ran)).is_ok(),
        "an open runtime takes work"
    );
    report
}

#[test]
fn a_frame_sent_to_the_runtimes_dead_letters_reaches_the_handler_it_was_started_with() {
    let heard = Handoff::<DeadLetterReason>::new();
    let told = Arc::clone(&heard);
    let runtime = HostRuntime::start(&settings(), AsyncIoOptions::default(), move |frame, reason| {
        drop(frame);
        told.send(reason);
    })
    .expect("the runtime starts with default settings");
    let frame = OnceFrame::unordered(0, |_ran| {}).into_box();
    assert!(
        runtime
            .dead_letters()
            .try_send(frame, DeadLetterReason::SourceCompleted)
            .is_ok(),
        "the open dead letters refused a frame"
    );
    assert!(
        matches!(heard.wait(HANG), Ok(DeadLetterReason::SourceCompleted)),
        "the handler never heard the frame sent to the dead letters"
    );
    runtime.close();
}

#[test]
fn a_spawned_frame_runs_on_a_worker() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let done = spawn_reporting(&runtime);
    assert!(done.wait(HANG).expect("the frame was called"), "the frame ran");
    runtime.close();
    lattice.close().wait();
}

#[test]
fn a_graceful_close_of_an_idle_runtime_reaches_the_lattice() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    runtime.close_gracefully(far());
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close of an idle runtime never reached the lattice"),
        "the completion ran"
    );
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_graceful_close_runs_the_frame_queued_in_the_pool_before_the_lattice_close_starts() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    // The only worker is inside the blocking frame, so this frame stays queued in the pool.
    let behind = spawn_reporting(&runtime);
    let probe = Arc::clone(&behind);
    let heard = completion_probe(&runtime, move || probe.is_set());

    runtime.close_gracefully(far());
    assert!(!heard.is_set(), "nothing completes while the pool holds a frame");

    drop(release);
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the gate opened"),
        "the queued frame had run when the lattice's close started"
    );
    assert_eq!(behind.take(), Some(true), "the queued frame ran");
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_frame_running_during_a_graceful_close_spawns_a_follow_up_that_runs_before_the_close_moves_on() {
    let runtime = Arc::new(one_worker());
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let started = Handoff::new();
    let accepted = Handoff::new();
    let follow_up = Handoff::new();
    let (inside, runner, entered, told, ran) = (
        Arc::clone(&gate),
        Arc::clone(&runtime),
        Arc::clone(&started),
        Arc::clone(&accepted),
        Arc::clone(&follow_up),
    );
    let spawned = runtime.spawn_unordered(move |_| {
        entered.send(());
        assert!(
            inside.wait(),
            "the gate never opened: the test did not release the worker"
        );
        told.send(runner.spawn_unordered(move |done| ran.send(done)).is_ok());
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    started.wait(HANG).expect("the first frame never started");
    let probe = Arc::clone(&follow_up);
    let heard = completion_probe(&runtime, move || probe.is_set());

    runtime.close_gracefully(far());
    drop(release);
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the gate opened"),
        "the follow-up had run when the lattice's close started"
    );
    assert_eq!(
        accepted.take(),
        Some(true),
        "the follow-up was accepted during the graceful close"
    );
    assert_eq!(follow_up.take(), Some(true), "the follow-up ran");
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn close_starts_the_lattice_close_and_completes_before_it_returns() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    assert!(!heard.is_set(), "an open runtime has not completed");

    runtime.close();
    assert_eq!(heard.take(), Some(true), "the completion ran before close returned");
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn an_owner_sharing_the_runtime_forces_a_graceful_close_that_cannot_finish() {
    let runtime = Arc::new(one_worker());
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    let heard = completion_probe(&runtime, || true);
    let holder = Arc::clone(&runtime);
    runtime.close_gracefully(far());
    assert!(!heard.is_set(), "the graceful close waits for the blocked frame");

    runtime.close();
    assert_eq!(
        heard.take(),
        Some(true),
        "the forced close through a shared handle started the lattice's close before it returned"
    );
    drop(release);
    drop(holder);
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_frame_queued_in_the_pool_at_close_never_runs_and_hears_false() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    // The only worker is inside the blocking frame, so this frame stays queued in the pool.
    let behind = spawn_reporting(&runtime);

    runtime.close();
    assert_eq!(
        behind.take(),
        Some(false),
        "close dropped the queued frame unrun before it returned"
    );
    drop(release);
    lattice.close().wait();
    assert!(!behind.is_set(), "the dropped frame was called once");
}

/// Runs `end` on the runtime inside a frame on its only worker, and returns once the frame finished. The frame takes
/// the runtime only after the test handed it over, behind a gate.
fn end_inside_a_frame(runtime: HostRuntime, end: impl FnOnce(HostRuntime) + Send + 'static) {
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let slot = Handoff::new();
    let finished = Handoff::new();
    let (inside, taken, signal) = (Arc::clone(&gate), Arc::clone(&slot), Arc::clone(&finished));
    let spawned = runtime.spawn_unordered(move |ran| {
        assert!(ran, "the frame ran");
        assert!(
            inside.wait(),
            "the gate never opened: the test did not hand the runtime over"
        );
        end(taken
            .take()
            .expect("the runtime was handed over before the gate opened"));
        signal.send(());
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    slot.send(runtime);
    drop(release);
    finished
        .wait(HANG)
        .expect("the frame never finished: ending the runtime inside it blocked");
}

#[test]
fn close_inside_a_frame_returns_and_the_frame_finishes() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    end_inside_a_frame(runtime, |runtime| runtime.close());
    assert_eq!(
        heard.take(),
        Some(true),
        "the close inside the frame began the lattice's close"
    );
    lattice.close().wait();
}

#[test]
fn close_gracefully_inside_a_frame_returns_and_the_close_finishes_after_the_frame() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    end_inside_a_frame(runtime, |runtime| runtime.close_gracefully(far()));
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close begun inside a frame never reached the lattice"),
        "the completion ran"
    );
    lattice.close().wait();
}

#[test]
fn dropping_an_open_runtime_starts_the_forced_close() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    drop(runtime);
    assert_eq!(heard.take(), Some(true), "the drop began the lattice's close");
    lattice.close().wait();
}

#[test]
fn dropping_an_open_runtime_inside_a_frame_returns_and_starts_the_forced_close() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    end_inside_a_frame(runtime, drop);
    assert_eq!(
        heard.take(),
        Some(true),
        "the drop inside the frame began the lattice's close"
    );
    lattice.close().wait();
}

#[test]
fn dropping_a_runtime_closing_gracefully_leaves_the_graceful_close_to_finish() {
    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    block_worker(&runtime, &gate);
    let behind = spawn_reporting(&runtime);
    let probe = Arc::clone(&behind);
    let heard = completion_probe(&runtime, move || probe.is_set());
    runtime.close_gracefully(far());

    drop(runtime);
    assert!(!behind.is_set(), "the drop did not drop the queued frame");
    assert!(!heard.is_set(), "the drop did not force the close");

    drop(release);
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the drop and the gate opening"),
        "the queued frame had run when the lattice's close started"
    );
    assert_eq!(behind.take(), Some(true), "the queued frame ran");
    lattice.close().wait();
}

#[test]
fn a_spawn_after_the_graceful_close_finished_comes_back_to_the_caller() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    runtime.close_gracefully(far());
    heard
        .wait(HANG)
        .expect("the graceful close of an idle runtime never reached the lattice");

    let report = Handoff::new();
    let sender = Arc::clone(&report);
    let refused = runtime.spawn_unordered(move |ran| sender.send(ran));
    assert!(refused.is_err(), "the ended pool and dead letters hand the frame back");
    assert!(!report.is_set(), "the frame handed back is not called");
    drop(refused);
    assert_eq!(
        report.take(),
        Some(false),
        "dropping the frame handed back tells it it never ran"
    );
    drop(runtime);
    lattice.close().wait();
}

#[cfg(unix)]
#[test]
fn a_continuation_an_io_completion_spawns_after_the_pool_ended_reaches_the_dead_letters() {
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;

    use euhedral_core::generics::LatticeSource;
    use euhedral_io::IoBuf;

    let lettered = Handoff::new();
    let letter = Arc::clone(&lettered);
    let mut settings = settings();
    // One partition, so its source ending is the pool ending.
    settings.host.task_parallelism = 1;
    let runtime = Arc::new(
        HostRuntime::start(&settings, AsyncIoOptions::default(), move |frame, reason| {
            drop(frame);
            letter.send(reason);
        })
        .expect("the runtime starts with one partition"),
    );
    let lattice = Arc::clone(runtime.lattice());
    let pool_ended = Handoff::new();
    let ended = Arc::clone(&pool_ended);
    assert!(
        runtime.closing.layers().pool.frames.sources()[0]
            .on_complete(Box::new(move || ended.send(())))
            .is_ok(),
        "the pool's source has a free registration"
    );
    let heard = completion_probe(&runtime, || true);

    // A receive the I/O holds until the test writes: the graceful close stops at the I/O step.
    let (ours, mut theirs) = UnixStream::pair().expect("a socket pair");
    let (accepted, continuation) = (Handoff::new(), Handoff::new());
    let (spawner, told, called) = (Arc::clone(&runtime), Arc::clone(&accepted), Arc::clone(&continuation));
    let submitted = runtime.io().recv(
        ours.as_raw_fd(),
        IoBuf {
            bytes: vec![0; 1],
            filled: 0,
        },
        Box::new(move |_done| {
            told.send(spawner.spawn_unordered(move |ran| called.send(ran)).is_ok());
            OnceFrame::ordered(0, |_| {}).into()
        }),
    );
    assert!(submitted.is_ok(), "an open I/O takes a receive");

    runtime.close_gracefully(far());
    pool_ended.wait(HANG).expect("the idle pool never ended");
    theirs.write_all(b"x").expect("the write that completes the receive");

    assert!(
        accepted
            .wait(HANG)
            .expect("the I/O completion never ran its continuation"),
        "the dead letters took the continuation the ended pool refused"
    );
    assert_eq!(
        lettered.wait(HANG).expect("the dead-letter handler never ran"),
        DeadLetterReason::SourceCompleted,
        "the handler got the continuation as refused by a completed source"
    );
    assert_eq!(
        continuation.take(),
        Some(false),
        "the continuation was not run by the pool, and heard it never ran when the handler dropped it"
    );
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the dead letters"),
        "the completion ran"
    );
    drop(runtime);
    lattice.close().wait();
}

#[cfg(unix)]
#[test]
fn a_graceful_close_on_two_workers_waits_for_a_running_frame_and_takes_its_follow_ups_and_io() {
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::AtomicUsize;

    use euhedral_io::IoBuf;

    // While one worker runs the first frame, the other visits its own partition.
    let runtime = Arc::new(two_workers());
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    // The byte the frame's receive reads, so the receive completes as soon as it is submitted.
    let (ours, mut theirs) = UnixStream::pair().expect("a socket pair");
    theirs.write_all(b"x").expect("the write the receive reads");
    let fd = ours.as_raw_fd();
    let (started, finished, received) = (Handoff::new(), Handoff::new(), Handoff::new());
    let (accepted, ran) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (inside, runner, entered, done, heard_io) = (
        Arc::clone(&gate),
        Arc::clone(&runtime),
        Arc::clone(&started),
        Arc::clone(&finished),
        Arc::clone(&received),
    );
    let (took, followed) = (Arc::clone(&accepted), Arc::clone(&ran));
    let spawned = runtime.spawn_unordered(move |_| {
        entered.send(());
        assert!(
            inside.wait(),
            "the gate never opened: the test did not release the worker"
        );
        // Follow-ups spread over both partitions by their seeds.
        for _ in 0..FOLLOW_UPS {
            let followed = Arc::clone(&followed);
            let spawned = runner.spawn_unordered(move |called| {
                if called {
                    followed.fetch_add(1, Ordering::AcqRel);
                }
            });
            if spawned.is_ok() {
                took.fetch_add(1, Ordering::AcqRel);
            }
        }
        let submitted = runner.io().recv(
            fd,
            IoBuf {
                bytes: vec![0; 1],
                filled: 0,
            },
            Box::new(move |_done| {
                heard_io.send(true);
                OnceFrame::ordered(0, |_| {}).into()
            }),
        );
        done.send(submitted.is_ok());
    });
    assert!(spawned.is_ok(), "an open runtime takes work");
    started.wait(HANG).expect("the frame never started");
    let probes = (Arc::clone(&finished), Arc::clone(&ran), Arc::clone(&received));
    let heard = completion_probe(&runtime, move || {
        probes.0.is_set() && probes.1.load(Ordering::Acquire) == FOLLOW_UPS && probes.2.is_set()
    });

    let frames = &runtime.closing.layers().pool.frames;
    // A frame on each partition: the first to run names the partition the other worker visits while the first frame
    // runs.
    let free = Handoff::new();
    let named = Arc::new(AtomicBool::new(false));
    for partition in 0..frames.sources().len() {
        let (free, named) = (Arc::clone(&free), Arc::clone(&named));
        let offered = frames.offer(
            partition,
            OnceFrame::unordered(0, move |called| {
                if called && !named.swap(true, Ordering::AcqRel) {
                    free.send(partition);
                }
            }),
        );
        assert!(offered.is_ok(), "an open pool takes a frame on each partition");
    }
    let free = free
        .wait(HANG)
        .expect("no partition ran a frame while the first frame ran: the other worker never visited its partition");

    runtime.close_gracefully(far());
    // Frames offered to the free partition one at a time, each once the last ran, give its worker visits that find
    // the partition empty during the close: a pool that ends its partition there refuses the next frame.
    for _ in 0..EMPTY_VISITS {
        let ran = Handoff::new();
        let sender = Arc::clone(&ran);
        let offered = frames.offer(
            free,
            OnceFrame::unordered(0, move |called| {
                if called {
                    sender.send(());
                }
            }),
        );
        if offered.is_err() {
            break;
        }
        ran.wait(HANG)
            .expect("a frame the closing pool took on the free partition never ran");
    }
    drop(release);
    assert!(
        heard
            .wait(HANG)
            .expect("the graceful close never finished after the gate opened"),
        "the frame had finished and its follow-ups and I/O had run when the lattice's close started"
    );
    assert_eq!(
        accepted.load(Ordering::Acquire),
        FOLLOW_UPS,
        "every follow-up of the running frame was taken during the graceful close"
    );
    assert_eq!(
        ran.load(Ordering::Acquire),
        FOLLOW_UPS,
        "every follow-up ran: none went to the dead letters"
    );
    assert_eq!(
        finished.take(),
        Some(true),
        "the running frame's I/O was accepted during the graceful close"
    );
    assert_eq!(received.take(), Some(true), "the I/O completed");
    drop(runtime);
    lattice.close().wait();
    drop(ours);
}

#[cfg(unix)]
#[test]
fn a_spawn_once_every_admitted_frame_was_called_goes_to_the_dead_letters_while_the_pool_still_runs_frames() {
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::net::UnixStream;

    use euhedral_io::IoBuf;

    let runtime = one_worker();
    let lattice = Arc::clone(runtime.lattice());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let (ours, mut theirs) = UnixStream::pair().expect("a socket pair");
    theirs.write_all(b"x").expect("the write the receive reads");
    let entered = Handoff::new();
    let (sender, inside) = (Arc::clone(&entered), Arc::clone(&gate));
    // The only worker blocks in an I/O continuation, a frame the pool never admitted.
    let submitted = runtime.io().recv(
        ours.as_raw_fd(),
        IoBuf {
            bytes: vec![0; 1],
            filled: 0,
        },
        Box::new(move |_done| {
            OnceFrame::ordered(0, move |_| {
                sender.send(());
                assert!(
                    inside.wait(),
                    "the gate never opened: the test did not release the worker"
                );
            })
            .into()
        }),
    );
    assert!(submitted.is_ok(), "an open runtime takes the receive");
    entered.wait(HANG).expect("the continuation never ran");

    // No admitted frame is live, so the close drains the count at once, while the pool's partitions, which no worker
    // visits, still take offers.
    runtime.close_gracefully(far());
    let report = spawn_reporting(&runtime);
    drop(release);
    assert!(
        !report.wait(HANG).expect("the spawned frame was never called"),
        "a frame spawned once the count drained ran: the pool took it untracked"
    );
    drop(runtime);
    lattice.close().wait();
    drop(ours);
}

#[test]
fn admissions_are_taken_while_open_and_released_when_dropped() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let first = runtime.admit().expect("an open runtime admits");
    let second = runtime.admit().expect("an open runtime admits again");
    drop((first, second));
    // Nothing is outstanding: the graceful close does not wait.
    let heard = completion_probe(&runtime, || true);
    runtime.close_gracefully(far());
    assert!(heard.wait(HANG).expect("the close never reached the lattice"));
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_graceful_close_waits_for_an_outstanding_admission_that_still_admits_until_it_is_released() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let released = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&released);
    let heard = completion_probe(&runtime, move || seen.load(Ordering::SeqCst));
    let held = runtime.admit().expect("an open runtime admits");
    runtime.close_gracefully(far());
    // Closing with the count above zero: the work held may still take on follow-ups.
    drop(
        runtime
            .admit()
            .expect("a closing runtime admits while one is outstanding"),
    );
    released.store(true, Ordering::SeqCst);
    drop(held);
    assert!(
        heard.wait(HANG).expect("the close never reached the lattice"),
        "the close reached the lattice before the admission was released"
    );
    assert!(runtime.admit().is_none(), "a drained runtime refuses");
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_runtime_closed_with_nothing_outstanding_refuses_admissions() {
    let runtime = started();
    let lattice = Arc::clone(runtime.lattice());
    let heard = completion_probe(&runtime, || true);
    runtime.close_gracefully(far());
    assert!(heard.wait(HANG).expect("the close never reached the lattice"));
    assert!(runtime.admit().is_none());
    drop(runtime);
    lattice.close().wait();
}

#[test]
fn a_host_step_keeps_admission_through_its_finalizer_during_graceful_close() {
    let runtime = Arc::new(one_worker());
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let entered = Handoff::new();
    let followed = Handoff::new();
    let (inside, step_started) = (Arc::clone(&gate), Arc::clone(&entered));
    let (runner, reported) = (Arc::clone(&runtime), Arc::clone(&followed));
    assert!(
        runtime
            .spawn_then(
                move |ran| {
                    assert!(ran);
                    step_started.send(());
                    assert!(inside.wait(), "the test never released the host step");
                    Some(42)
                },
                move |value| {
                    assert!(runner.spawn_unordered(move |ran| reported.send((ran, value))).is_ok());
                },
            )
            .is_ok()
    );
    entered.wait(HANG).expect("the host step never started");
    let probe = Arc::clone(&followed);
    let ended = completion_probe(&runtime, move || probe.is_set());

    runtime.close_gracefully(far());
    drop(release);

    assert!(ended.wait(HANG).expect("the host never finished closing"));
    assert_eq!(followed.take(), Some((true, 42)));
}

#[test]
fn a_refused_host_step_reports_unrun_and_never_offers_its_successor() {
    let runtime = started();
    let ended = completion_probe(&runtime, || true);
    runtime.close_gracefully(far());
    assert!(ended.wait(HANG).expect("the host never finished closing"));

    let (ran, advanced) = (Handoff::new(), Handoff::new());
    let (step, next) = (Arc::clone(&ran), Arc::clone(&advanced));
    let refused = runtime.spawn_then(
        move |ran| {
            step.send(ran);
            Some(42)
        },
        move |value| next.send(value),
    );
    assert!(refused.is_err());
    assert!(!ran.is_set());
    drop(refused);
    assert_eq!(ran.take(), Some(false));
    assert!(!advanced.is_set());
}

#[test]
fn a_host_step_discarded_by_the_pool_releases_admission_without_a_successor() {
    let runtime = one_worker();
    let gate = Gate::new();
    let release = Release(Arc::clone(&gate));
    let entered = Handoff::new();
    let (inside, step_started) = (Arc::clone(&gate), Arc::clone(&entered));
    assert!(
        runtime
            .spawn_unordered(move |ran| {
                assert!(ran);
                step_started.send(());
                assert!(inside.wait(), "the test never released the blocked worker");
            })
            .is_ok()
    );
    entered.wait(HANG).expect("the worker never reached the gate");
    let (ran, advanced) = (Handoff::new(), Handoff::new());
    let (step, next) = (Arc::clone(&ran), Arc::clone(&advanced));
    assert!(
        runtime
            .spawn_then(
                move |ran| {
                    step.send(ran);
                    Some(42)
                },
                move |value| next.send(value),
            )
            .is_ok()
    );

    runtime.closing.layers().pool.frames.complete();
    let ended = completion_probe(&runtime, || true);
    runtime.close_gracefully(far());
    drop(release);

    assert!(!ran.wait(HANG).expect("the discarded host frame never settled"));
    assert!(ended.wait(HANG).expect("the discarded host frame held admission"));
    assert!(!advanced.is_set());
}
