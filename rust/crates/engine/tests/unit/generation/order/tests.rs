use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use super::*;
use crate::plan::View;

const A: SequenceId = SequenceId(0);
const B: SequenceId = SequenceId(1);

/// A started job: its number; a clone is another pin, counted while it lives.
pub(super) struct Pin {
    serial: u64,
    pins: Arc<AtomicUsize>,
}

impl Pin {
    fn new(serial: u64, pins: &Arc<AtomicUsize>) -> Pin {
        pins.fetch_add(1, Ordering::SeqCst);
        Pin {
            serial,
            pins: Arc::clone(pins),
        }
    }
}

impl Clone for Pin {
    fn clone(&self) -> Pin {
        Pin::new(self.serial, &self.pins)
    }
}

impl Drop for Pin {
    fn drop(&mut self) {
        self.pins.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
pub(super) struct Fake {
    /// For each start: the job, and the jobs it started behind.
    log: Mutex<Vec<(u64, Vec<u64>)>>,
    pins: Arc<AtomicUsize>,
    refuse: Mutex<Vec<u64>>,
    panics: Mutex<Vec<u64>>,
    /// Each pass that started as one job: its members, in order, and what it started behind.
    passes: Mutex<Vec<(Vec<u64>, Vec<u64>)>>,
    /// The kill flag of each pass that started as one job.
    kills: Mutex<Vec<Arc<AtomicBool>>>,
    /// The flags the launcher was told were set, in order.
    killed: Mutex<Vec<Arc<AtomicBool>>>,
    /// Whether the launcher refuses to run passes as one job.
    unbatchable: AtomicBool,
    /// Whether asking the launcher if a pass can be one job panics.
    batchable_panics: AtomicBool,
}

/// A job of `rows` rows with the number `serial`.
fn job(serial: u64, rows: u64) -> u64 {
    serial | (rows << 32)
}

/// The number a pass of one job has: far from the jobs'.
const PASS: u64 = 1_000_000;

impl Fake {
    pub(super) fn starts(&self) -> Vec<(u64, Vec<u64>)> {
        self.log.lock().unwrap().clone()
    }

    fn alive(&self) -> usize {
        self.pins.load(Ordering::SeqCst)
    }
}

impl Launch for Fake {
    type Job = u64;
    type Started = Pin;

    fn serial(job: &u64) -> u64 {
        *job & 0xFFFF_FFFF
    }

    fn serial_of(started: &Pin) -> u64 {
        started.serial
    }

    fn killed(&self, kill: &Arc<AtomicBool>) {
        self.killed.lock().unwrap().push(Arc::clone(kill));
    }

    fn start(&self, job: u64, _kill: Arc<AtomicBool>, after: &[&Pin]) -> Result<Pin, StartError> {
        let job = Self::serial(&job);
        assert!(!self.panics.lock().unwrap().contains(&job), "the launcher panics");
        if self.refuse.lock().unwrap().contains(&job) {
            return Err(StartError::NoView(View::Decode));
        }
        let behind = after.iter().map(|started| started.serial).collect();
        self.log.lock().unwrap().push((job, behind));
        Ok(Pin::new(job, &self.pins))
    }

    fn rows(job: &u64) -> usize {
        (((*job >> 32) & 0xFFFF) as usize).max(1)
    }

    fn class(job: &u64) -> u64 {
        *job >> 48
    }

    fn batchable(&self, _members: &[(SequenceId, &u64)]) -> bool {
        assert!(!self.batchable_panics.load(Ordering::SeqCst), "the launcher panics");
        !self.unbatchable.load(Ordering::SeqCst)
    }

    fn start_pass(
        &self,
        members: Vec<(SequenceId, u64, Arc<AtomicBool>)>,
        kill: Arc<AtomicBool>,
        after: &[&Pin],
    ) -> Result<Pin, StartError> {
        let serials: Vec<u64> = members.iter().map(|(_, job, _)| Self::serial(job)).collect();
        if serials
            .iter()
            .any(|serial| self.refuse.lock().unwrap().contains(serial))
        {
            return Err(StartError::Batch("refused".to_string()));
        }
        let behind = after.iter().map(|started| started.serial).collect();
        let serial = PASS + serials[0];
        self.passes.lock().unwrap().push((serials, behind));
        self.kills.lock().unwrap().push(kill);
        Ok(Pin::new(serial, &self.pins))
    }
}

pub(super) type Told = Arc<Mutex<Vec<(usize, u64, String)>>>;

fn owner_of(sequences: usize) -> (WorkspaceOwner<Fake>, Arc<Fake>, Told, Arc<[AtomicU64]>) {
    owner_with(sequences, PassCaps::new(64, 8).unwrap())
}

fn owner_with(sequences: usize, caps: PassCaps) -> (WorkspaceOwner<Fake>, Arc<Fake>, Told, Arc<[AtomicU64]>) {
    let told: Told = Arc::default();
    let replies = (0..sequences)
        .map(|sequence| {
            let told = Arc::clone(&told);
            Box::new(move |serial, error: StartError| told.lock().unwrap().push((sequence, serial, error.to_string())))
                as Reply
        })
        .collect::<Vec<_>>();
    let queue = MpscQueue::<Message>::new(INBOX_CHUNK);
    let gate: Arc<[AtomicU64]> = Arc::new([AtomicU64::new(NONE)]);
    let ended: Arc<[AtomicU64]> = (0..sequences).map(|_| AtomicU64::new(NONE)).collect();
    let owner = WorkspaceOwner::new(
        queue.consumer(),
        replies.into(),
        Arc::clone(&gate),
        vec![0; sequences].into(),
        ended,
        &caps,
        Arc::default(),
    );
    // The queue's producing end is not needed: the tests tell the owner through `retire`.
    mem::forget(queue);
    (owner, Arc::new(Fake::default()), told, gate)
}

fn admit(
    owner: &mut WorkspaceOwner<Fake>,
    fake: &Arc<Fake>,
    sequence: SequenceId,
    job: u64,
    on_workspace: bool,
    more: bool,
) -> Result<(), StartError> {
    owner.admit(sequence, Arc::clone(fake), job, Arc::default(), on_workspace, more)
}

/// Tells the owner `serial` retired, as the sequence's owner does when the gate names it.
fn retire(owner: &mut WorkspaceOwner<Fake>, serial: u64) {
    owner.retire(serial);
    owner.flush();
}

#[test]
fn starts_follow_post_order_and_wait_on_both_edges() {
    let (mut owner, fake, _, _) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    admit(&mut owner, &fake, B, 2, true, true).unwrap();
    admit(&mut owner, &fake, A, 3, true, true).unwrap();
    admit(&mut owner, &fake, B, 4, true, true).unwrap();
    // Each waits on the last on the workspace; the sequence's own is a second edge unless it is the same quantum.
    assert_eq!(
        fake.starts(),
        vec![(1, vec![]), (2, vec![1]), (3, vec![1, 2]), (4, vec![2, 3])]
    );
}

#[test]
fn a_job_of_the_sequence_alone_does_not_wait_on_another_sequence() {
    let (mut owner, fake, _, _) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    admit(&mut owner, &fake, B, 2, false, true).unwrap();
    admit(&mut owner, &fake, B, 3, false, true).unwrap();
    // The workspace's last stays A's: B's jobs took no edge to it, and B's second waits only on B's first.
    assert_eq!(fake.starts(), vec![(1, vec![]), (2, vec![]), (3, vec![2])]);
    admit(&mut owner, &fake, A, 4, true, true).unwrap();
    assert_eq!(fake.starts()[3], (4, vec![1]));
}

/// What a sequence alone started behind before the workspace had an owner: the quantum before it while that was
/// admitted with `more` and the chain was not ended.
#[test]
fn with_one_sequence_the_edges_are_the_chains() {
    // (job, more, release after it)
    let patterns: [&[(u64, bool, bool)]; 5] = [
        // greedy: depth two chains each behind the one before
        &[(1, true, false), (2, true, false), (3, true, false), (4, false, false)],
        // forced and sampled: depth one, nothing chained
        &[(1, false, false), (2, false, false), (3, false, false)],
        // speculative: catch-up and draft chained, the verification ends the chain
        &[
            (1, true, false),
            (2, true, false),
            (3, false, false),
            (4, true, false),
            (5, false, false),
        ],
        // a stop ends the chain after a quantum that expected another
        &[(1, true, false), (2, true, true), (3, true, false), (4, false, false)],
        // the end of the steps
        &[(1, true, false), (2, true, true), (3, false, false)],
    ];
    for pattern in patterns {
        let (mut owner, fake, _, _) = owner_of(1);
        let mut chain: Option<u64> = None;
        let mut expected = Vec::new();
        for &(job, more, release) in pattern {
            // The sequence's owner admits the next only after the retirement of a quantum with nothing behind it.
            expected.push((job, chain.into_iter().collect::<Vec<_>>()));
            admit(&mut owner, &fake, A, job, true, more).unwrap();
            chain = more.then_some(job);
            if release {
                owner.release(A);
                chain = None;
            }
            retire(&mut owner, job);
        }
        assert_eq!(fake.starts(), expected, "{pattern:?}");
        assert_eq!(
            fake.alive(),
            2 * usize::from(chain.is_some()),
            "{pattern:?}: only the chain's last is kept"
        );
    }
}

#[test]
fn the_workspace_waits_for_the_quantum_nothing_is_started_behind() {
    let (mut owner, fake, _, gate) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    admit(&mut owner, &fake, B, 2, true, true).unwrap();
    // A's chain ends: its last, the workspace's last, is let go so that it can retire, and the workspace is gated.
    admit(&mut owner, &fake, A, 3, true, false).unwrap();
    assert_eq!(gate[0].load(Ordering::Acquire), 3);
    // B's next, a job of B that uses only B's state (behind B's own), and a third of A's wait in post order.
    admit(&mut owner, &fake, B, 4, true, true).unwrap();
    admit(&mut owner, &fake, B, 5, false, true).unwrap();
    admit(&mut owner, &fake, A, 6, true, true).unwrap();
    assert_eq!(fake.starts(), vec![(1, vec![]), (2, vec![1]), (3, vec![1, 2])]);
    retire(&mut owner, 3);
    // They start with no edge to the retired quantum, B's behind B's own.
    assert_eq!(
        fake.starts()[3..],
        [(4, vec![2]), (5, vec![4]), (6, vec![4])],
        "in the order they were posted"
    );
    assert_eq!(gate[0].load(Ordering::Acquire), NONE);
}

#[test]
fn a_release_lets_the_last_quantum_retire_and_gates_the_workspace_on_it() {
    let (mut owner, fake, _, gate) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    assert_eq!(fake.alive(), 2);
    owner.release(A);
    assert_eq!(fake.alive(), 0, "nothing is pinned: the quantum can retire");
    assert_eq!(gate[0].load(Ordering::Acquire), 1);
    admit(&mut owner, &fake, B, 2, true, true).unwrap();
    assert_eq!(
        fake.starts().len(),
        1,
        "B waits for the quantum it cannot be ordered behind"
    );
    retire(&mut owner, 1);
    assert_eq!(fake.starts()[1], (2, vec![]));
    // A release of a sequence that is not the workspace's last gates nothing.
    admit(&mut owner, &fake, A, 3, true, true).unwrap();
    owner.release(B);
    assert_eq!(gate[0].load(Ordering::Acquire), NONE);
    // B's own last ended its chain, though, and B starts nothing before it retired.
    admit(&mut owner, &fake, B, 4, true, true).unwrap();
    assert_eq!(fake.starts().len(), 3);
    retire(&mut owner, 2);
    assert_eq!(fake.starts()[3], (4, vec![3]));
}

/// The jobs a sequence admits that touch only its state (the prefix cache's copies), in the three places they can
/// meet the chain.
#[test]
fn a_job_of_the_sequence_alone_starts_behind_the_sequences_last_work_in_every_case() {
    // The chain goes on: the job is ordered behind the quantum by an edge.
    {
        let (mut owner, fake, _, _) = owner_of(2);
        admit(&mut owner, &fake, A, 1, true, true).unwrap();
        admit(&mut owner, &fake, A, 2, false, true).unwrap();
        assert_eq!(fake.starts(), vec![(1, vec![]), (2, vec![1])]);
    }

    // The chain ended with the quantum: the quantum is not pinned and may be running, so the job waits for its
    // retirement, and then starts with no edge to it.
    {
        let (mut owner, fake, _, _) = owner_of(2);
        admit(&mut owner, &fake, A, 1, true, false).unwrap();
        admit(&mut owner, &fake, A, 2, false, true).unwrap();
        assert_eq!(fake.starts(), vec![(1, vec![])], "the job waits for the quantum");
        retire(&mut owner, 1);
        assert_eq!(fake.starts(), vec![(1, vec![]), (2, vec![])]);
    }

    // The chain of another sequence ended: the workspace is gated on that quantum, which is no concern of this
    // sequence's job; it starts at once, behind its own sequence's last only.
    let (mut owner, fake, _, _) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    admit(&mut owner, &fake, B, 2, true, true).unwrap();
    owner.release(B);
    admit(&mut owner, &fake, A, 3, false, true).unwrap();
    assert_eq!(fake.starts()[2], (3, vec![1]));
    admit(&mut owner, &fake, A, 4, false, false).unwrap();
    assert_eq!(fake.starts()[3], (4, vec![3]));
    // The job that ended its chain is waited for in its turn: the sequence's next quantum starts after it retired.
    admit(&mut owner, &fake, A, 5, true, true).unwrap();
    assert_eq!(fake.starts().len(), 4);
    retire(&mut owner, 4);
    assert_eq!(fake.starts().len(), 4, "the workspace is still gated on B's quantum");
    retire(&mut owner, 2);
    assert_eq!(fake.starts()[4], (5, vec![]));
}

#[test]
fn a_job_waits_for_a_chain_ended_by_a_release_too() {
    let (mut owner, fake, _, _) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    owner.release(A);
    admit(&mut owner, &fake, A, 2, false, true).unwrap();
    assert_eq!(fake.starts().len(), 1);
    retire(&mut owner, 1);
    assert_eq!(fake.starts()[1], (2, vec![]));
}

#[test]
fn a_release_waits_behind_its_sequences_admissions() {
    let (mut owner, fake, _, _) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, false).unwrap();
    admit(&mut owner, &fake, B, 2, true, true).unwrap();
    owner.release(B);
    // B's job and its release wait for A's quantum: B's pin is not dropped before its job started.
    assert_eq!(fake.starts().len(), 1);
    retire(&mut owner, 1);
    assert_eq!(fake.starts()[1], (2, vec![]));
    assert_eq!(fake.alive(), 0);
}

#[test]
fn a_start_that_fails_now_is_the_calls_result_and_takes_no_place_on_the_workspace() {
    let (mut owner, fake, told, _) = owner_of(2);
    fake.refuse.lock().unwrap().push(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    assert!(admit(&mut owner, &fake, B, 2, true, true).is_err());
    admit(&mut owner, &fake, A, 3, true, true).unwrap();
    // A start that fails now is the call's result: nothing is told, and the caller admits nothing behind it.
    assert!(told.lock().unwrap().is_empty());
    // The refused job took no place on the workspace.
    assert_eq!(fake.starts(), vec![(1, vec![]), (3, vec![1])]);
}

#[test]
fn a_start_that_fails_without_more_lets_go_of_the_chain_before_it() {
    let (mut owner, fake, told, gate) = owner_of(1);
    fake.refuse.lock().unwrap().push(2);
    // Drafts are admitted with more behind them; the verification that ends the step is not.
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    assert_eq!(fake.alive(), 2);
    let refused = admit(&mut owner, &fake, A, 2, true, false);
    assert!(matches!(refused, Err(StartError::NoView(_))));
    assert_eq!(fake.alive(), 0, "nothing stays pinned for a chain that ends");
    assert_eq!(
        gate[0].load(Ordering::Acquire),
        1,
        "the workspace waits for the quantum let go of"
    );
    assert!(
        told.lock().unwrap().is_empty(),
        "a start that fails now is the call's result"
    );
}

#[test]
fn a_quantum_of_the_sequence_alone_that_ends_its_chain_lets_go_of_its_last_on_the_workspace() {
    let (mut owner, fake, _, gate) = owner_of(2);
    admit(&mut owner, &fake, A, 1, true, true).unwrap();
    admit(&mut owner, &fake, A, 2, false, false).unwrap();
    assert_eq!(fake.alive(), 0);
    assert_eq!(gate[0].load(Ordering::Acquire), 1);
}

#[test]
fn a_waiting_start_that_fails_is_told_when_the_gate_opens() {
    let (mut owner, fake, told, _) = owner_of(2);
    fake.refuse.lock().unwrap().push(2);
    admit(&mut owner, &fake, A, 1, true, false).unwrap();
    admit(&mut owner, &fake, B, 2, true, true).unwrap();
    assert!(told.lock().unwrap().is_empty());
    retire(&mut owner, 1);
    let told = told.lock().unwrap();
    assert_eq!(told.len(), 1);
    assert_eq!((told[0].0, told[0].1), (1, 2));
}

#[test]
fn a_launcher_that_panics_is_a_failed_start_and_what_waits_behind_it_still_starts() {
    let (mut owner, fake, told, _) = owner_of(2);
    fake.panics.lock().unwrap().push(2);
    admit(&mut owner, &fake, A, 1, true, false).unwrap();
    admit(&mut owner, &fake, B, 2, true, true).unwrap();
    admit(&mut owner, &fake, B, 3, true, true).unwrap();
    assert_eq!(fake.starts().len(), 1);
    retire(&mut owner, 1);
    assert_eq!(
        told.lock().unwrap().iter().map(|told| told.1).collect::<Vec<_>>(),
        vec![2]
    );
    assert_eq!(
        fake.starts()[1],
        (3, vec![]),
        "the admission behind the panic was not lost"
    );
    // Started at once, it is the call's result.
    let refused = admit(&mut owner, &fake, B, 2, true, true);
    assert!(matches!(refused, Err(StartError::Panicked)));
}

#[test]
fn the_gate_opens_through_the_owner_when_the_quantum_retires() {
    let order = Order::<Fake>::new(
        vec![Box::new(|_, _| {}), Box::new(|_, _| {})],
        vec![0; 2],
        1,
        2,
        PassCaps::new(64, 8).unwrap(),
        Box::new(|_| false),
    )
    .unwrap();
    let fake = Arc::new(Fake::default());
    order.admit(A, &fake, 1u64, Arc::default(), true, false).unwrap();
    order.admit(B, &fake, 2u64, Arc::default(), true, true).unwrap();
    assert_eq!(fake.starts().len(), 1, "the workspace waits for the quantum 1");
    // Another quantum's retirement opens nothing.
    order.retired(A, 2);
    assert_eq!(fake.starts().len(), 1);
    order.retired(A, 1);
    assert_eq!(fake.starts()[1], (2, vec![]));
}

#[test]
fn a_closed_owner_refuses_every_admission_it_is_given() {
    let told: Told = Arc::default();
    let log = Arc::clone(&told);
    let reply: Reply = Box::new(move |serial, error| log.lock().unwrap().push((0, serial, error.to_string())));
    let order = Order::<Fake>::new(
        vec![reply],
        vec![0],
        1,
        2,
        PassCaps::new(64, 8).unwrap(),
        Box::new(|_| false),
    )
    .unwrap();
    let fake = Arc::new(Fake::default());
    assert!(order.close().is_some());
    // The refusal is the result of the call, so that the caller admits nothing behind it.
    let refused = order.admit(A, &fake, 7u64, Arc::default(), true, true);
    assert!(matches!(refused, Err(StartError::Closed)));
    assert!(told.lock().unwrap().is_empty());
    assert!(fake.starts().is_empty());
}

#[test]
fn admissions_through_the_mailbox_start_in_post_order() {
    let order = Order::<Fake>::new(
        vec![Box::new(|_, _| {}), Box::new(|_, _| {})],
        vec![0; 2],
        1,
        2,
        PassCaps::new(64, 8).unwrap(),
        Box::new(|_| false),
    )
    .unwrap();
    let fake = Arc::new(Fake::default());
    for job in 1u64..=6 {
        order
            .admit(SequenceId(job as usize % 2), &fake, job, Arc::default(), true, true)
            .unwrap();
    }
    let starts = fake.starts();
    assert_eq!(
        starts.iter().map(|start| start.0).collect::<Vec<_>>(),
        vec![1, 2, 3, 4, 5, 6]
    );
    assert_eq!(starts[2], (3, vec![1, 2]));
    // The pins go with the owner at the engine's end.
    drop(order.close());
    assert_eq!(fake.alive(), 0);
}

#[test]
fn the_records_of_the_sequences_never_overlap() {
    let order = Order::<Fake>::new(
        vec![Box::new(|_, _| {}), Box::new(|_, _| {}), Box::new(|_, _| {})],
        vec![0; 3],
        1,
        3,
        PassCaps::new(64, 8).unwrap(),
        Box::new(|_| false),
    )
    .unwrap();
    let mut seen = HashSet::new();
    for sequence in 0..3 {
        // However far a sequence counts its quanta, it stays inside its own range.
        for local in 0..20 {
            let record = order.record(SequenceId(sequence), local);
            assert!((sequence * 3..sequence * 3 + 3).contains(&record));
            seen.insert((record, sequence));
        }
    }
    assert_eq!(seen.len(), 9);
    assert_eq!(order.records(), 3);
}

const C: SequenceId = SequenceId(2);

fn kill() -> Arc<AtomicBool> {
    Arc::default()
}

fn offer(owner: &mut WorkspaceOwner<Fake>, fake: &Arc<Fake>, sequence: SequenceId, job: u64) -> Result<(), StartError> {
    owner.offer(sequence, Arc::clone(fake), job, kill())
}

/// Two sequences' offers batched: A's step runs alone first, B's waits, and A's next step joins B's.
fn batched_pair() -> (WorkspaceOwner<Fake>, Arc<Fake>, Told, Arc<[AtomicU64]>) {
    let (mut owner, fake, told, gate) = owner_of(3);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    assert_eq!(
        fake.starts(),
        vec![(1, vec![])],
        "the first offer starts at once, alone"
    );
    retire(&mut owner, 1);
    assert_eq!(fake.starts().len(), 1, "B's step waits for A to report");
    offer(&mut owner, &fake, A, job(3, 4)).unwrap();
    (owner, fake, told, gate)
}

#[test]
fn a_pass_of_one_starts_exactly_the_job_an_admission_starts() {
    let (mut owner, fake, _, _) = owner_of(2);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    let (mut plain, plain_fake, _, _) = owner_of(2);
    admit(&mut plain, &plain_fake, A, job(1, 4), true, false).unwrap();
    assert_eq!(fake.starts(), plain_fake.starts());
    assert!(fake.passes.lock().unwrap().is_empty(), "a pass of one is not a batch");
    assert_eq!(
        owner.counters.read(),
        PassStatistics {
            passes: 1,
            rows: 4,
            segments: 1,
            batched: 0
        }
    );
}

#[test]
fn offers_of_several_sequences_run_as_one_job() {
    let (_owner, fake, told, _) = batched_pair();
    let passes = fake.passes.lock().unwrap();
    assert_eq!(passes.len(), 1);
    assert_eq!(passes[0].0, vec![2, 3], "in the order offered");
    assert_eq!(fake.starts().len(), 1, "no member started alone");
    assert!(told.lock().unwrap().is_empty());
}

#[test]
fn the_statistics_count_passes_rows_segments_and_batched_passes() {
    let (owner, _fake, _, _) = batched_pair();
    assert_eq!(
        owner.counters.read(),
        PassStatistics {
            passes: 2,
            rows: 12,
            segments: 3,
            batched: 1
        }
    );
}

#[test]
fn every_started_pass_is_counted_by_its_rows_and_parts() {
    let (mut owner, fake, _, _) = owner_of(2);
    offer(&mut owner, &fake, A, job(1, 1)).unwrap();
    assert_eq!(
        owner.counters.read(),
        PassStatistics {
            passes: 1,
            rows: 1,
            segments: 1,
            batched: 0
        }
    );
    // A pass the launcher refuses to batch is counted as the passes of one its members run as.
    let (mut owner, fake, _, _) = owner_of(2);
    fake.unbatchable.store(true, Ordering::SeqCst);
    offer(&mut owner, &fake, A, job(1, 2)).unwrap();
    offer(&mut owner, &fake, B, job(2, 3)).unwrap();
    retire(&mut owner, 1);
    offer(&mut owner, &fake, A, job(3, 2)).unwrap();
    retire(&mut owner, 2);
    assert_eq!(
        owner.counters.read(),
        PassStatistics {
            passes: 3,
            rows: 7,
            segments: 3,
            batched: 0
        }
    );
}

#[test]
fn a_batch_stops_only_when_every_member_is_cancelled() {
    let (mut owner, fake, _, _) = owner_of(3);
    let (a, b) = (kill(), kill());
    owner.offer(A, Arc::clone(&fake), job(1, 4), kill()).unwrap();
    owner.offer(B, Arc::clone(&fake), job(2, 4), Arc::clone(&b)).unwrap();
    retire(&mut owner, 1);
    owner.offer(A, Arc::clone(&fake), job(3, 4), Arc::clone(&a)).unwrap();
    let batch_kill = Arc::clone(&fake.kills.lock().unwrap()[0]);
    a.store(true, Ordering::Release);
    owner.leave(A);
    assert!(
        !batch_kill.load(Ordering::Acquire),
        "one cancelled member does not stop the others"
    );
    assert!(fake.killed.lock().unwrap().is_empty(), "nothing was told of a kill");
    b.store(true, Ordering::Release);
    owner.leave(B);
    assert!(batch_kill.load(Ordering::Acquire), "all cancelled: the job stops");
    // The launcher hears of it, so what waits on the flag can give up; once, however often the pass is re-evaluated.
    owner.leave(B);
    let killed = fake.killed.lock().unwrap();
    assert_eq!(killed.len(), 1);
    assert!(Arc::ptr_eq(&killed[0], &batch_kill));
}

#[test]
fn a_batch_gates_the_workspace_and_its_retirement_opens_it() {
    let (mut owner, _fake, _, gate) = batched_pair();
    assert_eq!(gate[0].load(Ordering::Acquire), PASS + 2);
    retire(&mut owner, PASS + 2);
    assert_eq!(gate[0].load(Ordering::Acquire), NONE);
}

#[test]
fn offers_of_different_classes_form_separate_passes() {
    let (mut owner, fake, told, _) = owner_of(3);
    let class = |serial: u64, class: u64| job(serial, 4) | (class << 48);
    offer(&mut owner, &fake, A, class(1, 1)).unwrap();
    offer(&mut owner, &fake, C, class(3, 1)).unwrap();
    offer(&mut owner, &fake, B, class(2, 2)).unwrap();
    retire(&mut owner, 1);
    offer(&mut owner, &fake, A, class(4, 1)).unwrap();
    // C and A share a pass; B, of another class, waits behind it instead of spoiling it.
    assert_eq!(fake.passes.lock().unwrap().len(), 1);
    assert_eq!(fake.passes.lock().unwrap()[0].0, vec![3, 4]);
    assert!(told.lock().unwrap().is_empty());
    assert!(owner.slots[0].assembler.has_pending(B));
    retire(&mut owner, PASS + 3);
    offer(&mut owner, &fake, C, class(5, 1)).unwrap();
    offer(&mut owner, &fake, A, class(6, 1)).unwrap();
    // B's pass forms next, with its own class: one pass of one job, then the others.
    assert_eq!(fake.starts().last().map(|(job, _)| *job), Some(2));
    assert!(fake.passes.lock().unwrap().len() == 1);
    assert!(told.lock().unwrap().is_empty());
}

#[test]
fn a_launcher_that_panics_when_asked_runs_the_members_alone() {
    let (mut owner, fake, told, _) = owner_of(3);
    fake.batchable_panics.store(true, Ordering::SeqCst);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    retire(&mut owner, 1);
    offer(&mut owner, &fake, A, job(3, 4)).unwrap();
    assert!(fake.passes.lock().unwrap().is_empty());
    assert_eq!(
        fake.starts().iter().map(|(job, _)| *job).collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert!(told.lock().unwrap().is_empty());
    // Each member still pays its retirement, so the next pass forms.
    retire(&mut owner, 2);
    assert_eq!(fake.starts().last().map(|(job, _)| *job), Some(3));
}

#[test]
fn the_retirement_of_a_batched_pass_lets_the_next_pass_form() {
    let (mut owner, fake, _, _) = batched_pair();
    offer(&mut owner, &fake, A, job(4, 4)).unwrap();
    offer(&mut owner, &fake, B, job(5, 4)).unwrap();
    assert_eq!(
        fake.passes.lock().unwrap().len(),
        1,
        "nothing forms while the pass runs"
    );
    retire(&mut owner, PASS + 2);
    owner.settle();
    assert_eq!(
        fake.passes.lock().unwrap().len(),
        2,
        "its retirement releases the next pass"
    );
    assert_eq!(fake.passes.lock().unwrap()[1].0, vec![4, 5]);
}

#[test]
fn a_pass_the_launcher_refuses_to_batch_runs_each_member_alone() {
    let (mut owner, fake, _, _) = owner_of(3);
    fake.unbatchable.store(true, Ordering::SeqCst);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    retire(&mut owner, 1);
    offer(&mut owner, &fake, A, job(3, 4)).unwrap();
    assert!(fake.passes.lock().unwrap().is_empty());
    assert_eq!(
        fake.starts().iter().map(|(job, _)| *job).collect::<Vec<_>>(),
        vec![1, 2]
    );
    // The second member starts behind the first, and the next pass waits for both retirements.
    retire(&mut owner, 2);
    assert_eq!(
        fake.starts().iter().map(|(job, _)| *job).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

#[test]
fn a_batch_that_fails_to_start_tells_every_member_and_the_next_pass_forms() {
    let (mut owner, fake, told, _) = owner_of(3);
    fake.refuse.lock().unwrap().push(3);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    retire(&mut owner, 1);
    offer(&mut owner, &fake, A, job(3, 4)).unwrap();
    assert_eq!(told.lock().unwrap().len(), 2, "both members are told");
    // The failed pass owed nothing: a new pass forms at once.
    offer(&mut owner, &fake, A, job(4, 4)).unwrap();
    assert_eq!(fake.starts().last().map(|(job, _)| *job), Some(4));
}

#[test]
fn a_member_that_fails_alone_still_pays_its_retirement() {
    let (mut owner, fake, told, _) = owner_of(3);
    fake.unbatchable.store(true, Ordering::SeqCst);
    fake.refuse.lock().unwrap().push(2);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    retire(&mut owner, 1);
    offer(&mut owner, &fake, A, job(3, 4)).unwrap();
    // B's job failed to start (told), A's started; once A's retires the next pass may form.
    assert_eq!(told.lock().unwrap().len(), 1);
    retire(&mut owner, 3);
    offer(&mut owner, &fake, A, job(4, 4)).unwrap();
    assert!(
        fake.starts().iter().any(|(job, _)| *job == 4),
        "the pass after the failed one forms"
    );
}

#[test]
fn a_pending_offer_that_leaves_is_returned_and_does_not_block_the_others() {
    let (mut owner, fake, told, _) = owner_of(3);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    offer(&mut owner, &fake, C, job(3, 4)).unwrap();
    owner.leave(B);
    assert_eq!(*told.lock().unwrap(), vec![(1, 2, StartError::Withdrawn.to_string())]);
    retire(&mut owner, 1);
    owner.leave(A);
    assert_eq!(
        fake.starts().iter().map(|(job, _)| *job).collect::<Vec<_>>(),
        vec![1, 3]
    );
}

#[test]
fn a_member_whose_next_step_is_not_offered_stops_the_pass_waiting_for_it() {
    let (mut owner, fake, _, _) = owner_of(3);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    retire(&mut owner, 1);
    assert_eq!(fake.starts().len(), 1, "B waits for A's report");
    owner.leave(A);
    assert_eq!(
        fake.starts().iter().map(|(job, _)| *job).collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn a_second_offer_of_a_sequence_is_refused_and_leaves_nothing() {
    let (mut owner, fake, _, _) = owner_of(2);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    assert!(offer(&mut owner, &fake, B, job(3, 4)).is_err());
    assert_eq!(
        owner.slots[0].assembler.pending(),
        1,
        "the refused offer left nothing behind"
    );
}

#[test]
fn closing_the_owner_refuses_the_pending_offers_and_it_goes_idle() {
    let (mut owner, fake, told, _) = owner_of(3);
    offer(&mut owner, &fake, A, job(1, 4)).unwrap();
    offer(&mut owner, &fake, B, job(2, 4)).unwrap();
    assert!(!owner.idle());
    owner.abandon("closed");
    assert_eq!(*told.lock().unwrap(), vec![(1, 2, StartError::Closed.to_string())]);
    assert!(owner.idle());
}
