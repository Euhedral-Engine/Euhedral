use crate::frames::step;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;

use euhedral_core::generics::AbstractExecutor;
use euhedral_core::impls::DefaultExecutor;
use euhedral_graph::QueueId;

use super::*;

#[test]
fn a_placement_is_read_from_the_file_it_names_and_from_the_base_when_it_names_none() {
    let file_of = [0, 2, 1];
    assert_eq!(file_index(&file_of, 1), 2);
    assert_eq!(file_index(&file_of, 2), 1);
    assert_eq!(file_index(&file_of, 3), 0);
    assert_eq!(file_index(&[], 5), 0);
}

/// A lane whose ring holds `slots` markers: it refuses a submission while that many are in flight.
#[derive(Debug)]
struct Ring {
    id: QueueId,
    slots: u64,
    issued: AtomicU64,
    completed: AtomicU64,
}

impl Ring {
    fn submit(&self) -> bool {
        if self.issued.load(Ordering::Acquire) - self.completed.load(Ordering::Acquire) >= self.slots {
            return false;
        }
        self.issued.fetch_add(1, Ordering::AcqRel);
        true
    }
}

impl RetryLane for Ring {
    fn lane_id(&self) -> LaneId {
        LaneId(0)
    }
}

impl Timeline for Ring {
    fn id(&self) -> QueueId {
        self.id
    }
    fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }
    fn issued(&self) -> u64 {
        self.issued.load(Ordering::Acquire)
    }
    fn name(&self) -> &str {
        "ring"
    }
}

/// The loader's copy protocol over a fake lane: an attempt that the ring refuses waits for a completion.
struct Copies {
    ring: Arc<Ring>,
    waiting: Mutex<Vec<(Marker, Task)>>,
    attempts: AtomicUsize,
    done: AtomicUsize,
    offered: AtomicUsize,
}

fn attempt(copies: Arc<Copies>) {
    copies.attempts.fetch_add(1, Ordering::AcqRel);
    if copies.ring.submit() {
        copies.done.fetch_add(1, Ordering::AcqRel);
        return;
    }
    let again = Arc::clone(&copies);
    let retry = step(Kind::UploadCopy, 0, move || attempt(again));
    retry_or_offer(
        &*copies.ring,
        retry,
        |marker, frame| copies.waiting.lock().unwrap().push((marker, frame)),
        |_| {
            copies.offered.fetch_add(1, Ordering::AcqRel);
        },
    );
}

/// Runs the waiting retries whose marker the ring has completed, as the task pool does; returns how many ran.
fn run_ready(copies: &Copies) -> usize {
    let completed = copies.ring.completed.load(Ordering::Acquire);
    let (ready, still): (Vec<_>, Vec<_>) = mem::take(&mut *copies.waiting.lock().unwrap())
        .into_iter()
        .partition(|(marker, _)| marker.value <= completed);
    *copies.waiting.lock().unwrap() = still;
    let ran = ready.len();
    for (_, frame) in ready {
        DefaultExecutor::new().run(frame.into_box());
    }
    ran
}

fn ring(slots: u64) -> Arc<Ring> {
    Arc::new(Ring {
        id: QueueId::next(),
        slots,
        issued: 0.into(),
        completed: 0.into(),
    })
}

#[test]
fn retry_waits_for_a_completion_and_the_load_finishes() {
    let ring = ring(2);
    let copies = Arc::new(Copies {
        ring: Arc::clone(&ring),
        waiting: Mutex::default(),
        attempts: 0.into(),
        done: 0.into(),
        offered: 0.into(),
    });

    // Six copies against a ring of two: two are queued, four are refused and wait.
    for _ in 0..6 {
        attempt(Arc::clone(&copies));
    }
    assert_eq!(copies.done.load(Ordering::Acquire), 2);
    assert_eq!(copies.attempts.load(Ordering::Acquire), 6);
    assert_eq!(copies.waiting.lock().unwrap().len(), 4, "each refused copy waits once");
    assert!(
        copies
            .waiting
            .lock()
            .unwrap()
            .iter()
            .all(|(marker, _)| marker.value == 1),
        "each waits for the oldest marker in flight"
    );
    assert_eq!(run_ready(&copies), 0, "no retry without a completion");

    // The device completes markers one by one: each frees one slot, and the retries behind it may run.
    let mut finished = 0;
    while copies.done.load(Ordering::Acquire) < 6 {
        finished += 1;
        assert!(finished <= 6, "the load is finishing");
        ring.completed.fetch_add(1, Ordering::AcqRel);
        if finished == 1 {
            assert!(run_ready(&copies) > 0, "the retry runs at the first completion");
        }
        while run_ready(&copies) > 0 {}
    }
    assert_eq!(copies.done.load(Ordering::Acquire), 6);
    assert_eq!(
        copies.offered.load(Ordering::Acquire),
        0,
        "markers were in flight: nothing was offered"
    );
}

#[test]
fn a_lane_with_nothing_in_flight_hands_the_frame_back() {
    let ring = ring(2);
    let retry = step(Kind::UploadCopy, 0, || {});
    let offered = AtomicUsize::new(0);
    let waited = AtomicUsize::new(0);
    retry_or_offer(
        &*ring,
        retry,
        |_, _| {
            waited.fetch_add(1, Ordering::AcqRel);
        },
        |_| {
            offered.fetch_add(1, Ordering::AcqRel);
        },
    );
    assert_eq!(offered.load(Ordering::Acquire), 1, "offered once");
    assert_eq!(waited.load(Ordering::Acquire), 0);
}

fn piece(placement: usize, from: u64, check: impl Fn(u64) -> Check) -> Piece {
    Piece {
        file_offset: from,
        len: 4096,
        target: Target::Device { arena_offset: from },
        check: check(from),
        placement,
    }
}

#[test]
fn the_checks_of_the_p2e2_tensors_exist_before_any_piece_is_read() {
    let bytes = (1024..)
        .step_by(4)
        .find(|bytes| P2e2Geometry::new(2, 1024, *bytes).is_ok())
        .unwrap();
    let compressed = |from| Check::P2e2 {
        from,
        rows: 2,
        k: 1024,
        bytes,
    };
    let pieces = [
        piece(0, 0, |_| Check::None),
        piece(1, 0, compressed),
        piece(1, 4096, compressed),
        piece(1, 8192, compressed),
        // A tensor whose size does not fit its shape has no check: its pieces are refused when they are read.
        piece(2, 0, |from| Check::P2e2 {
            from,
            rows: 2,
            k: 1024,
            bytes: 7,
        }),
    ];
    let validations = p2e2_validations(&pieces);
    assert_eq!(validations.len(), 3);
    assert!(validations[0].is_none());
    assert!(validations[1].is_some());
    assert!(validations[2].is_none());
    assert!(p2e2_validations(&[]).is_empty());
}

#[test]
fn admitted_uploads_keep_device_and_ring_claims_only_when_retirement_is_uncertain() {
    use euhedral_memory::{LocationId, LocationKind, LocationSpec, OwnerSpec, Planner, Priority, Scope};

    for (phase, arena_bytes) in [("compact expert body", 32), ("fixed weights", 64)] {
        for unconfirmed in [false, true] {
            let planner = Planner::new([
                LocationSpec {
                    kind: LocationKind::Device { ordinal: 0 },
                    capacity: arena_bytes,
                    reserve: 0,
                },
                LocationSpec {
                    kind: LocationKind::HostPinned,
                    capacity: 8,
                    reserve: 0,
                },
            ]);
            let owner = planner.open_owner(OwnerSpec::new("upload storage", Priority(0), Scope::Plan(0)));
            let claims = UploadClaims {
                arena: planner.claim(owner, LocationId(0), arena_bytes, phase).unwrap(),
                ring: planner.claim(owner, LocationId(1), 8, phase).unwrap(),
                host: None,
            };
            let mut retained = 0;
            let (arena, claims) = retire_upload_storage(
                arena_bytes,
                Some(claims),
                if unconfirmed { 8 } else { 0 },
                &LostReads::default(),
                &AtomicU64::new(0),
                |bytes| {
                    retained += bytes;
                },
            );
            if unconfirmed {
                assert!(arena.is_none() && claims.is_none());
                assert_eq!(retained, arena_bytes);
                let held = planner.snapshot();
                assert_eq!(held.used(LocationId(0)), arena_bytes);
                assert_eq!(held.used(LocationId(1)), 8);
            } else {
                assert_eq!(arena, Some(arena_bytes));
                assert_eq!(retained, 0);
                drop(claims.unwrap());
                let released = planner.snapshot();
                assert_eq!(released.used(LocationId(0)), 0);
                assert_eq!(released.used(LocationId(1)), 0);
            }
        }
    }
}

#[test]
fn lost_reads_charge_distinct_loans_and_the_shared_host_arena_once() {
    use euhedral_memory::{LocationId, LocationKind, LocationSpec, OwnerSpec, Planner, Priority, Scope};

    for (staging, host, copy) in [
        (true, false, false),
        (false, true, false),
        (true, true, true),
        (false, false, true),
    ] {
        let planner = Planner::new([
            LocationSpec {
                kind: LocationKind::Device { ordinal: 0 },
                capacity: 32,
                reserve: 0,
            },
            LocationSpec {
                kind: LocationKind::HostPinned,
                capacity: 24,
                reserve: 0,
            },
        ]);
        let owner = planner.open_owner(OwnerSpec::new("upload", Priority(0), Scope::Plan(0)));
        let claims = UploadClaims {
            arena: planner.claim(owner, LocationId(0), 32, "weights").unwrap(),
            ring: planner.claim(owner, LocationId(1), 8, "ring").unwrap(),
            host: Some(planner.claim(owner, LocationId(1), 16, "host weights").unwrap()),
        };
        let lost = LostReads::default();
        for arena_offset in [0, 2] {
            if staging {
                lost.retain(Target::Device { arena_offset }, 2);
            }
            if host {
                lost.retain(Target::Host { arena_offset }, 0);
            }
        }
        let pinned = AtomicU64::new(0);
        let mut device = 0;
        let copy_bytes = if copy { 2 } else { 0 };
        let (arena, returned) =
            retire_upload_storage(32, Some(claims), copy_bytes, &lost, &pinned, |bytes| device += bytes);
        assert!(returned.is_none());
        assert_eq!(arena.is_none(), copy);
        let held = planner.snapshot();
        assert_eq!(device, if copy { 32 } else { 0 });
        assert_eq!(held.used(LocationId(0)), device);
        let host_bytes = if host { 16 } else { 0 };
        let retained = host_bytes + copy_bytes + if staging { 4 } else { 0 };
        assert_eq!(held.used(LocationId(1)), retained);
        assert_eq!(pinned.load(Ordering::Acquire), retained);
    }
}
