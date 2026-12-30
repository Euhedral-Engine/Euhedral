//! The weight upload: every placement of the plan read from the artifact into pinned staging and copied to its place
//! in the arena, without a thread waiting for either.
//!
//! The plan's copies are cut into pieces (at most `piece_bytes` each) in file order. The pieces are dealt to chains:
//! chain `c` of `K` handles pieces `c`, `c + K`, `c + 2K`, ... A chain has no queue and no lock; it is a handful of
//! frames that hand one another what they own:
//!
//! 1. the read: `AsyncIo::read_into` fills a pinned loan with a piece. A chain owns exactly two loans, acquired before
//!    the upload starts ([`acquire_loans`]): it reads piece `j` into one while piece `j - 1` is checked and copied
//!    from the other, and the pool allocates nothing while the chains run;
//! 2. the check, when the piece holds something the format validates (NVFP4 block scales and the global scale), in a
//!    task of the engine's pool;
//! 3. the copy, in a task of the engine's pool: `copy_upload_to_device` on the chain's own transfer lane, then a
//!    marker that the task pool finds reached;
//! 4. the completion, which hands the loan to the read of the chain's piece two ahead.
//!
//! A piece of an object the plan holds in pinned host memory has no copy: its read lands straight in the object's range
//! of the host arena ([`Target::Host`]), where kernels read it in place, and the same check runs on those bytes. The
//! chain's loan goes along unused, to the read two pieces ahead.
//!
//! Nothing here owns the end of the load. The chains share one [`Shared`]; the last frame to let go of it drops it,
//! and its `Drop` reports the outcome, wherever that frame ran. A failure sets a flag, so the chains stop starting
//! reads, and the first error is the one reported.

use std::io;
use std::mem;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use euhedral_core::frames::FrameBox;
use euhedral_gpu::Lane;
use euhedral_gpu::cuda::CudaQueue;
use euhedral_graph::{LaneId, Marker, Timeline};
use euhedral_inference_cuda::{ArenaRange, DeviceBuffer, DevicePtr, HostWeightsArena, PooledPinned};
use euhedral_inference_edrl::{WeightFormat, WeightLayout};
use euhedral_io::{IoDoneOwned, OwnedFile};
use euhedral_memory::Claim;

use crate::error::EngineError;
use crate::frames::{Kind, Task, transition};
use crate::runtime::Core;
use crate::stages::SubmitError;
use euhedral_inference_model::residency::nvfp4_layout as nvfp4;
use euhedral_inference_model::residency::p2e2::{P2e2Geometry, P2e2Validation};
use euhedral_inference_model::residency::placement::{Placement, PlacementSource, Tier};
use euhedral_inference_model::residency::planner::ResidencyPlan;
use euhedral_inference_runtime::raw_file;

/// What a piece's bytes must satisfy before they are copied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// Nothing: the bytes are payload the format cannot validate.
    None,
    /// The frozen INT8 sidecar's SHA-256 for this exact staging range.
    HeadSha256([u8; 32]),
    /// The E4M3 block scales of an NVFP4 plane (`from` bytes into the plane): none is NaN (code 0x7F or 0xFF).
    Nvfp4Scales { from: u64 },
    /// An NVFP4 trailer: for an SD4 layout the 16-entry scale table (no NaN), then the global scale, a finite
    /// non-negative little-endian FP32.
    Nvfp4Trailer { sd4: bool },
    /// A piece of a P2E2 tensor of `rows` rows of `k` codes in `bytes` bytes, starting `from` bytes into it. The
    /// tensor's check needs all its pieces (see [`P2e2Validation`]): the pieces' scans are put together as they land
    /// and the last one's verdict is the tensor's.
    P2e2 { from: u64, rows: u64, k: u64, bytes: u64 },
}

/// Where a piece's bytes go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// To `arena_offset` of the device weight arena, through a staging loan and a copy.
    Device { arena_offset: u64 },
    /// To `arena_offset` of the pinned host arena, read in place: no copy follows.
    Host { arena_offset: u64 },
}

/// The file a placement is read from: the one `file_of` names, or the first (the base) when it names none.
fn file_index(file_of: &[usize], placement: usize) -> usize {
    file_of.get(placement).copied().unwrap_or(0)
}

/// One read: `len` bytes at `file_offset` of the artifact go to `target`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub file_offset: u64,
    pub len: usize,
    pub target: Target,
    pub check: Check,
    /// The placement the bytes belong to (an index into the plan's `device`).
    pub placement: usize,
}

impl Piece {
    /// Where the piece starts in the arena it goes to, the device's or the host's.
    pub fn arena_offset(&self) -> u64 {
        match self.target {
            Target::Device { arena_offset } | Target::Host { arena_offset } => arena_offset,
        }
    }
}

/// A copy before it is cut into pieces.
struct Copy {
    file_offset: u64,
    arena_offset: u64,
    len: u64,
    check: Check,
}

/// The pieces of a plan, at most `piece_bytes` long, in file order.
pub fn pieces(plan: &ResidencyPlan, piece_bytes: u64) -> Vec<Piece> {
    pieces_of(&plan.device, piece_bytes)
}

/// The pieces of `placements`, at most `piece_bytes` long, in file order; a piece's `placement` indexes the slice.
pub fn pieces_of(placements: &[Placement], piece_bytes: u64) -> Vec<Piece> {
    let mut out = Vec::new();
    for (index, placement) in placements.iter().enumerate() {
        // An object left in the artifact file is read when it is used, not loaded.
        let base = match placement.tier {
            Tier::Device => placement.offset,
            Tier::Host { offset } => offset,
            Tier::Disk => continue,
        };
        for copy in copies(placement) {
            let mut done = 0;
            while done < copy.len {
                let len = (copy.len - done).min(piece_bytes);
                let check = match copy.check {
                    Check::Nvfp4Scales { from } => Check::Nvfp4Scales { from: from + done },
                    Check::P2e2 { from, rows, k, bytes } => Check::P2e2 {
                        from: from + done,
                        rows,
                        k,
                        bytes,
                    },
                    other => other,
                };
                out.push(Piece {
                    file_offset: copy.file_offset + done,
                    len: len as usize,
                    target: {
                        let arena_offset = base + copy.arena_offset + done;
                        match placement.tier {
                            Tier::Host { .. } => Target::Host { arena_offset },
                            _ => Target::Device { arena_offset },
                        }
                    },
                    check,
                    placement: index,
                });
                done += len;
            }
        }
    }
    out.sort_by_key(|piece| piece.file_offset);
    out
}

/// The copies that fill one placement: an object whole (an NVFP4 object in the regions its format validates), or the
/// rows of a packed projection region by region.
fn copies(placement: &Placement) -> Vec<Copy> {
    let nvfp4_shape = match (placement.format, placement.shape.as_slice()) {
        (WeightFormat::Nvfp4, [rows, k]) => Some((*rows, *k)),
        _ => None,
    };
    let sd4 = placement.layout == WeightLayout::RowSplitK128Sd4V1;
    match (&placement.source, nvfp4_shape) {
        (PlacementSource::Object, Some((rows, k))) => {
            let (Some(scales), Some(trailer), Some(row_scale)) = (
                Some(nvfp4::scale_offset(rows, k)),
                nvfp4::trailer_offset(rows, k, placement.layout),
                nvfp4::row_scale_bytes(k, placement.layout),
            ) else {
                return whole(placement);
            };
            let scales_end = scales + rows * row_scale;
            let region = |from: u64, to: u64, check: Check| Copy {
                file_offset: placement.file_offset + from,
                arena_offset: from,
                len: to - from,
                check,
            };
            let plane_check = if sd4 {
                Check::None
            } else {
                Check::Nvfp4Scales { from: 0 }
            };
            let mut copies = vec![region(0, scales, Check::None), region(scales, scales_end, plane_check)];
            if scales_end < trailer {
                copies.push(region(scales_end, trailer, Check::None));
            }
            copies.push(region(trailer, placement.bytes, Check::Nvfp4Trailer { sd4 }));
            copies
        }
        (
            PlacementSource::Rows {
                first_row, object_rows, ..
            },
            Some((rows, k)),
        ) => {
            // The halves of a packed projection are cut where the row-split layouts cut rows: a row's codes, a row's
            // scales, and the one trailer they share (`Nvfp4Format.rows`).
            let layout = placement.layout;
            let (Some(row_scale), Some(trailer_source), Some(trailer_here), Some(trailer_bytes)) = (
                nvfp4::row_scale_bytes(k, layout),
                nvfp4::trailer_offset(*object_rows, k, layout),
                nvfp4::trailer_offset(rows, k, layout),
                nvfp4::trailer_bytes(layout),
            ) else {
                return Vec::new();
            };
            let code = nvfp4::row_code_bytes(k);
            let scales_source = nvfp4::scale_offset(*object_rows, k);
            let scales_here = nvfp4::scale_offset(rows, k);
            let plane_check = if sd4 {
                Check::None
            } else {
                Check::Nvfp4Scales { from: 0 }
            };
            let base = placement.file_offset;
            vec![
                Copy {
                    file_offset: base + first_row * code,
                    arena_offset: 0,
                    len: rows * code,
                    check: Check::None,
                },
                Copy {
                    file_offset: base + scales_source + first_row * row_scale,
                    arena_offset: scales_here,
                    len: rows * row_scale,
                    check: plane_check,
                },
                Copy {
                    file_offset: base + trailer_source,
                    arena_offset: trailer_here,
                    len: trailer_bytes,
                    check: Check::Nvfp4Trailer { sd4 },
                },
            ]
        }
        _ => whole(placement),
    }
}

fn whole(placement: &Placement) -> Vec<Copy> {
    let check = match (
        placement.format,
        placement.layout,
        placement.shape.as_slice(),
        &placement.source,
    ) {
        (WeightFormat::Q3G64Fp16, WeightLayout::RowSplitP2e2V1, [rows, k], PlacementSource::Object) => Check::P2e2 {
            from: 0,
            rows: *rows,
            k: *k,
            bytes: placement.bytes,
        },
        _ => Check::None,
    };
    vec![Copy {
        file_offset: placement.file_offset,
        arena_offset: 0,
        len: placement.bytes,
        check,
    }]
}

/// Applies `check` to a piece's bytes. What needs the tensor's other pieces is left to the load's
/// [`P2e2Validation`] of the tensor: here a P2E2 piece is only read as words of a tensor of its shape.
pub fn check_piece(check: Check, bytes: &[u8]) -> Result<(), String> {
    match check {
        Check::None => Ok(()),
        Check::HeadSha256(expected) => {
            use sha2::{Digest, Sha256};
            let actual: [u8; 32] = Sha256::digest(bytes).into();
            if actual == expected {
                Ok(())
            } else {
                Err("the INT8 head bytes changed between validation and upload".into())
            }
        }
        Check::P2e2 {
            from,
            rows,
            k,
            bytes: size,
        } => P2e2Geometry::new(rows, k, size)?.scan(from, bytes).map(drop),
        Check::Nvfp4Scales { from } => match bytes.iter().position(|byte| byte & 0x7f == 0x7f) {
            Some(at) => Err(format!("NVFP4 block scale at byte {} is NaN", from + at as u64)),
            None => Ok(()),
        },
        Check::Nvfp4Trailer { sd4 } => {
            let table = if sd4 { nvfp4::TABLE as usize } else { 0 };
            if bytes.len() != table + 4 {
                return Err(format!(
                    "NVFP4 trailer of {} bytes, expected {}",
                    bytes.len(),
                    table + 4
                ));
            }
            if let Some(at) = bytes[..table].iter().position(|byte| byte & 0x7f == 0x7f) {
                return Err(format!("NVFP4 scale table entry {at} is NaN"));
            }
            let global = f32::from_le_bytes([bytes[table], bytes[table + 1], bytes[table + 2], bytes[table + 3]]);
            if !global.is_finite() || global < 0.0 {
                return Err(format!(
                    "NVFP4 global scale is not a finite non-negative number: {global}"
                ));
            }
            Ok(())
        }
    }
}

/// How the staging ring is sized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ring {
    /// Chains: each has its own transfer lane and exactly two loans, one being read into while the other is copied.
    pub depth: usize,
    /// The longest piece, a power of two: the size of a loan.
    pub piece_bytes: u64,
}

/// The granularity of the copies: no piece is shorter than one read piece of `AsyncIo` (256 KiB), and none longer
/// than 32 MiB, where a longer copy gains nothing.
const PIECE_RANGE: (u64, u64) = (256 << 10, 32 << 20);

impl Ring {
    /// Sizes the ring.
    /// - `depth` is `task_parallelism` (`host.task-parallelism`, the workers that take host work at once), at least 2
    ///   and at most `max_depth`, the transfer lanes the library can give.
    /// - The ring is two loans per chain, so a piece is `budget / (2 x depth)`, rounded down to a power of two within
    ///   [`PIECE_RANGE`]. `budget` is the pinned pool the settings resolved (`memory.pinned-buffer-pool`), at most
    ///   `pinned_budget`, the host memory the load may pin.
    pub fn sized(task_parallelism: u32, pool_bytes: u64, pinned_budget: u64, max_depth: usize) -> Ring {
        let depth = (task_parallelism as usize).clamp(2, max_depth.max(2));
        let budget = pool_bytes.min(pinned_budget);
        let piece = (budget / (2 * depth as u64)).clamp(PIECE_RANGE.0, PIECE_RANGE.1);
        Ring {
            depth,
            piece_bytes: 1 << piece.ilog2(),
        }
    }

    /// The pinned bytes of the ring: two loans per chain.
    pub fn pinned_bytes(&self) -> u64 {
        2 * self.depth as u64 * self.piece_bytes
    }
}

/// What a finished load reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadStats {
    pub pieces: usize,
    pub bytes: u64,
    /// Bytes read straight into the host arena.
    pub host_bytes: u64,
    pub elapsed: Duration,
    /// Pinned bytes the pool allocated while the chains ran; the ring is acquired before, so this is 0.
    pub pinned_growth: u64,
}

/// The end of a load: the arena (every byte of it written, on success) and how it went.
#[derive(Debug)]
pub struct LoadOutcome {
    pub arena: Option<DeviceBuffer>,
    /// The host arena, when the plan holds weights there; every byte of it is written on success.
    pub host: Option<Arc<HostWeightsArena>>,
    pub result: Result<LoadStats, EngineError>,
    pub(crate) claims: Option<UploadClaims>,
}

/// Ownership of the destination and pinned loans while an admitted compact upload is in flight.
#[derive(Debug)]
pub(crate) struct UploadClaims {
    pub arena: Claim,
    pub ring: Claim,
    pub host: Option<Claim>,
}

type Done = Box<dyn FnOnce(LoadOutcome) + Send + Sync>;

/// What the chains share. Its last owner reports the outcome when it drops.
struct Shared {
    core: Arc<Core>,
    /// The files the pieces are read from.
    files: Arc<[Arc<OwnedFile>]>,
    /// The file of each placement, an index into `files`; empty when every piece reads from the first.
    file_of: Arc<[usize]>,
    pieces: Arc<[Piece]>,
    names: Arc<[String]>,
    chains: usize,
    base: DevicePtr,
    host: Option<Arc<HostWeightsArena>>,
    failed: AtomicBool,
    error: OnceLock<EngineError>,
    abandoned: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    completed_pieces: AtomicUsize,
    unconfirmed_copy_bytes: AtomicU64,
    lost_reads: LostReads,
    claims: Option<UploadClaims>,
    uploaded: AtomicU64,
    read_in_place: AtomicU64,
    started: Instant,
    pinned_at_start: u64,
    arena: Option<DeviceBuffer>,
    done: Option<Done>,
    /// The P2E2 tensors being checked, by placement: built before the first piece is read, so that no piece waits for
    /// another to make it.
    p2e2: Box<[Option<P2e2Validation>]>,
}

impl Shared {
    fn fail(&self, error: EngineError) {
        self.failed.store(true, Ordering::Release);
        let _ = self.error.set(error);
    }

    /// Checks a piece's bytes: its own, and for a P2E2 tensor the tensor's once the piece is the last to land.
    fn verify(&self, piece: Piece, bytes: &[u8]) -> Result<(), String> {
        let Check::P2e2 {
            from,
            rows,
            k,
            bytes: size,
        } = piece.check
        else {
            return check_piece(piece.check, bytes);
        };
        let geometry = P2e2Geometry::new(rows, k, size)?;
        let scan = geometry.scan(from, bytes)?;
        let validation = self
            .p2e2
            .get(piece.placement)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("no P2E2 check was made ready for placement {}", piece.placement))?;
        validation.absorb(scan)
    }

    fn has_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    /// The file `piece` is read from.
    fn file(&self, piece: &Piece) -> &Arc<OwnedFile> {
        &self.files[file_index(&self.file_of, piece.placement)]
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        let (Some(arena), Some(done)) = (self.arena.take(), self.done.take()) else {
            return;
        };
        let completed = self.completed_pieces.load(Ordering::Acquire);
        let result = match self.error.take() {
            Some(error) => Err(error),
            None if completed != self.pieces.len() => Err(EngineError::Runtime(format!(
                "the weight load completed {completed} of {} pieces",
                self.pieces.len()
            ))),
            None => Ok(LoadStats {
                pieces: completed,
                bytes: self.uploaded.load(Ordering::Acquire),
                host_bytes: self.read_in_place.load(Ordering::Acquire),
                elapsed: self.started.elapsed(),
                pinned_growth: self.core.pool.allocated_bytes().saturating_sub(self.pinned_at_start),
            }),
        };
        let (arena, claims) = retire_upload_storage(
            arena,
            self.claims.take(),
            self.unconfirmed_copy_bytes.load(Ordering::Acquire),
            &self.lost_reads,
            &self.core.teardown.retained_upload_pinned_bytes,
            |arena| {
                self.core
                    .teardown
                    .device_bytes
                    .fetch_add(arena.bytes() as u64, Ordering::Release);
            },
        );
        done(LoadOutcome {
            arena,
            host: self.host.take(),
            claims,
            result,
        });
    }
}

/// A lost read leaves its buffer with the OS. Loans are separate allocations, whereas
/// all ranges of the host weights share one arena.
#[derive(Default)]
struct LostReads {
    staging_bytes: AtomicU64,
    host: AtomicBool,
}

impl LostReads {
    fn retain(&self, target: Target, capacity: u64) {
        match target {
            Target::Device { .. } => {
                self.staging_bytes.fetch_add(capacity, Ordering::Release);
            }
            Target::Host { .. } => self.host.store(true, Ordering::Release),
        }
    }
}

fn retire_upload_storage<T>(
    arena: T,
    claims: Option<UploadClaims>,
    copy_bytes: u64,
    lost: &LostReads,
    retained_pinned: &AtomicU64,
    retain: impl FnOnce(&T),
) -> (Option<T>, Option<UploadClaims>) {
    let unconfirmed = copy_bytes != 0;
    let staging = lost.staging_bytes.load(Ordering::Acquire) + copy_bytes;
    let host = lost.host.load(Ordering::Acquire);
    if !unconfirmed && staging == 0 && !host {
        return (Some(arena), claims);
    }
    if let Some(claims) = claims {
        let mut bytes = staging;
        if host && let Some(claim) = claims.host {
            bytes += claim.bytes();
            mem::forget(claim);
        }
        if staging != 0 {
            let mut ring = claims.ring;
            ring.shrink(ring.bytes().saturating_sub(staging));
            mem::forget(ring);
        }
        if unconfirmed {
            retain(&arena);
            mem::forget(claims.arena);
        }
        retained_pinned.fetch_add(bytes, Ordering::Release);
    }
    if unconfirmed {
        mem::forget(arena);
        (None, None)
    } else {
        (Some(arena), None)
    }
}

/// The checks of the P2E2 tensors among `pieces`, by placement, each made once before any piece is read. A tensor
/// whose shape and size do not fit has none: its pieces are refused for that when they are read.
pub(crate) fn p2e2_validations(pieces: &[Piece]) -> Box<[Option<P2e2Validation>]> {
    let placements = pieces.iter().map(|piece| piece.placement + 1).max().unwrap_or(0);
    let mut validations: Vec<Option<P2e2Validation>> = (0..placements).map(|_| None).collect();
    for piece in pieces {
        if let Check::P2e2 { rows, k, bytes, .. } = piece.check
            && validations[piece.placement].is_none()
            && let Ok(geometry) = P2e2Geometry::new(rows, k, bytes)
        {
            validations[piece.placement] = Some(P2e2Validation::new(geometry));
        }
    }
    validations.into()
}

/// Acquires the ring before the upload starts: two loans of the ring's piece size for each chain. This is the only
/// pinned allocation of the upload; once it runs, no chain asks the pool for memory. The waiting allocation is the
/// startup's.
pub(crate) fn acquire_loans(core: &Core, ring: &Ring) -> Result<Vec<PooledPinned>, EngineError> {
    (0..2 * ring.depth)
        .map(|_| core.pool.acquire(ring.piece_bytes as usize).map_err(EngineError::from))
        .collect()
}

/// Starts the upload of `pieces` into `arena` (and the pieces of the host objects into `host`) along `chains` chains
/// with their `loans` (two each, from [`acquire_loans`]). `done` runs when the last frame of the load lets go, with the arena and the outcome; it must
/// hand its work to the pool, not do it.
#[allow(
    clippy::too_many_arguments,
    reason = "the startup's state, moved from one frame to the next"
)]
pub(crate) fn start(
    core: &Arc<Core>,
    files: Arc<[Arc<OwnedFile>]>,
    file_of: Arc<[usize]>,
    names: Arc<[String]>,
    pieces: Vec<Piece>,
    chains: usize,
    arena: DeviceBuffer,
    host: Option<Arc<HostWeightsArena>>,
    loans: Vec<PooledPinned>,
    claims: Option<UploadClaims>,
    done: impl FnOnce(LoadOutcome) + Send + Sync + 'static,
) {
    start_inner(
        core, files, file_of, names, pieces, chains, arena, host, loans, claims, None, done,
    );
}

/// Starts an upload which stops issuing reads when its owner abandons the result.
#[allow(clippy::too_many_arguments, reason = "startup upload state moves between frames")]
pub(crate) fn start_cancellable(
    core: &Arc<Core>,
    files: Arc<[Arc<OwnedFile>]>,
    file_of: Arc<[usize]>,
    names: Arc<[String]>,
    pieces: Vec<Piece>,
    chains: usize,
    arena: DeviceBuffer,
    host: Option<Arc<HostWeightsArena>>,
    loans: Vec<PooledPinned>,
    claims: Option<UploadClaims>,
    abandoned: Arc<dyn Fn() -> bool + Send + Sync>,
    done: impl FnOnce(LoadOutcome) + Send + Sync + 'static,
) {
    start_inner(
        core,
        files,
        file_of,
        names,
        pieces,
        chains,
        arena,
        host,
        loans,
        claims,
        Some(abandoned),
        done,
    );
}

#[allow(clippy::too_many_arguments, reason = "startup upload state moves between frames")]
fn start_inner(
    core: &Arc<Core>,
    files: Arc<[Arc<OwnedFile>]>,
    file_of: Arc<[usize]>,
    names: Arc<[String]>,
    pieces: Vec<Piece>,
    chains: usize,
    arena: DeviceBuffer,
    host: Option<Arc<HostWeightsArena>>,
    loans: Vec<PooledPinned>,
    claims: Option<UploadClaims>,
    abandoned: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
    done: impl FnOnce(LoadOutcome) + Send + Sync + 'static,
) {
    let p2e2 = p2e2_validations(&pieces);
    let shared = Arc::new(Shared {
        core: Arc::clone(core),
        files,
        file_of,
        names,
        base: arena.ptr(),
        host,
        chains,
        failed: AtomicBool::new(false),
        error: OnceLock::new(),
        abandoned,
        completed_pieces: AtomicUsize::new(0),
        unconfirmed_copy_bytes: AtomicU64::new(0),
        lost_reads: LostReads::default(),
        claims,
        uploaded: AtomicU64::new(0),
        read_in_place: AtomicU64::new(0),
        started: Instant::now(),
        pinned_at_start: core.pool.allocated_bytes(),
        arena: Some(arena),
        done: Some(Box::new(done)),
        pieces: pieces.into(),
        p2e2,
    });
    let mut loans = loans.into_iter().map(|loan| {
        if shared.claims.is_some() {
            loan.with_startup_owner()
        } else {
            loan
        }
    });
    for chain in 0..chains {
        let (Some(first), Some(second)) = (loans.next(), loans.next()) else {
            shared.fail(EngineError::Runtime(
                "the upload was given fewer loans than it has chains".to_string(),
            ));
            break;
        };
        let handle = Arc::clone(&shared);
        // The first reads start in frames of their own, one per chain, so the chains spread over the workers.
        let frame = transition(
            Kind::UploadRead,
            chain,
            (handle, first, second),
            |_| (),
            move |(handle, first, second), ready| {
                if ready.is_some() {
                    issue(Arc::clone(&handle), chain, chain, first);
                    issue(handle, chain, chain + chains, second);
                } else {
                    handle.fail(undelivered("start", chain));
                }
            },
        );
        if !core.tasks.offer(frame) {
            shared.fail(EngineError::Runtime("the engine's task pool is closed".to_string()));
            break;
        }
    }
}

/// Starts the read of piece `index` for `chain` into `loan`, or lets the loan go back to the pool when the chain has
/// no piece left (or the load has failed).
fn issue(shared: Arc<Shared>, chain: usize, index: usize, mut loan: PooledPinned) {
    if index >= shared.pieces.len() || shared.has_failed() {
        return;
    }
    if shared.abandoned.as_ref().is_some_and(|cancelled| cancelled()) {
        shared.fail(EngineError::Runtime("the upload was abandoned".to_owned()));
        return;
    }
    let piece = shared.pieces[index];
    if let Target::Host { arena_offset } = piece.target {
        return issue_in_place(shared, chain, index, arena_offset, loan);
    }
    if let Err(error) = loan.set_len(piece.len) {
        return shared.fail(EngineError::Cuda(error));
    }
    let raw = raw_file(shared.file(&piece));
    let next = Arc::clone(&shared);
    let capacity = loan.capacity() as u64;
    let then = Box::new(move |done: IoDoneOwned<PooledPinned>| -> FrameBox {
        if done.buf.is_none() {
            next.lost_reads.retain(piece.target, capacity);
        }
        transition(
            Kind::UploadRead,
            chain,
            (next, Some(done)),
            move |(shared, done)| done.take().map(|done| checked_read(shared, piece, done)),
            move |(shared, _), read| match read.flatten() {
                Some(Ok(loan)) => read_done(shared, chain, index, loan),
                Some(Err(error)) => shared.fail(error),
                None => shared.fail(undelivered("read", index)),
            },
        )
        .into_box()
    });
    if let Err(error) = shared.core.io.read_into(raw, piece.file_offset, loan, then) {
        shared.fail(io_error(&shared, piece, error.into_error()));
    }
}

/// Starts the read of a host piece straight into its range of the host arena. The chain's `loan` is not used by it: it
/// waits in the continuation, and goes to the read two pieces ahead when this one has ended.
fn issue_in_place(shared: Arc<Shared>, chain: usize, index: usize, arena_offset: u64, loan: PooledPinned) {
    let piece = shared.pieces[index];
    let range = shared.host.as_ref().and_then(|host| {
        let offset = usize::try_from(arena_offset).ok()?;
        // SAFETY: the plan gives each host object its own 4096-aligned place, and `pieces` cuts an object's copies
        // into pieces that do not overlap, so no other range of the arena is alive over these bytes; nothing else
        // touches the arena while the load runs, and the device reads it only after the load has ended.
        unsafe { host.range(offset, piece.len) }
    });
    let Some(range) = range else {
        return shared.fail(EngineError::Runtime(format!(
            "'{}' has no place in the host arena at offset {arena_offset}",
            shared.names[piece.placement]
        )));
    };
    let raw = raw_file(shared.file(&piece));
    let next = Arc::clone(&shared);
    let then = Box::new(move |done: IoDoneOwned<ArenaRange>| -> FrameBox {
        if done.buf.is_none() {
            next.lost_reads.retain(piece.target, 0);
        }
        transition(
            Kind::UploadRead,
            chain,
            (next, loan, Some(done)),
            move |(shared, _, done)| done.take().map(|done| checked_read(shared, piece, done)),
            move |(shared, loan, _), read| match read.flatten() {
                Some(Ok(range)) => in_place_done(shared, chain, index, loan, range),
                Some(Err(error)) => shared.fail(error),
                None => shared.fail(undelivered("read in place", index)),
            },
        )
        .into_box()
    });
    if let Err(error) = shared.core.io.read_into(raw, piece.file_offset, range, then) {
        shared.fail(io_error(&shared, piece, error.into_error()));
    }
}

/// A host piece's read ended: check the bytes where they landed, when its format asks for it, and hand the loan on.
fn in_place_done(shared: Arc<Shared>, chain: usize, index: usize, loan: PooledPinned, range: ArenaRange) {
    let piece = shared.pieces[index];
    let finish = move |shared: Arc<Shared>, loan: PooledPinned| {
        shared.read_in_place.fetch_add(piece.len as u64, Ordering::AcqRel);
        shared.completed_pieces.fetch_add(1, Ordering::AcqRel);
        let next = index + 2 * shared.chains;
        issue(shared, chain, next, loan);
    };
    if piece.check == Check::None {
        return finish(shared, loan);
    }
    let tasks = Arc::clone(&shared.core.tasks);
    let frame = transition(
        Kind::UploadCheck,
        chain,
        (shared, loan, range),
        move |(shared, _, range)| shared.verify(piece, range.as_slice()),
        move |(shared, loan, range), checked| {
            drop(range);
            match checked {
                Some(Ok(())) => finish(shared, loan),
                Some(Err(reason)) => reject_piece(&shared, piece, reason),
                None => shared.fail(undelivered("verification", index)),
            }
        },
    );
    tasks.offer(frame);
}

fn short_read(shared: &Shared, piece: Piece, read: usize) -> EngineError {
    EngineError::Io {
        what: format!(
            "reading '{}' at offset {} of the artifact",
            shared.names[piece.placement], piece.file_offset
        ),
        source: io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("{read} of {} bytes arrived", piece.len),
        ),
    }
}

fn io_error(shared: &Shared, piece: Piece, source: io::Error) -> EngineError {
    EngineError::Io {
        what: format!(
            "reading {} bytes of '{}' at offset {} of the artifact",
            piece.len, shared.names[piece.placement], piece.file_offset
        ),
        source,
    }
}

fn checked_read<T>(shared: &Shared, piece: Piece, done: IoDoneOwned<T>) -> Result<T, EngineError> {
    match (done.buf, done.result) {
        (Some(buffer), Ok(read)) if read == piece.len => Ok(buffer),
        (Some(_), Ok(read)) => Err(short_read(shared, piece, read)),
        (_, Err(error)) => Err(io_error(shared, piece, error)),
        (None, Ok(_)) => Err(EngineError::Runtime(
            "the I/O ring failed while a read may still have been writing: the read buffer was abandoned".to_string(),
        )),
    }
}

fn undelivered(phase: &str, index: usize) -> EngineError {
    EngineError::Runtime(format!("the {phase} of weight piece {index} did not finish"))
}

fn reject_piece(shared: &Shared, piece: Piece, reason: String) {
    let name = shared.names[piece.placement].clone();
    shared.fail(EngineError::Payload { name, reason });
}

/// A read ended: check the piece when its format asks for it, then copy it.
fn read_done(shared: Arc<Shared>, chain: usize, index: usize, loan: PooledPinned) {
    let piece = shared.pieces[index];
    if piece.check == Check::None {
        copy(shared, chain, index, loan);
        return;
    }
    let tasks = Arc::clone(&shared.core.tasks);
    let frame = transition(
        Kind::UploadCheck,
        chain,
        (shared, loan),
        move |(shared, loan)| shared.verify(piece, &loan.buffer().as_slice()[..piece.len]),
        move |(shared, loan), checked| match checked {
            Some(Ok(())) => copy(shared, chain, index, loan),
            Some(Err(reason)) => reject_piece(&shared, piece, reason),
            None => shared.fail(undelivered("verification", index)),
        },
    );
    tasks.offer(frame);
}

/// Queues the copy of a piece on the chain's lane, and a continuation for when it has run. That continuation hands the
/// loan to the chain's next read: the one piece of the chain that follows the piece being copied by two.
fn copy(shared: Arc<Shared>, chain: usize, index: usize, loan: PooledPinned) {
    let tasks = Arc::clone(&shared.core.tasks);
    tasks.offer(copy_frame(shared, chain, index, loan));
}

fn copy_frame(shared: Arc<Shared>, chain: usize, index: usize, loan: PooledPinned) -> Task {
    let piece = shared.pieces[index];
    transition(
        Kind::UploadCopy,
        chain,
        (shared, loan, false),
        move |(shared, loan, started)| {
            if shared.has_failed() {
                return None;
            }
            let destination = shared.base.offset(piece.arena_offset());
            *started = true;
            Some(
                shared
                    .core
                    .lane_table()
                    .submit_ops(shared.core.transfer_lane(chain), false, |kernels| {
                        // SAFETY: the loan and destination stay alive through the completion's marker.
                        unsafe { kernels.copy_upload_to_device(destination, loan.buffer(), 0, piece.len) }
                    }),
            )
        },
        move |(shared, loan, started), queued| match queued {
            Some(Some(Ok(((), marker)))) => retire_upload(shared, chain, index, loan, marker),
            Some(Some(Err(SubmitError::Busy))) => {
                let lane = Arc::clone(shared.core.transfer_lane(chain));
                let tasks = Arc::clone(&shared.core.tasks);
                let retry = copy_frame(shared, chain, index, loan);
                retry_or_offer(
                    &*lane,
                    retry,
                    |marker, frame| {
                        tasks.after(marker, frame);
                    },
                    |frame| {
                        tasks.offer(frame);
                    },
                );
            }
            Some(Some(Err(error))) => {
                if matches!(&error, SubmitError::Lane(_)) {
                    quarantine_upload(&shared, loan);
                }
                shared.fail(EngineError::from(error));
            }
            Some(None) => {}
            None => {
                if started {
                    quarantine_upload(&shared, loan);
                }
                shared.fail(undelivered("submission", index));
            }
        },
    )
}

fn quarantine_upload(shared: &Shared, loan: PooledPinned) {
    shared
        .unconfirmed_copy_bytes
        .fetch_add(loan.capacity() as u64, Ordering::Release);
    mem::forget(loan);
}

fn retire_upload(shared: Arc<Shared>, chain: usize, index: usize, loan: PooledPinned, marker: Marker) {
    let tasks = Arc::clone(&shared.core.tasks);
    let done = transition(
        Kind::UploadDone,
        chain,
        (shared, loan),
        move |(shared, _)| shared.core.tasks.confirmed(marker),
        move |(shared, loan), copied| {
            if copied == Some(true) {
                let piece = shared.pieces[index];
                shared.uploaded.fetch_add(piece.len as u64, Ordering::AcqRel);
                shared.completed_pieces.fetch_add(1, Ordering::AcqRel);
                let next = index + 2 * shared.chains;
                issue(shared, chain, next, loan);
            } else {
                if copied.is_some() || !shared.core.tasks.confirmed(marker) {
                    quarantine_upload(&shared, loan);
                }
                shared.fail(undelivered("upload", index));
            }
        },
    );
    tasks.after(marker, done);
}

/// A lane the loader may wait on: its queue, and its id in the pool.
pub(crate) trait RetryLane: Timeline {
    fn lane_id(&self) -> LaneId;
}

impl RetryLane for CudaQueue {
    fn lane_id(&self) -> LaneId {
        Lane::lane(self)
    }
}

/// What a copy refused with `Busy` does: `retry` runs once the lane has completed its oldest marker still in flight,
/// which frees a slot of its ring. Nothing waits and nothing is offered meanwhile. When the lane has no marker in
/// flight there is no completion to wait for (something else holds the slot) and `retry` goes to `offer` at once, one
/// offer per call. Otherwise `wait` is given the marker of that completion with `retry`.
pub(crate) fn retry_or_offer(
    lane: &dyn RetryLane,
    retry: Task,
    wait: impl FnOnce(Marker, Task),
    offer: impl FnOnce(Task),
) {
    let oldest = lane.completed() + 1;
    if oldest > lane.issued() {
        return offer(retry);
    }
    wait(Marker::new(lane.id(), lane.lane_id(), oldest), retry);
}

#[cfg(test)]
#[allow(
    clippy::disallowed_types,
    reason = "the test thread, not a worker, holds the tasks that wait for a marker"
)]
#[path = "../../tests/unit/residency/loader.rs"]
mod tests;
