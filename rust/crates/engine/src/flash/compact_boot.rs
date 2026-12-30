//! A compact bank stays private until its body and generated device index have retired.

use std::mem;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use euhedral_gpu::{Lane, LaneEnqueue};
use euhedral_inference_cuda::{DeviceBuffer, PinnedBuffer};
use euhedral_inference_edrl::{CompactExpertIndex, FlashArtifact};
use euhedral_inference_model::residency::accounting::PlanReservation;
use euhedral_inference_model::residency::consumers::Consumer;
use euhedral_io::{OpenSpec, OwnedFile};
use euhedral_memory::Claim;

use super::compact_route::{Bank, PROOF_OFFSET};
use crate::error::EngineError;
use crate::frames::{Kind, transition};
use crate::residency::loader::{self, Check, LoadOutcome, Piece, Ring, Target, UploadClaims};
use crate::runtime::Core;
use crate::startup;

const CONTROL_BYTES: usize = 2 << 20;
const SCALE_BYTES: usize = 2 << 20;
const ROUTE_BYTES: usize = 123_136;
pub(super) const DEVICE_AUX_BYTES: u64 = (CONTROL_BYTES + SCALE_BYTES + ROUTE_BYTES + (8 << 20)) as u64;
pub(super) const PINNED_DIRECTORY_BYTES: u64 = CONTROL_BYTES as u64;

pub(super) struct Bound {
    file: Arc<OwnedFile>,
    index: CompactExpertIndex,
}

impl Bound {
    pub(super) fn body_bytes(&self) -> u64 {
        self.index.pool_bytes().iter().sum()
    }
}

type Opened = Box<dyn FnOnce(Result<Bound, EngineError>) + Send>;

pub(super) fn open(core: &Arc<Core>, path: PathBuf, source: Arc<FlashArtifact>, done: Opened) {
    let owner = Arc::clone(core);
    let opened_path = path.clone();
    let then = Box::new(move |opened| {
        transition(
            Kind::Startup,
            0,
            (owner, opened_path, source, done, Some(opened)),
            |(core, path, _, _, opened)| opened.take().map(|file| startup::size_opened(&core.guards, path, file)),
            |(core, path, source, done, _), result| {
                let (file, bytes) = match result.flatten() {
                    Some(Ok(opened)) => opened,
                    Some(Err(error)) => return done(Err(error)),
                    None => return done(Err(failed("the compact companion open was abandoned"))),
                };
                let handle = Arc::clone(&file);
                let companion = path.clone();
                startup::read_region(
                    &core,
                    &file,
                    &path,
                    0..CompactExpertIndex::INDEX_BYTES as u64,
                    "compact expert index",
                    move |index| {
                        let bound = index.and_then(|index| {
                            CompactExpertIndex::parse(&index, bytes, &source)
                                .map(|index| Bound { file: handle, index })
                                .map_err(|error| EngineError::artifact(&companion, error))
                        });
                        done(bound);
                    },
                );
            },
        )
        .into_box()
    });
    drop(core.io.open_path(&path, OpenSpec::default(), then));
}

fn failed(message: impl Into<String>) -> EngineError {
    EngineError::Runtime(message.into())
}

fn directory(index: &CompactExpertIndex, host: &mut [u8]) -> usize {
    let records = index.records();
    let mut cursor = 0;
    for (key, record) in records.iter().enumerate() {
        for bytes in [
            record.offset.to_le_bytes().as_slice(),
            record.used_bytes.to_le_bytes().as_slice(),
            (key as u32).to_le_bytes().as_slice(),
        ] {
            host[cursor..cursor + bytes.len()].copy_from_slice(bytes);
            cursor += bytes.len();
        }
    }
    for record in records {
        for length in [record.gate_up_scale_bytes, record.down_scale_bytes] {
            host[cursor..cursor + 4].copy_from_slice(&length.to_le_bytes());
            cursor += 4;
        }
    }
    let proof = PROOF_OFFSET as usize;
    host[cursor..proof].fill(0);
    cursor = proof;
    for record in records {
        host[cursor..cursor + 8].copy_from_slice(&record.offset.to_le_bytes());
        cursor += 8;
        for value in [
            record.used_bytes,
            record.gate_up_scale_bytes,
            record.down_scale_bytes,
            record.stride as u32,
        ] {
            host[cursor..cursor + 4].copy_from_slice(&value.to_le_bytes());
            cursor += 4;
        }
    }
    cursor
}

pub(super) struct UploadRing {
    pub ring: Ring,
    pub claim: Claim,
}

impl UploadRing {
    pub(super) fn admit(ring: Ring, reservation: &mut PlanReservation) -> Result<Self, EngineError> {
        let claim = reservation.claim(Consumer::HostWeights, ring.pinned_bytes())?;
        Ok(Self { ring, claim })
    }
}

type Published = Box<dyn FnOnce(Result<(Arc<Bank>, PlanReservation, UploadRing), EngineError>) + Send + Sync>;

/// Starts the existing async loader for the contiguous physical bank. Marker confirmation gates directory publication.
pub(super) fn publish(
    core: Arc<Core>,
    bound: Bound,
    mut reservation: PlanReservation,
    shared_ring: UploadRing,
    abandoned: Arc<dyn Fn() -> bool + Send + Sync>,
    done: Published,
) {
    let ring = shared_ring.ring;
    let preparation = (|| {
        let bank_claim = reservation.claim(Consumer::ExpertCache, bound.body_bytes())?;
        let scratch_claim = reservation.claim(Consumer::Scratch, DEVICE_AUX_BYTES)?;
        let upload_claim = reservation.claim(Consumer::HostWeights, PINNED_DIRECTORY_BYTES)?;
        let body = DeviceBuffer::alloc(&core.library, bound.body_bytes() as usize)?;
        let control = DeviceBuffer::alloc(&core.library, CONTROL_BYTES)?;
        let scales = DeviceBuffer::alloc(&core.library, SCALE_BYTES)?;
        let route = DeviceBuffer::alloc(&core.library, ROUTE_BYTES)?;
        let mut bytes = PinnedBuffer::alloc(&core.library, CONTROL_BYTES)?;
        let directory_bytes = directory(&bound.index, bytes.as_mut_slice());
        let loans = loader::acquire_loans(&core, &ring)?;
        Ok::<_, EngineError>((
            body,
            control,
            scales,
            route,
            [bank_claim, scratch_claim, upload_claim],
            bytes,
            directory_bytes,
            loans,
        ))
    })();
    let (body, control, scales, route, [bank_claim, scratch_claim, upload_claim], bytes, directory_bytes, loans) =
        match preparation {
            Ok(ready) => ready,
            Err(error) => return done(Err(error)),
        };
    let start = CompactExpertIndex::INDEX_BYTES as u64;
    let pool_bytes = bound.index.pool_bytes();
    let mut offset = 0;
    let mut pieces = Vec::new();
    while offset < bound.body_bytes() {
        let len = ring.piece_bytes.min(bound.body_bytes() - offset);
        pieces.push(Piece {
            file_offset: start + offset,
            len: len as usize,
            target: Target::Device { arena_offset: offset },
            check: Check::None,
            placement: 0,
        });
        offset += len;
    }

    let owner = Arc::clone(&core);
    let cancel = Arc::clone(&abandoned);
    loader::start_cancellable(
        &core,
        Arc::from([bound.file]),
        Arc::from([]),
        Arc::from(["compact expert body".to_owned()]),
        pieces,
        ring.depth,
        body,
        None,
        loans,
        Some(UploadClaims {
            arena: bank_claim,
            ring: shared_ring.claim,
        }),
        cancel,
        move |outcome: LoadOutcome| {
            let tasks = Arc::clone(&owner.tasks);
            tasks.offer(transition(
                Kind::Startup,
                0,
                (
                    owner,
                    outcome,
                    control,
                    scales,
                    route,
                    scratch_claim,
                    upload_claim,
                    bytes,
                    reservation,
                    done,
                ),
                |_| (),
                move |(
                    core,
                    outcome,
                    control,
                    scales,
                    route,
                    scratch_claim,
                    upload_claim,
                    bytes,
                    reservation,
                    done,
                ),
                      ready| {
                    let stats = match outcome.result {
                        Ok(stats) => stats,
                        Err(error) => return done(Err(error)),
                    };
                    let (
                        Some(body),
                        Some(UploadClaims {
                            arena: bank_claim,
                            ring: ring_claim,
                        }),
                    ) = (outcome.arena, outcome.claims)
                    else {
                        return done(Err(failed("compact expert upload did not retire")));
                    };
                    let shared_ring = UploadRing {
                        ring,
                        claim: ring_claim,
                    };
                    if ready.is_none() || abandoned() {
                        return done(Err(failed("compact publication was abandoned")));
                    }
                    let submitted = core.owner_lane().submit_marked(|queue| {
                        // SAFETY: the pending directory owns both buffers until the marker is confirmed.
                        Ok(unsafe { queue.copy_to_device(control.addr(), bytes.as_ptr(), directory_bytes) })
                    });
                    let (copied, marker) = match submitted {
                        Ok(marked) => marked,
                        Err(error) => {
                            core.teardown
                                .device_bytes
                                .fetch_add(CONTROL_BYTES as u64, Ordering::Release);
                            core.teardown
                                .retained_upload_pinned_bytes
                                .fetch_add(CONTROL_BYTES as u64, Ordering::Release);
                            mem::forget((control, bytes, scratch_claim, upload_claim));
                            return done(Err(failed(format!("compact directory marker failed: {error}"))));
                        }
                    };
                    let tasks = Arc::clone(&core.tasks);
                    let confirmation = Arc::clone(&tasks);
                    tasks.after(
                        marker,
                        transition(
                            Kind::Startup,
                            0,
                            (
                                core,
                                body,
                                control,
                                scales,
                                route,
                                bank_claim,
                                scratch_claim,
                                upload_claim,
                                shared_ring,
                                bytes,
                                reservation,
                                done,
                            ),
                            move |_| confirmation.confirmed(marker),
                            move |(
                                core,
                                body,
                                control,
                                scales,
                                route,
                                bank_claim,
                                scratch_claim,
                                upload_claim,
                                shared_ring,
                                bytes,
                                reservation,
                                done,
                            ),
                                  confirmed| {
                                if confirmed != Some(true) {
                                    core.teardown
                                        .device_bytes
                                        .fetch_add(CONTROL_BYTES as u64, Ordering::Release);
                                    core.teardown
                                        .retained_upload_pinned_bytes
                                        .fetch_add(CONTROL_BYTES as u64, Ordering::Release);
                                    mem::forget((control, bytes, scratch_claim, upload_claim));
                                    return done(Err(failed("compact directory retirement was uncertain")));
                                }
                                drop((bytes, upload_claim));
                                if let Err(error) = copied {
                                    return done(Err(failed(format!("compact directory copy failed: {error}"))));
                                }
                                if abandoned() {
                                    return done(Err(failed("compact publication was abandoned after copy")));
                                }
                                let bank =
                                    Bank::bind(body, pool_bytes, control, scales, route, bank_claim, scratch_claim);
                                log::info!(
                                    "compact bank uploaded {} bytes in {:.2} s and published its directory",
                                    stats.bytes,
                                    stats.elapsed.as_secs_f64(),
                                );
                                done(Ok((Arc::new(bank), reservation, shared_ring)));
                            },
                        ),
                    );
                },
            ));
        },
    );
}
