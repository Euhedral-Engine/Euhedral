//! Startup population has one bounded callback window and no waiting thread.

use std::convert::Infallible;
use std::fmt::Display;
use std::mem::forget;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use euhedral_graph::Marker;
use euhedral_inference_cuda::{DeviceBuffer, PinnedBuffer};
use euhedral_inference_runtime::Handoff;

use super::{BankView, RECORDS, StaticBankPlan, StaticSlotMap, UPLOAD_BYTES, map_lease};
use crate::frames::{Kind, transition};
use crate::residency::expert_cache::{ExpertCache, ExpertLease, Outcome};
use crate::residency::experts::ExpertLayout;
use crate::runtime::Core;

#[derive(Debug)]
pub(crate) struct PublishedBank {
    pub table: DeviceBuffer,
    leases: Vec<ExpertLease>,
    arena: u64,
    pub plan: StaticBankPlan,
}

impl PublishedBank {
    pub(crate) fn view(&self) -> BankView {
        let table = self.table.ptr();
        BankView {
            table,
            arena: self.arena,
        }
    }

    /// The caller has drained every graph that can read this generation.
    pub(crate) fn release_leases(self, last_reader: Option<Marker>) -> DeviceBuffer {
        if let Some(marker) = last_reader {
            let mut leases = self.leases;
            for lease in &mut leases {
                lease.fence_after(marker);
            }
            drop(leases);
        } else {
            drop(self.leases);
        }
        self.table
    }
}

#[derive(Debug)]
pub(crate) struct FailedPopulation {
    pub error: String,
    /// A failed confirmation prevents freeing the model's cache and allocations.
    pub uncertain: bool,
}

type Done = Box<dyn FnOnce(Result<PublishedBank, FailedPopulation>) + Send>;

pub(crate) struct Start {
    pub core: Arc<Core>,
    pub cache: Arc<ExpertCache>,
    pub layout: Arc<ExpertLayout>,
    pub plan: StaticBankPlan,
    pub arena: u64,
    pub arena_bytes: u64,
    pub table: DeviceBuffer,
    pub staging: PinnedBuffer,
    pub cancel: Arc<AtomicBool>,
    pub abandoned: Arc<dyn Fn() -> bool + Send + Sync>,
}

struct Population {
    start: Start,
    map: StaticSlotMap,
    held: Vec<ExpertLease>,
    next: usize,
    done: Done,
}

impl Start {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Acquire) || (self.abandoned)()
    }
}

struct Arrival {
    lease: Option<ExpertLease>,
    error: Option<String>,
    uncertain: bool,
}

struct Window {
    cache: Arc<ExpertCache>,
    cancel: Arc<AtomicBool>,
    abandoned: Arc<dyn Fn() -> bool + Send + Sync>,
    owner: Handoff<Population>,
    arrivals: Vec<Handoff<Arrival>>,
    remaining: AtomicUsize,
}

pub(crate) fn populate(start: Start, done: Done) {
    match StaticSlotMap::new(start.arena, start.arena_bytes) {
        Ok(map) => advance(Population {
            start,
            map,
            held: Vec::with_capacity(RECORDS),
            next: 0,
            done,
        }),
        Err(error) => done(Err(FailedPopulation {
            error: error.to_string(),
            uncertain: false,
        })),
    }
}

fn advance(state: Population) {
    if state.start.cancelled() {
        fail(state, "expert bank population cancelled".into(), false);
        return;
    }
    if state.next == RECORDS {
        publish(state);
        return;
    }
    let low = state.next;
    let count = state.start.plan.window().min(RECORDS - low);
    let ids: Vec<_> = (low..low + count)
        .filter_map(|key| state.start.plan.expert(key))
        .collect();
    if ids.len() != count {
        fail(state, "invalid static layer-to-bank map".into(), false);
        return;
    }
    let core = Arc::clone(&state.start.core);
    let cache = Arc::clone(&state.start.cache);
    let cancel = Arc::clone(&state.start.cancel);
    let window = Arc::new(Window {
        cache: Arc::clone(&cache),
        cancel: Arc::clone(&cancel),
        abandoned: Arc::clone(&state.start.abandoned),
        owner: Handoff::empty(),
        arrivals: (0..count).map(|_| Handoff::empty()).collect(),
        remaining: AtomicUsize::new(count),
    });
    window.owner.send(state);

    for (index, id) in ids.into_iter().enumerate() {
        let delivery = Arc::clone(&window);
        let worker = Arc::clone(&core);
        let result = cache.fetch(
            id,
            true,
            Arc::clone(&cancel),
            Box::new(move |outcome| receive(&worker, delivery, index, outcome)),
        );
        if let Err(error) = result {
            window.arrive(
                &core,
                index,
                Arrival {
                    lease: None,
                    error: Some(error.to_string()),
                    uncertain: false,
                },
            );
        }
    }
}

fn receive(core: &Arc<Core>, window: Arc<Window>, index: usize, outcome: Outcome) {
    let lease = match outcome {
        Outcome::Leased(lease) => lease,
        other => {
            window.arrive(
                core,
                index,
                Arrival {
                    lease: None,
                    error: Some(format!("static expert fetch failed: {other:?}")),
                    uncertain: false,
                },
            );
            return;
        }
    };
    let Some(marker) = lease.ready() else {
        window.arrive(
            core,
            index,
            Arrival {
                lease: Some(lease),
                error: None,
                uncertain: false,
            },
        );
        return;
    };
    let tasks = Arc::clone(&core.tasks);
    let confirm = Arc::clone(&tasks);
    let core = Arc::clone(core);
    tasks.after(
        marker,
        transition(
            Kind::Startup,
            0,
            lease,
            move |_| confirm.confirmed(marker),
            move |lease, confirmed| {
                let uncertain = confirmed != Some(true);
                window.arrive(
                    &core,
                    index,
                    Arrival {
                        lease: Some(lease),
                        error: uncertain.then(|| "static expert copy could not be confirmed".into()),
                        uncertain,
                    },
                );
            },
        ),
    );
}

impl Window {
    fn arrive(self: &Arc<Self>, core: &Arc<Core>, index: usize, arrival: Arrival) {
        if (arrival.error.is_some() || (self.abandoned)()) && !self.cancel.load(Ordering::Acquire) {
            self.cache.cancel(&self.cancel);
        }
        self.arrivals[index].send(arrival);
        if self.remaining.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        let Some(mut state) = self.owner.take() else { return };
        let mut failures = None;
        let mut uncertain = false;
        for (index, cell) in self.arrivals.iter().enumerate() {
            let Some(arrival) = cell.take() else {
                failures.get_or_insert_with(|| "static expert callback did not settle".into());
                uncertain = true;
                continue;
            };
            uncertain |= arrival.uncertain;
            if let Some(error) = arrival.error {
                failures.get_or_insert(error);
            }
            if let Some(lease) = arrival.lease {
                if let Err(error) = map_lease(
                    &mut state.map,
                    &state.start.plan,
                    &state.start.layout,
                    state.next + index,
                    &lease,
                ) {
                    failures.get_or_insert_with(|| error.to_string());
                }
                state.held.push(lease);
            }
        }
        if let Some(error) = failures {
            fail(state, error, uncertain);
            return;
        }
        state.next += self.arrivals.len();
        core.tasks.offer(transition(
            Kind::Startup,
            0,
            state,
            |_| (),
            |state, ran| {
                if ran.is_some() {
                    advance(state);
                } else {
                    fail(state, "static bank startup frame was refused".into(), false);
                }
            },
        ));
    }
}

fn publish(mut state: Population) {
    if state.held.len() != RECORDS {
        fail(state, "static bank holds an incomplete lease set".into(), false);
        return;
    }
    if let Err(error) = state.map.encode(state.start.staging.as_mut_slice()) {
        fail(state, error.to_string(), false);
        return;
    }
    let core = &state.start.core;
    let mut entered = false;
    let queued = core.lane_table().submit_ops(core.owner_lane(), false, |lane| {
        entered = true;
        // SAFETY: state owns the pinned table image and its device allocation until the publication marker retires.
        let copied =
            unsafe { lane.copy_upload_to_device(state.start.table.ptr(), &state.start.staging, 0, UPLOAD_BYTES) };
        Ok::<_, Infallible>(copied)
    });
    let (copied, marker) = match queued {
        Ok(queued) => queued,
        Err(error) => {
            fail(state, error.to_string(), entered);
            return;
        }
    };
    let tasks = Arc::clone(&core.tasks);
    let confirm = Arc::clone(&tasks);
    tasks.after(
        marker,
        transition(
            Kind::Startup,
            0,
            (state, copied),
            move |_| confirm.confirmed(marker),
            move |(state, copied), confirmed| match publication_result(confirmed, copied, state.start.cancelled()) {
                Ok(()) => (state.done)(Ok(PublishedBank {
                    table: state.start.table,
                    leases: state.held,
                    arena: state.start.arena,
                    plan: state.start.plan,
                })),
                Err(failure) => fail(state, failure.error, failure.uncertain),
            },
        ),
    );
}

fn publication_result(
    confirmed: Option<bool>,
    copied: Result<(), impl Display>,
    cancelled: bool,
) -> Result<(), FailedPopulation> {
    if confirmed != Some(true) {
        return Err(FailedPopulation {
            error: "static table publication could not be confirmed".into(),
            uncertain: true,
        });
    }
    copied.map_err(|error| FailedPopulation {
        error: error.to_string(),
        uncertain: false,
    })?;
    if cancelled {
        return Err(FailedPopulation {
            error: "static table publication was cancelled".into(),
            uncertain: false,
        });
    }
    Ok(())
}

fn fail(state: Population, error: String, uncertain: bool) {
    state.start.cache.cancel(&state.start.cancel);
    let Population { start, held, done, .. } = state;
    if uncertain {
        forget((start, held));
    } else {
        drop((start, held));
    }
    done(Err(FailedPopulation { error, uncertain }));
}

#[cfg(test)]
#[path = "../../../tests/unit/flash/static_publication.rs"]
mod tests;
