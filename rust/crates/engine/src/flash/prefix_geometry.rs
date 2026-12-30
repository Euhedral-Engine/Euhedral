use std::mem::size_of;
#[cfg(feature = "test-oracles")]
use std::sync::atomic::AtomicU32;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use euhedral_inference_cuda::launch::qsa_ops::BLOCK_TOKENS;
use euhedral_inference_cuda::{CudaLibrary, DeviceBuffer, DevicePtr, KernelOps};
use euhedral_inference_model::flash::buffers::ALIGNMENT;
use euhedral_inference_model::flash::qsa_state::{QsaBuffers, TAIL_SLOTS};
use euhedral_inference_model::flash::seq_state::{LayerSizes, LayerState, SequenceLayout, SequenceSpec, SequenceState};
use euhedral_inference_model::residency::accounting::PlanReservation;
use euhedral_inference_model::residency::consumers::Consumer;
use euhedral_inference_model::residency::layout::{PAGE_TOKENS, head_row_bytes};
use euhedral_inference_model::residency::planner::LocationBytes;
use euhedral_inference_settings::KvFormat;
use euhedral_memory::Claim;

use super::FlashError;
use crate::error::EngineError;
use crate::prefix::PrefixCacheStats;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Region {
    Ple,
    GdnHistory(usize),
    GdnRecurrent(usize),
    QsaBlocks(usize),
    QsaTail(usize),
    Key(usize, usize),
    Value(usize, usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    pub region: Region,
    pub bytes: u64,
    pub offset: u64,
}

/// The packed representation of one complete unscored prefill quantum.
#[derive(Debug)]
pub(super) struct Geometry {
    pub rows: u32,
    pub spans: Vec<Span>,
    device_bytes: u64,
    pub context_words: usize,
}

impl Geometry {
    pub(super) fn new(
        spec: &SequenceSpec,
        rows: u32,
        kv_width: u64,
        kv_format: KvFormat,
        context_words: usize,
    ) -> Result<Self, &'static str> {
        if rows == 0 || rows >= spec.max_tokens || kv_width == 0 || !kv_width.is_multiple_of(256) {
            return Err("the prefix needs a resident unscored chunk and room for its suffix");
        }
        let mut geometry = Self {
            rows,
            spans: Vec::new(),
            device_bytes: 0,
            context_words,
        };
        geometry.add(Region::Ple, spec.ple_history_bytes)?;

        let mut attention_layers = 0;
        for (layer, sizes) in spec.layers.iter().enumerate() {
            match *sizes {
                LayerSizes::GatedDeltaNet {
                    history_bytes,
                    recurrent_bytes,
                } => {
                    geometry.add(Region::GdnHistory(layer), history_bytes)?;
                    geometry.add(Region::GdnRecurrent(layer), recurrent_bytes)?;
                }
                LayerSizes::Attention => {
                    let key_bytes = QsaBuffers::TAIL_BYTES / u64::from(TAIL_SLOTS);
                    geometry.add(Region::QsaBlocks(layer), u64::from(rows / BLOCK_TOKENS) * key_bytes)?;
                    geometry.add(Region::QsaTail(layer), u64::from(rows % BLOCK_TOKENS) * key_bytes)?;
                    attention_layers += 1;
                }
            }
        }
        let row_bytes = (kv_width / 256)
            .checked_mul(head_row_bytes(kv_format))
            .ok_or("checkpoint KV row size overflow")?;
        for layer in 0..attention_layers {
            let mut remaining = u64::from(rows);
            for page in 0.. {
                let in_page = remaining.min(PAGE_TOKENS);
                let bytes = in_page.checked_mul(row_bytes).ok_or("checkpoint KV size overflow")?;
                geometry.add(Region::Key(layer, page), bytes)?;
                geometry.add(Region::Value(layer, page), bytes)?;
                remaining -= in_page;
                if remaining == 0 {
                    break;
                }
            }
        }
        Ok(geometry)
    }

    fn add(&mut self, region: Region, bytes: u64) -> Result<(), &'static str> {
        if bytes != 0 {
            let padded = bytes
                .checked_next_multiple_of(ALIGNMENT)
                .ok_or("checkpoint alignment overflow")?;
            let offset = self.device_bytes;
            self.device_bytes = offset.checked_add(padded).ok_or("checkpoint size overflow")?;
            self.spans.push(Span { region, bytes, offset });
        }
        Ok(())
    }

    /// Copies the resident state in one direction on the owner's lane. The caller holds both sides through retirement.
    pub(super) fn queue(
        &self,
        state: &SequenceState,
        tail_slot: u32,
        packed: DevicePtr,
        restore: bool,
        lane: &mut dyn KernelOps,
    ) -> Result<(), String> {
        self.transfer(
            |span| {
                span.address(state.layout(), tail_slot, state.kv_plane_bytes(), |layer, page| {
                    state.resident_kv_page(layer, page)
                })
            },
            packed,
            restore,
            |destination, source, bytes| {
                lane.copy_device_to_device(destination, source, bytes)
                    .map_err(|error| error.to_string())
            },
        )
    }

    fn transfer(
        &self,
        mut address: impl FnMut(&Span) -> Option<DevicePtr>,
        packed: DevicePtr,
        restore: bool,
        mut copy: impl FnMut(DevicePtr, DevicePtr, u64) -> Result<(), String>,
    ) -> Result<(), String> {
        for span in &self.spans {
            let live = address(span).ok_or_else(|| format!("missing Flash checkpoint region {:?}", span.region))?;
            let packed = packed.offset(span.offset);
            let (destination, source) = if restore { (live, packed) } else { (packed, live) };
            copy(destination, source, span.bytes)?;
        }
        Ok(())
    }

    pub(super) fn charges(&self) -> Result<LocationBytes, &'static str> {
        let token_bytes = (self.rows as usize).checked_mul(size_of::<u32>());
        let context_bytes = self.context_words.checked_mul(size_of::<i32>());
        let span_bytes = self.spans.capacity().checked_mul(size_of::<Span>());
        let host = token_bytes
            .zip(context_bytes)
            .and_then(|(tokens, context)| tokens.checked_add(context))
            .zip(span_bytes)
            .and_then(|(key, spans)| key.checked_add(spans))
            .and_then(|total| total.checked_add(size_of::<Slot>()))
            .and_then(|total| total.checked_add(size_of::<Counters>() + 2 * size_of::<usize>()))
            .ok_or("checkpoint metadata size overflow")?;
        Ok(LocationBytes {
            host: host as u64,
            device: self.device_bytes,
        })
    }
}

impl Span {
    fn address(
        &self,
        layout: &SequenceLayout,
        tail_slot: u32,
        plane_bytes: u64,
        page_of: impl Fn(usize, usize) -> Option<DevicePtr>,
    ) -> Option<DevicePtr> {
        let address = match self.region {
            Region::Ple => layout.ple_history(),
            Region::GdnHistory(layer) => {
                let LayerState::Gdn(gdn) = layout.layer(layer)? else {
                    return None;
                };
                gdn.conv_history
            }
            Region::GdnRecurrent(layer) => {
                let LayerState::Gdn(gdn) = layout.layer(layer)? else {
                    return None;
                };
                gdn.recurrent
            }
            Region::QsaBlocks(layer) => {
                let LayerState::Attention(qsa) = layout.layer(layer)? else {
                    return None;
                };
                qsa.buffers().block_keys
            }
            Region::QsaTail(layer) => {
                let LayerState::Attention(qsa) = layout.layer(layer)? else {
                    return None;
                };
                qsa.buffers()
                    .tails
                    .offset(u64::from(tail_slot) * QsaBuffers::TAIL_BYTES)
            }
            Region::Key(layer, page) => page_of(layer, page)?,
            Region::Value(layer, page) => page_of(layer, page)?.offset(plane_bytes),
        };
        (!address.is_null()).then_some(address)
    }
}

/// Holds the reservation before the server asks the sequence to allocate its slot.
pub(super) struct Admitted {
    geometry: Geometry,
    claims: [Claim; 2],
}

impl Admitted {
    pub(super) fn claim(
        geometry: Option<Geometry>,
        reservation: &mut PlanReservation,
    ) -> Result<Option<Self>, EngineError> {
        let Some(geometry) = geometry else { return Ok(None) };
        let bytes = geometry.charges().map_err(|error| EngineError::Runtime(error.into()))?;
        let claims = [
            reservation.claim(Consumer::Scratch, bytes.device)?,
            reservation.claim(Consumer::HostWeights, bytes.host)?,
        ];
        Ok(Some(Self { geometry, claims }))
    }

    pub(super) fn allocate(self, library: &Arc<CudaLibrary>) -> Result<Slot, FlashError> {
        let geometry = self.geometry;
        let shape = "Flash prefix checkpoint";
        let capacity = usize::try_from(geometry.device_bytes)
            .map_err(|_| FlashError::refused(shape, "device capacity exceeds addressable memory"))?;
        let allocation =
            DeviceBuffer::alloc(library, capacity).map_err(|error| FlashError::refused(shape, error.to_string()))?;
        let context = vec![0; geometry.context_words].into_boxed_slice();
        let tokens = vec![0; geometry.rows as usize].into_boxed_slice();
        let counters = Arc::new(Counters {
            capacity: geometry.device_bytes,
            ..Counters::default()
        });
        Ok(Slot {
            allocation,
            geometry,
            context,
            key: Key::new(tokens),
            counters,
            _claims: self.claims,
        })
    }
}

/// One packed checkpoint and its fixed-size host metadata.
pub(super) struct Slot {
    allocation: DeviceBuffer,
    pub(super) geometry: Geometry,
    pub(super) context: Box<[i32]>,
    pub(super) key: Key,
    pub(super) counters: Arc<Counters>,
    _claims: [Claim; 2],
}

impl Slot {
    pub(super) fn bytes(&self) -> u64 {
        self.geometry.device_bytes
    }

    pub(super) fn queue(
        &self,
        state: &SequenceState,
        tail_slot: u32,
        restore: bool,
        lane: &mut dyn KernelOps,
    ) -> Result<(), String> {
        self.geometry
            .queue(state, tail_slot, self.allocation.ptr(), restore, lane)
    }
}

/// The exact processed tokens of the last confirmed capture and the server lifetime that may read it.
pub(super) struct Key {
    tokens: Box<[u32]>,
    owner: Option<Weak<()>>,
}

impl Key {
    pub(super) fn new(tokens: Box<[u32]>) -> Self {
        Self { tokens, owner: None }
    }

    pub(super) fn matches(&self, scope: &Arc<()>, prompt: &[u32]) -> bool {
        self.owner
            .as_ref()
            .is_some_and(|owner| owner.ptr_eq(&Arc::downgrade(scope)))
            && *self.tokens == *prompt
    }

    /// Reserves the slot for a replacement and invalidates its previous contents before writing device bytes.
    pub(super) fn replace(&mut self, prompt: &[u32]) -> bool {
        self.tokens.copy_from_slice(prompt);
        self.owner.take().is_some()
    }

    pub(super) fn publish(&mut self, scope: &Arc<()>) {
        self.owner = Some(Arc::downgrade(scope));
    }
}

/// Scrape-time samples of one owner-managed checkpoint.
#[derive(Debug, Default)]
pub(super) struct Counters {
    capacity: u64,
    pub(super) live: AtomicBool,
    pub(super) lookups: AtomicU64,
    pub(super) hits: AtomicU64,
    pub(super) captures: AtomicU64,
    pub(super) skipped: AtomicU64,
    pub(super) failed: AtomicU64,
    pub(super) evictions: AtomicU64,
    pub(super) restored_tokens: AtomicU64,
    pub(super) capture_nanos: AtomicU64,
    pub(super) restore_nanos: AtomicU64,
    #[cfg(feature = "test-oracles")]
    pub(super) captured_tail: AtomicU32,
    #[cfg(feature = "test-oracles")]
    pub(super) restored_tail: AtomicU32,
}

impl Counters {
    pub(super) fn snapshot(&self) -> PrefixCacheStats {
        let reads = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        let live = self.live.load(Ordering::Relaxed);
        let hits = reads(&self.hits);
        PrefixCacheStats {
            lookups: reads(&self.lookups),
            hits,
            restored_tokens: reads(&self.restored_tokens),
            captures: reads(&self.captures),
            skipped: reads(&self.skipped),
            failed: reads(&self.failed),
            evictions: reads(&self.evictions),
            restores: hits,
            capture_nanos: reads(&self.capture_nanos),
            restore_nanos: reads(&self.restore_nanos),
            nodes: u64::from(live),
            used_bytes: if live { self.capacity } else { 0 },
            capacity_bytes: self.capacity,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/flash/prefix_geometry.rs"]
mod tests;
