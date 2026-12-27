//! Admission and immutable slot maps shared by calibrated device decode and grouped prompt projections.

use std::mem::size_of;

use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_edrl::{ComponentGroup, ExpertBank, FlashConfig, TensorDataType, WeightFormat, WeightLayout};
use euhedral_inference_model::residency::budget::HostBudget;
use euhedral_inference_model::residency::flash::{FlashMode, FlashPlan};
use euhedral_inference_settings::{KvFormat, Qwen4ExpertRouting};

use super::FlashError;
use super::replay::Layers;
use crate::residency::expert_cache::ExpertLease;
use crate::residency::experts::{ExpertId, ExpertLayout};

const OP: &str = "Qwen4 static expert bank";
pub const LAYERS: usize = 40;
pub const EXPERTS: usize = 256;
pub const RECORDS: usize = LAYERS * EXPERTS;
pub const RECORD_BYTES: u64 = 1_773_568;
pub const ADDRESS_BYTES: usize = RECORDS * size_of::<u64>();
pub const INVERSE_BYTES: usize = RECORDS * size_of::<u32>();
pub const STATUS_BYTES: usize = LAYERS * size_of::<u32>();
const ALIGNMENT: usize = 256;
pub const UPLOAD_BYTES: usize = ADDRESS_BYTES + INVERSE_BYTES;
const GRAPH_HOST_RESERVE: u64 = 1 << 20;
pub const MAX_LOAD_WINDOW: usize = 32;

#[derive(Clone, Copy, Debug)]
pub(crate) struct BankView {
    pub table: DevicePtr,
    pub arena: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticBankCharge {
    pub device: u64,
    pub pinned: u64,
    pub host: u64,
}

impl StaticBankCharge {
    fn for_window(window: usize) -> Self {
        let device = (UPLOAD_BYTES + STATUS_BYTES).next_multiple_of(ALIGNMENT) as u64;
        let pinned = UPLOAD_BYTES as u64;
        let host = (RECORDS * (size_of::<Option<ExpertLease>>() + size_of::<u64>() + size_of::<u32>())
            + window * (size_of::<ExpertLease>() + size_of::<ExpertId>()) * 2) as u64
            + GRAPH_HOST_RESERVE;
        Self { device, pinned, host }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostReason {
    Requested,
    GraphUnavailable,
    UnsupportedGeometry,
    PartialBank,
    Budget,
}

#[derive(Debug, PartialEq, Eq)]
pub enum StaticChoice {
    Host(HostReason),
    Device(StaticBankPlan),
}

/// A validated logical-layer map with enough capacity for a static snapshot.
#[derive(Debug, PartialEq, Eq)]
pub struct StaticBankPlan {
    banks: [u32; LAYERS],
    window: usize,
    charge: StaticBankCharge,
    pub(super) replay: Layers,
}

impl StaticBankPlan {
    pub fn charge(&self) -> StaticBankCharge {
        self.charge
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn choose(
        requested: Qwen4ExpertRouting,
        graph_available: bool,
        config: &FlashConfig,
        banks: &[ExpertBank],
        target: &FlashPlan,
        host: &HostBudget,
        window: usize,
    ) -> StaticChoice {
        if requested == Qwen4ExpertRouting::Host {
            return StaticChoice::Host(HostReason::Requested);
        }
        if !graph_available {
            return StaticChoice::Host(HostReason::GraphUnavailable);
        }
        let Some(storage) = &config.qwen4_moe else {
            return StaticChoice::Host(HostReason::UnsupportedGeometry);
        };
        if target.mode != FlashMode::TEXT
            || target.kv_format != KvFormat::Fp8
            || config.text.hidden_size != 2048
            || config.text.num_layers as usize != LAYERS
            || config.moe.num_experts as usize != EXPERTS
            || config.moe.experts_per_token != 8
            || config.moe.intermediate_size != 512
            || storage.activation_scale_bits.len() != LAYERS
            || storage
                .activation_scale_bits
                .iter()
                .flatten()
                .any(|bits| !(0x0580_0000..=0x7e80_0000).contains(bits))
        {
            return StaticChoice::Host(HostReason::UnsupportedGeometry);
        }
        if target.expert_cache.slot_count != RECORDS
            || target.expert_cache.total_experts != RECORDS as u64
            || target.expert_cache.slot_bytes != RECORD_BYTES
        {
            return StaticChoice::Host(HostReason::PartialBank);
        }
        let Some(banks) = checked_banks(banks) else {
            return StaticChoice::Host(HostReason::UnsupportedGeometry);
        };
        let window = window.clamp(1, MAX_LOAD_WINDOW);
        let charge = StaticBankCharge::for_window(window);
        if target.device.slack < charge.device
            || host.pinnable_bytes.saturating_sub(target.host.pinned()) < charge.pinned
            || host.resident_bytes.saturating_sub(target.host.resident()) < charge.pinned + charge.host
        {
            return StaticChoice::Host(HostReason::Budget);
        }
        StaticChoice::Device(Self {
            banks,
            window,
            charge,
            replay: Layers::default(),
        })
    }

    /// The host claim already includes the static graph. Add its recordings only after placing prefill.
    pub(super) fn admit_replay(&mut self, layers: Layers) -> u64 {
        self.replay = layers;
        let bytes = layers.host_bytes();
        self.charge.host += bytes;
        bytes
    }

    pub fn expert(&self, key: usize) -> Option<ExpertId> {
        Some(ExpertId {
            bank: *self.banks.get(key / EXPERTS)?,
            expert: (key % EXPERTS) as u32,
        })
    }
}

fn checked_banks(banks: &[ExpertBank]) -> Option<[u32; LAYERS]> {
    if banks.len() != LAYERS {
        return None;
    }
    let mut map = [u32::MAX; LAYERS];
    for (index, bank) in banks.iter().enumerate() {
        let layer = usize::try_from(bank.layer()).ok()?;
        if *map.get(layer)? != u32::MAX
            || bank.group() != ComponentGroup::RoutedExpert
            || bank.name() != format!("text/layers/{layer}/moe/experts")
            || bank.expert_count() != EXPERTS
            || bank.projections().len() != 2
            || bank.records().iter().any(|record| record.bytes != RECORD_BYTES)
        {
            return None;
        }
        for (name, shape, offset, bytes) in [
            ("gate_up", [1024, 2048], 0, 1_179_652),
            ("down", [2048, 512], 1_179_904, 589_828),
        ] {
            let p = bank.projections().iter().find(|p| p.name == name)?;
            if p.shape != shape
                || p.record_offset != offset
                || p.bytes != bytes
                || p.record_offset
                    .checked_add(p.bytes)
                    .is_none_or(|end| end > RECORD_BYTES)
                || (p.dtype, p.format, p.layout)
                    != (TensorDataType::Bf16, WeightFormat::Nvfp4, WeightLayout::RowSplitK128V1)
            {
                return None;
            }
        }
        map[layer] = index as u32;
    }
    Some(map)
}

#[derive(Debug)]
pub struct StaticSlotMap {
    base: u64,
    addresses: Vec<u64>,
    inverse: Vec<u32>,
    remaining: usize,
}

impl StaticSlotMap {
    pub fn new(base: u64, arena_bytes: u64) -> Result<Self, FlashError> {
        if base == 0
            || !base.is_multiple_of(ALIGNMENT as u64)
            || arena_bytes != RECORDS as u64 * RECORD_BYTES
            || base.checked_add(arena_bytes).is_none()
        {
            return Err(FlashError::refused(OP, "invalid expert arena base or extent"));
        }
        Ok(Self {
            base,
            addresses: vec![0; RECORDS],
            inverse: vec![u32::MAX; RECORDS],
            remaining: RECORDS,
        })
    }

    pub fn record(&mut self, key: usize, address: u64, bytes: u64) -> Result<(), FlashError> {
        let slot = address
            .checked_sub(self.base)
            .filter(|offset| offset.is_multiple_of(RECORD_BYTES))
            .map(|offset| offset / RECORD_BYTES)
            .filter(|slot| *slot < RECORDS as u64);
        let Some(slot) = slot else {
            return Err(FlashError::refused(
                OP,
                "record address is outside its aligned slot arena",
            ));
        };
        if bytes != RECORD_BYTES || self.addresses.get(key) != Some(&0) || self.inverse[slot as usize] != u32::MAX {
            return Err(FlashError::refused(
                OP,
                "invalid expert extent or duplicate logical key or physical slot",
            ));
        }
        self.addresses[key] = address;
        self.inverse[slot as usize] = key as u32;
        self.remaining -= 1;
        Ok(())
    }

    pub fn encode(&self, destination: &mut [u8]) -> Result<(), FlashError> {
        if self.remaining != 0 || destination.len() != UPLOAD_BYTES {
            return Err(FlashError::refused(OP, "incomplete or mis-sized bank publication"));
        }
        let (addresses, inverse) = destination.split_at_mut(ADDRESS_BYTES);
        for (output, address) in addresses.as_chunks_mut::<8>().0.iter_mut().zip(&self.addresses) {
            *output = address.to_le_bytes();
        }
        for (output, key) in inverse.as_chunks_mut::<4>().0.iter_mut().zip(&self.inverse) {
            *output = key.to_le_bytes();
        }
        Ok(())
    }
}

/// Checks the lease's identity independently of the slot from which its address was returned.
pub fn map_lease(
    map: &mut StaticSlotMap,
    plan: &StaticBankPlan,
    layout: &ExpertLayout,
    key: usize,
    lease: &ExpertLease,
) -> Result<(), FlashError> {
    let expected = plan
        .expert(key)
        .ok_or_else(|| FlashError::refused(OP, "invalid logical bank key"))?;
    let record = layout
        .record(expected)
        .map_err(|error| FlashError::refused(OP, error.to_string()))?;
    if lease.id() != expected || lease.bytes() != record.bytes {
        return Err(FlashError::refused(
            OP,
            "cache returned a lease for a different expert or extent",
        ));
    }
    map.record(key, lease.device_address(), lease.bytes())
}

pub(crate) mod populate;

#[cfg(test)]
#[path = "../../tests/unit/flash/static_bank.rs"]
mod tests;
