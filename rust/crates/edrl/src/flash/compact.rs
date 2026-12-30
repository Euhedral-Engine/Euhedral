//! Index of the two-stride lossless Qwen4 expert companion.

use std::fmt::Display;

use crate::{ComponentGroup, EdrlError, ExpertBank, FlashArtifact, TensorDataType, WeightFormat, WeightLayout};

const MAGIC: &[u8; 8] = b"R25BNK02";
const HEADER_BYTES: usize = 4096;
const DIRECTORY_BYTES: usize = 16;
const DESCRIPTOR_BYTES: usize = 48;
const ALIGNMENT: u64 = 4096;
const BANKS: usize = 40;
const EXPERTS: usize = 256;
const RECORDS: usize = BANKS * EXPERTS;
const NATIVE_BYTES: u64 = 1_773_568;
const STRIDES: [u64; 2] = [1_687_552, 1_708_032];
const SCALE_COUNTS: [u64; 2] = [131_072, 65_536];

/// One logical expert's complete range within the compact bank, in source layer and expert order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactExpertRecord {
    pub offset: u64,
    pub stride: u64,
    pub used_bytes: u32,
    pub gate_up_scale_bytes: u32,
    pub down_scale_bytes: u32,
}

/// Structure-only admission of a compact bank directory against an already admitted source index.
#[derive(Debug)]
pub struct CompactExpertIndex {
    records: Vec<CompactExpertRecord>,
    pool_bytes: [u64; 2],
}

impl CompactExpertIndex {
    /// The bounded index extent. Reads of model weights and companion bodies are outside index parsing.
    pub const INDEX_BYTES: usize = HEADER_BYTES + RECORDS * (DIRECTORY_BYTES + DESCRIPTOR_BYTES);

    /// Matches the supplied index to the source and checks every physical body extent.
    pub fn parse(index: &[u8], file_bytes: u64, source: &FlashArtifact) -> Result<Self, EdrlError> {
        let banks = source.tables().banks();
        if source.config().qwen4_moe.is_none() || banks.len() != BANKS {
            return Err(invalid("source must contain 40 Qwen4 routed expert banks"));
        }
        Self::parse_banks(index, file_bytes, source.header().file_size(), banks)
    }

    /// Builds the index from the encoded lengths of every source expert's scale planes.
    pub fn encode(source: &FlashArtifact, scale_bytes: &[[u32; 2]]) -> Result<(Vec<u8>, Self), EdrlError> {
        let mut banks: Vec<_> = source.tables().banks().iter().collect();
        if source.config().qwen4_moe.is_none() || banks.len() != BANKS || scale_bytes.len() != RECORDS {
            return Err(invalid(format!(
                "expected {BANKS} Qwen4 banks and {RECORDS} compact records"
            )));
        }
        banks.sort_unstable_by_key(|bank| bank.layer());
        for (layer, bank) in banks.iter().enumerate() {
            check_bank(layer, bank)?;
        }
        let mut pool_bytes = [0u64; 2];
        let mut placements = Vec::with_capacity(RECORDS);
        for (key, &[gate, down]) in scale_bytes.iter().enumerate() {
            let projected = projected_bytes(gate, down)
                .ok_or_else(|| invalid(format!("record {key} has an invalid scale plane length")))?;
            let pool = usize::from(projected > STRIDES[0]);
            let stride = STRIDES[pool];
            if projected > stride {
                return Err(invalid(format!(
                    "record {key} needs {projected} bytes, maximum stride is {stride}"
                )));
            }
            placements.push((pool, pool_bytes[pool], projected as u32));
            pool_bytes[pool] += stride;
        }
        let body_bytes = pool_bytes.iter().sum::<u64>();
        let file_bytes = Self::INDEX_BYTES as u64 + body_bytes;
        let source_bytes = source.header().file_size();
        let mut index = Vec::with_capacity(Self::INDEX_BYTES);
        index.extend_from_slice(MAGIC);
        for value in [file_bytes, Self::INDEX_BYTES as u64, body_bytes, source_bytes] {
            index.extend_from_slice(&value.to_le_bytes());
        }
        index.resize(HEADER_BYTES, 0);
        for (key, &(pool, local_offset, used)) in placements.iter().enumerate() {
            let offset = local_offset + if pool == 0 { 0 } else { pool_bytes[0] };
            index.extend_from_slice(&offset.to_le_bytes());
            index.extend_from_slice(&used.to_le_bytes());
            index.extend_from_slice(&(key as u32).to_le_bytes());
        }
        for ((&[gate, down], &(pool, _, _)), native) in scale_bytes
            .iter()
            .zip(&placements)
            .zip(banks.iter().flat_map(|bank| bank.records()))
        {
            for value in [gate, down, native.crc32, STRIDES[pool] as u32] {
                index.extend_from_slice(&value.to_le_bytes());
            }
            for value in [native.offset, native.bytes] {
                index.extend_from_slice(&value.to_le_bytes());
            }
            index.extend_from_slice(&[0; 16]);
        }
        let parsed = Self::parse(&index, file_bytes, source)?;
        Ok((index, parsed))
    }

    fn parse_banks(index: &[u8], file_bytes: u64, source_bytes: u64, banks: &[ExpertBank]) -> Result<Self, EdrlError> {
        if index.len() != Self::INDEX_BYTES {
            return Err(invalid(format!(
                "index has {} bytes, expected {}",
                index.len(),
                Self::INDEX_BYTES
            )));
        }
        let (header, sections) = index.split_at(HEADER_BYTES);
        let body_bytes = read_u64(header, 24)?;
        if header.get(..MAGIC.len()) != Some(MAGIC)
            || read_u64(header, 8)? != file_bytes
            || read_u64(header, 16)? != Self::INDEX_BYTES as u64
            || body_bytes.checked_add(Self::INDEX_BYTES as u64) != Some(file_bytes)
            || read_u64(header, 32)? != source_bytes
            || header[40..].iter().any(|&byte| byte != 0)
        {
            return Err(invalid("header does not match the companion and source extents"));
        }

        let mut by_layer: Vec<_> = banks.iter().collect();
        by_layer.sort_unstable_by_key(|bank| bank.layer());
        let (directory, descriptors) = sections.split_at(RECORDS * DIRECTORY_BYTES);
        let mut compact = Vec::with_capacity(RECORDS);
        let mut pool_bytes = [0u64; 2];
        for (layer, bank) in by_layer.into_iter().enumerate() {
            check_bank(layer, bank)?;
            for (expert, native) in bank.records().iter().enumerate() {
                let key = layer * EXPERTS + expert;
                let dir_at = key * DIRECTORY_BYTES;
                let desc_at = key * DESCRIPTOR_BYTES;
                let offset = read_u64(directory, dir_at)?;
                let used_bytes = read_u32(directory, dir_at + 8)?;
                let gate_up_scale_bytes = read_u32(descriptors, desc_at)?;
                let down_scale_bytes = read_u32(descriptors, desc_at + 4)?;
                if read_u32(directory, dir_at + 12)? as usize != key
                    || read_u32(descriptors, desc_at + 8)? != native.crc32
                    || read_u64(descriptors, desc_at + 16)? != native.offset
                    || read_u64(descriptors, desc_at + 24)? != native.bytes
                    || descriptors[desc_at + 32..desc_at + DESCRIPTOR_BYTES]
                        .iter()
                        .any(|&byte| byte != 0)
                {
                    return Err(invalid(format!("record {key} does not match its source expert")));
                }
                let projected = projected_bytes(gate_up_scale_bytes, down_scale_bytes)
                    .ok_or_else(|| invalid(format!("record {key} has an invalid scale plane length")))?;
                let (pool, stride) = if projected <= STRIDES[0] {
                    (0, STRIDES[0])
                } else {
                    (1, STRIDES[1])
                };
                if projected > stride
                    || u64::from(used_bytes) != projected
                    || u64::from(read_u32(descriptors, desc_at + 12)?) != stride
                    || !offset.is_multiple_of(ALIGNMENT)
                {
                    return Err(invalid(format!("record {key} has an invalid compact extent")));
                }
                pool_bytes[pool] += stride;
                compact.push(CompactExpertRecord {
                    offset,
                    stride,
                    used_bytes,
                    gate_up_scale_bytes,
                    down_scale_bytes,
                });
            }
        }
        if compact.len() != RECORDS || pool_bytes.iter().sum::<u64>() != body_bytes {
            return Err(invalid("body size does not match the complete expert bank"));
        }
        let mut next = [0, pool_bytes[0]];
        for (key, expert) in compact.iter().enumerate() {
            let pool = usize::from(expert.stride == STRIDES[1]);
            if expert.offset != next[pool] {
                return Err(invalid(format!(
                    "record {key} has a gap, overlap or incorrectly ordered pool offset"
                )));
            }
            next[pool] += expert.stride;
        }
        Ok(Self {
            records: compact,
            pool_bytes,
        })
    }

    pub fn records(&self) -> &[CompactExpertRecord] {
        &self.records
    }

    pub fn pool_bytes(&self) -> [u64; 2] {
        self.pool_bytes
    }
}

fn check_bank(layer: usize, bank: &ExpertBank) -> Result<(), EdrlError> {
    if bank.layer() as usize != layer
        || bank.group() != ComponentGroup::RoutedExpert
        || bank.name() != format!("text/layers/{layer}/moe/experts")
        || bank.expert_count() != EXPERTS
        || bank.projections().len() != 2
        || bank.records().iter().any(|record| record.bytes != NATIVE_BYTES)
    {
        return Err(invalid(format!(
            "source layer {layer} does not have the supported native bank geometry"
        )));
    }
    for (name, shape, offset, length) in [
        ("gate_up", [1024, 2048], 0, 1_179_652),
        ("down", [2048, 512], 1_179_904, 589_828),
    ] {
        let matches = bank.projections().iter().any(|projection| {
            projection.name == name
                && projection.shape == shape
                && projection.record_offset == offset
                && projection.bytes == length
                && projection.dtype == TensorDataType::Bf16
                && projection.format == WeightFormat::Nvfp4
                && projection.layout == WeightLayout::RowSplitK128V1
        });
        if !matches {
            return Err(invalid(format!(
                "source layer {layer} has an incompatible {name} projection"
            )));
        }
    }
    Ok(())
}

fn projected_bytes(gate_up: u32, down: u32) -> Option<u64> {
    let mut bytes = NATIVE_BYTES - SCALE_COUNTS.iter().sum::<u64>();
    for (encoded, count) in [u64::from(gate_up), u64::from(down)].into_iter().zip(SCALE_COUNTS) {
        let minimum = 15 + count / 2 + 4 * (count / 1024 + 1);
        if !(minimum..=minimum + count).contains(&encoded) {
            return None;
        }
        bytes += encoded.next_multiple_of(256);
    }
    Some(bytes.next_multiple_of(ALIGNMENT))
}

fn read_u32(bytes: &[u8], at: usize) -> Result<u32, EdrlError> {
    bytes
        .get(at..at + 4)
        .and_then(|value| value.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| invalid("truncated 32-bit index field"))
}

fn read_u64(bytes: &[u8], at: usize) -> Result<u64, EdrlError> {
    bytes
        .get(at..at + 8)
        .and_then(|value| value.try_into().ok())
        .map(u64::from_le_bytes)
        .ok_or_else(|| invalid("truncated 64-bit index field"))
}

fn invalid(message: impl Display) -> EdrlError {
    EdrlError::invalid(format!("Qwen4 compact expert companion: {message}"))
}

#[cfg(test)]
#[path = "../../tests/unit/flash/compact.rs"]
mod tests;
