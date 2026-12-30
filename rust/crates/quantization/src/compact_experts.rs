//! Offline lossless export of a compact Qwen4 expert companion.

use std::cmp::Reverse;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

use euhedral_inference_edrl::{ArtifactGuard, CompactExpertIndex, EdrlError, FlashArtifact, WriteClaim};

const PLANES: [(usize, usize); 2] = [(1_048_576, 131_072), (1_704_192, 65_536)];
const RECORD_BYTES: usize = 1_773_568;
const SCALE_TILE: usize = 1024;
const ALPHABET: usize = 15;

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.into())
}

fn read_at(file: &mut File, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(bytes)
}

fn alphabet(raw: &[u8]) -> io::Result<([u8; ALPHABET], [u8; 127])> {
    let mut histogram = [0u32; 127];
    for &symbol in raw {
        let count = histogram
            .get_mut(usize::from(symbol))
            .ok_or_else(|| invalid("invalid native FP8 scale"))?;
        *count += 1;
    }
    let mut order = [0; 127];
    for (symbol, slot) in order.iter_mut().enumerate() {
        *slot = symbol as u8;
    }
    order.sort_unstable_by_key(|&symbol| (Reverse(histogram[usize::from(symbol)]), symbol));
    let mut lookup = [ALPHABET as u8; 127];
    let mut symbols = [0; ALPHABET];
    symbols.copy_from_slice(&order[..ALPHABET]);
    for (code, &symbol) in symbols.iter().enumerate() {
        lookup[usize::from(symbol)] = code as u8;
    }
    Ok((symbols, lookup))
}

fn encoded_len(raw: &[u8], lookup: &[u8; 127]) -> usize {
    let escapes = raw
        .iter()
        .filter(|&&symbol| lookup[usize::from(symbol)] == ALPHABET as u8)
        .count();
    ALPHABET + raw.len() / 2 + 4 * (raw.len() / SCALE_TILE + 1) + escapes
}

fn encode_plane(raw: &[u8], out: &mut Vec<u8>) -> io::Result<()> {
    let (symbols, lookup) = alphabet(raw)?;
    let mut restart = Vec::with_capacity(4 * (raw.len() / SCALE_TILE + 1));
    let mut escapes = Vec::new();
    restart.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&symbols);
    for tile in raw.as_chunks::<SCALE_TILE>().0 {
        for &[low, high] in tile.as_chunks::<2>().0 {
            let first = lookup[usize::from(low)];
            let second = lookup[usize::from(high)];
            out.push(first | (second << 4));
            if first == ALPHABET as u8 {
                escapes.push(low);
            }
            if second == ALPHABET as u8 {
                escapes.push(high);
            }
        }
        restart.extend_from_slice(&(escapes.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(&restart);
    out.extend_from_slice(&escapes);
    Ok(())
}

fn restores_plane(encoded: &[u8], raw: &[u8]) -> bool {
    let (dictionary, rest) = encoded.split_at(ALPHABET);
    let (nibbles, rest) = rest.split_at(raw.len() / 2);
    let (restarts, literals) = rest.split_at(4 * (raw.len() / SCALE_TILE + 1));
    let mut cursor = 0;
    for (tile, original) in raw.as_chunks::<SCALE_TILE>().0.iter().enumerate() {
        let offset = tile * 4;
        let mut value = [0; 4];
        value.copy_from_slice(&restarts[offset..offset + 4]);
        if u32::from_le_bytes(value) as usize != cursor {
            return false;
        }
        for (column, &expected) in original.iter().enumerate() {
            let byte = nibbles[(tile * SCALE_TILE + column) / 2];
            let code = usize::from((byte >> (4 * (column & 1))) & 15);
            let actual = if let Some(value) = dictionary.get(code) {
                *value
            } else if let Some(value) = literals.get(cursor) {
                cursor += 1;
                *value
            } else {
                return false;
            };
            if actual != expected {
                return false;
            }
        }
    }
    let mut value = [0; 4];
    value.copy_from_slice(&restarts[restarts.len() - 4..]);
    cursor == literals.len() && cursor == u32::from_le_bytes(value) as usize
}

/// Exports all experts from the held source and publishes the completed companion at a new path.
#[allow(
    clippy::disallowed_methods,
    reason = "the offline conversion command reads from its held input and writes a user-selected output"
)]
pub fn export(source: &Path, output: &Path) -> io::Result<u64> {
    let hold = ArtifactGuard::hold(source).map_err(io::Error::other)?;
    let _destination = WriteClaim::take(output).map_err(io::Error::other)?;
    match output.symlink_metadata() {
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("destination {} already exists", output.display()),
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }

    let mut input = File::open(source)?;
    hold.admit(&input).map_err(io::Error::other)?;
    let source_bytes = input.metadata()?.len();
    let artifact = FlashArtifact::open(source_bytes, |range| {
        let bytes = usize::try_from(range.end - range.start).map_err(|_| EdrlError::Invalid {
            what: "source index extent exceeds address space".to_owned(),
        })?;
        let mut buffer = vec![0; bytes];
        read_at(&mut input, range.start, &mut buffer).map_err(|error| EdrlError::Invalid {
            what: error.to_string(),
        })?;
        Ok(buffer)
    })
    .map_err(io::Error::other)?;
    let mut banks: Vec<_> = artifact.tables().banks().iter().collect();
    banks.sort_unstable_by_key(|bank| bank.layer());
    let native: Vec<_> = banks.into_iter().flat_map(|bank| bank.records()).collect();
    let mut probe = vec![0; PLANES[0].1];
    let mut lengths = Vec::with_capacity(native.len());
    for source_record in &native {
        if source_record.bytes != RECORD_BYTES as u64 {
            return Err(invalid(format!(
                "native expert has {} bytes, expected {RECORD_BYTES}",
                source_record.bytes
            )));
        }
        let mut encoded = [0u32; 2];
        for (plane, (start, count)) in PLANES.into_iter().enumerate() {
            let raw = &mut probe[..count];
            read_at(&mut input, source_record.offset + start as u64, raw)?;
            let (_, lookup) = alphabet(raw)?;
            encoded[plane] = encoded_len(raw, &lookup) as u32;
        }
        lengths.push(encoded);
    }
    let (index, compact) = CompactExpertIndex::encode(&artifact, &lengths).map_err(io::Error::other)?;
    let body_start = CompactExpertIndex::INDEX_BYTES as u64;
    let file_bytes = body_start + compact.pool_bytes().iter().sum::<u64>();
    let directory = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut pending = tempfile::NamedTempFile::new_in(directory)?;
    let mut pending_claim = WriteClaim::take(pending.path()).map_err(io::Error::other)?;
    pending.write_all(&index)?;
    let mut raw = vec![0; RECORD_BYTES];
    let mut encoded = Vec::with_capacity(RECORD_BYTES);
    for ((source_record, target), scale_bytes) in native.iter().zip(compact.records()).zip(lengths) {
        read_at(&mut input, source_record.offset, &mut raw)?;
        encoded.clear();
        let mut last = 0;
        for ((start, count), length) in PLANES.into_iter().zip(scale_bytes) {
            encoded.extend_from_slice(&raw[last..start]);
            let offset = encoded.len();
            encode_plane(&raw[start..start + count], &mut encoded)?;
            if encoded.len() - offset != length as usize
                || !restores_plane(&encoded[offset..], &raw[start..start + count])
            {
                return Err(invalid(format!(
                    "compact expert at source offset {} does not round-trip",
                    source_record.offset
                )));
            }
            encoded.resize(offset + (length as usize).next_multiple_of(256), 0);
            last = start + count;
        }
        encoded.extend_from_slice(&raw[last..]);
        if encoded.len() > target.used_bytes as usize {
            return Err(invalid("compact record exceeds the planned used extent"));
        }
        encoded.resize(target.stride as usize, 0);
        pending.seek(SeekFrom::Start(body_start + target.offset))?;
        pending.write_all(&encoded)?;
    }
    if pending.as_file().metadata()?.len() != file_bytes {
        return Err(invalid("written companion length differs from the planned extent"));
    }
    pending_claim
        .prepare_replace(pending.path())
        .map_err(io::Error::other)?;
    publish(pending, output)?;
    Ok(file_bytes)
}

fn publish(pending: tempfile::NamedTempFile, output: &Path) -> io::Result<()> {
    pending.as_file().sync_all()?;
    pending.persist_noclobber(output).map_err(|error| error.error)?;
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/compact_experts.rs"]
mod tests;
