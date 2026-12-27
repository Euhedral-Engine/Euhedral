//! Offline export of the frozen Qwen4 MoE planar INT8 output head.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::SystemTime;

use euhedral_inference_edrl::{
    ArtifactGuard, ComponentGroup, EdrlError, FlashArtifact, FlashTensor, TensorDataType, WeightFormat, WeightLayout,
};
use sha2::{Digest, Sha256};

const HEAD: &str = "text/output_head";
const ROWS: u64 = 248_320;
const WIDTH: u64 = 2048;
const SOURCE_CRC32: u32 = 2_238_813_732;
const SOURCE_SHA256: &str = "a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3";
const CODES_SHA256: &str = "e544807559702f41acaf3711cadbe582abd616a3ac80d93a1b042d36aaa41f0b";
const SCALES_SHA256: &str = "b82aad7ada43e74e522512dca2fd0da48ec38fab70debd75d07f774c5ec33761";
const CHUNK_ROWS: usize = 128;

struct Source {
    offset: u64,
    rows: usize,
    width: usize,
    crc32: u32,
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn parse_head(file: &mut File, len: u64) -> io::Result<Source> {
    let artifact = FlashArtifact::open(len, |range| {
        let mut read = || -> io::Result<Vec<u8>> {
            let bytes = usize::try_from(range.end - range.start)
                .map_err(|_| invalid("artifact parser range exceeds address space"))?;
            let mut buffer = vec![0; bytes];
            file.seek(SeekFrom::Start(range.start))?;
            file.read_exact(&mut buffer)?;
            Ok(buffer)
        };
        read().map_err(|error| EdrlError::Invalid {
            what: error.to_string(),
        })
    })
    .map_err(io::Error::other)?;
    if artifact.config().qwen4_moe.is_none() {
        return Err(invalid("expected a Qwen4 MoE artifact"));
    }
    let tensor = artifact
        .tables()
        .tensor(HEAD)
        .ok_or_else(|| invalid("missing text/output_head"))?;
    source_tensor(tensor, len)
}

fn source_tensor(tensor: &FlashTensor, len: u64) -> io::Result<Source> {
    let [rows, width] = tensor.shape.as_slice() else {
        return Err(invalid("the output head must have two dimensions"));
    };
    if [*rows, *width] != [ROWS, WIDTH]
        || tensor.group != ComponentGroup::OutputHead
        || tensor.dtype != TensorDataType::Bf16
        || tensor.format != WeightFormat::Bf16
        || tensor.layout != WeightLayout::ContiguousLeV1
        || rows.checked_mul(*width).and_then(|n| n.checked_mul(2)) != Some(tensor.bytes)
        || tensor.offset.checked_add(tensor.bytes).is_none_or(|end| end > len)
    {
        return Err(invalid(format!(
            "expected contiguous BF16 {HEAD} with shape [{ROWS}, {WIDTH}]"
        )));
    }
    if tensor.crc32 != SOURCE_CRC32 {
        return Err(invalid(format!(
            "source CRC {} differs from frozen CRC {SOURCE_CRC32}",
            tensor.crc32
        )));
    }
    Ok(Source {
        offset: tensor.offset,
        rows: ROWS as usize,
        width: WIDTH as usize,
        crc32: tensor.crc32,
    })
}

fn bf16(word: [u8; 2]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes(word)) << 16)
}

fn pack_row(raw: &[u8], codes: &mut [u8]) -> io::Result<[u8; 4]> {
    if codes.is_empty() || codes.len().checked_mul(2) != Some(raw.len()) {
        return Err(invalid("incorrect BF16 row extent"));
    }
    let mut peak = 0.0_f32;
    let (weights, _) = raw.as_chunks::<2>();
    for &word in weights {
        let value = bf16(word);
        if !value.is_finite() {
            return Err(invalid("nonfinite BF16 weight"));
        }
        peak = peak.max(value.abs());
    }
    let scale = peak / 127.0_f32;
    let scale = if scale == 0.0 { 1.0 } else { scale };
    for (&word, code) in weights.iter().zip(codes) {
        *code = (bf16(word) / scale).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
    }
    Ok(scale.to_le_bytes())
}

#[derive(Default)]
struct Fingerprint {
    sha: Sha256,
    crc: crc32fast::Hasher,
}

impl Fingerprint {
    fn update(&mut self, bytes: &[u8]) {
        self.sha.update(bytes);
        self.crc.update(bytes);
    }

    fn finish(self) -> (u32, String) {
        (self.crc.finalize(), format!("{:x}", self.sha.finalize()))
    }
}

/// The verified source and the two planes in a completed head pack.
/// Each fingerprint contains the CRC-32 and lowercase SHA-256.
#[derive(Debug)]
pub struct HeadPack {
    /// Fingerprint of the original BF16 tensor.
    pub source: (u32, String),
    /// Fingerprint of the signed INT8 code plane.
    pub codes: (u32, String),
    /// Fingerprint of the little-endian FP32 scale plane.
    pub scales: (u32, String),
    /// Combined size of the code and scale planes in bytes.
    pub bytes: u64,
}

fn stream(input: &mut impl Read, output: &mut (impl Write + Seek), head: &Source) -> io::Result<HeadPack> {
    if head.rows == 0 || head.width == 0 {
        return Err(invalid("empty source tensor"));
    }
    let code_bytes = (head.rows as u64)
        .checked_mul(head.width as u64)
        .ok_or_else(|| invalid("code extent overflow"))?;
    let scale_bytes = (head.rows as u64)
        .checked_mul(4)
        .ok_or_else(|| invalid("scale extent overflow"))?;
    let bytes = code_bytes
        .checked_add(scale_bytes)
        .ok_or_else(|| invalid("pack extent overflow"))?;
    let row_bytes = head
        .width
        .checked_mul(2)
        .ok_or_else(|| invalid("BF16 row extent overflow"))?;
    let chunk_input = row_bytes
        .checked_mul(CHUNK_ROWS)
        .ok_or_else(|| invalid("input buffer extent overflow"))?;
    let mut raw = vec![0; chunk_input];
    let mut codes = vec![0; chunk_input / 2];
    let mut scales = Vec::with_capacity(CHUNK_ROWS * 4);
    let (mut source_hash, mut code_hash, mut scale_hash) =
        (Fingerprint::default(), Fingerprint::default(), Fingerprint::default());
    for first in (0..head.rows).step_by(CHUNK_ROWS) {
        let count = CHUNK_ROWS.min(head.rows - first);
        let chunk = &mut raw[..count * row_bytes];
        let packed = &mut codes[..count * head.width];
        input.read_exact(chunk)?;
        scales.clear();
        for (i, (row, code)) in chunk
            .chunks_exact(row_bytes)
            .zip(packed.chunks_exact_mut(head.width))
            .enumerate()
        {
            let value = pack_row(row, code).map_err(|error| invalid(format!("row {}: {error}", first + i)))?;
            scales.extend_from_slice(&value);
        }
        source_hash.update(chunk);
        code_hash.update(packed);
        scale_hash.update(&scales);
        output.seek(SeekFrom::Start((first as u64) * (head.width as u64)))?;
        output.write_all(packed)?;
        output.seek(SeekFrom::Start(code_bytes + (first as u64) * 4))?;
        output.write_all(&scales)?;
    }
    let source = source_hash.finish();
    if source.0 != head.crc32 {
        return Err(invalid(format!(
            "actual source payload CRC {} differs from parsed {}",
            source.0, head.crc32
        )));
    }
    Ok(HeadPack {
        source,
        codes: code_hash.finish(),
        scales: scale_hash.finish(),
        bytes,
    })
}

fn no_destination(path: &Path) -> io::Result<()> {
    match path.symlink_metadata() {
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "destination already exists",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[allow(
    clippy::disallowed_methods,
    reason = "offline exporter: the calling tool owns the file and thread"
)]
fn publish(
    input: &mut impl Read,
    head: &Source,
    destination: &Path,
    validate_source: impl FnOnce(&HeadPack) -> io::Result<()>,
) -> io::Result<HeadPack> {
    no_destination(destination)?;
    let parent = destination
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut pending = tempfile::NamedTempFile::new_in(parent)?;
    let result = stream(input, pending.as_file_mut(), head)?;
    validate_source(&result)?;
    if pending.as_file().metadata()?.len() != result.bytes {
        return Err(invalid("staged output length differs from pack plan"));
    }
    pending.as_file().sync_all()?;
    pending.persist_noclobber(destination).map_err(|error| error.error)?;
    sync_parent(parent)?;
    Ok(result)
}

#[cfg(unix)]
#[allow(
    clippy::disallowed_methods,
    reason = "offline exporter: the calling tool makes publication durable"
)]
fn sync_parent(parent: &Path) -> io::Result<()> {
    File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent(_: &Path) -> io::Result<()> {
    Ok(())
}

#[allow(
    clippy::disallowed_methods,
    reason = "offline exporter: the calling tool checks source metadata"
)]
fn source_stamp(file: &File) -> io::Result<(u64, SystemTime)> {
    let metadata = file.metadata()?;
    Ok((metadata.len(), metadata.modified()?))
}

/// Writes the frozen Qwen4 MoE head to a new file.
/// The pack holds all signed code rows followed by one little-endian FP32 scale per row.
/// Run this blocking offline operation on the tool's calling thread.
#[allow(
    clippy::disallowed_methods,
    reason = "offline exporter: uses blocking reads on the calling tool's thread"
)]
pub fn export(artifact: &Path, destination: &Path) -> io::Result<HeadPack> {
    no_destination(destination)?;
    let guard = ArtifactGuard::hold(artifact).map_err(io::Error::other)?;
    let mut file = File::open(artifact)?;
    guard.admit(&file).map_err(io::Error::other)?;
    let stamp = source_stamp(&file)?;
    let head = parse_head(&mut file, stamp.0)?;
    file.seek(SeekFrom::Start(head.offset))?;
    publish(&mut file, &head, destination, |pack| {
        if pack.source.1 != SOURCE_SHA256 {
            return Err(invalid("source head SHA-256 differs from the frozen head"));
        }
        if pack.codes.1 != CODES_SHA256 || pack.scales.1 != SCALES_SHA256 {
            return Err(invalid("exported plane fingerprints differ from the frozen pack"));
        }
        let named = File::open(artifact)?;
        guard.admit(&named).map_err(io::Error::other)?;
        if source_stamp(&named)? != stamp {
            return Err(invalid("source artifact changed during export"));
        }
        Ok(())
    })
}

#[cfg(test)]
#[path = "../tests/unit/head_pack.rs"]
mod tests;
