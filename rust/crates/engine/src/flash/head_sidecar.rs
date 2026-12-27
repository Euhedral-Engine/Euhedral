//! Validates the companion planar INT8 output head before Flash admission.

use std::fmt::Display;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use euhedral_inference_edrl::{ComponentGroup, FlashTensor, TensorDataType, WeightFormat, WeightLayout};
use euhedral_inference_model::residency::flash::INT8_HEAD_BYTES;
use sha2::digest::Output;
use sha2::{Digest, Sha256};

use crate::error::EngineError;

pub(super) const HEAD_PIECE_BYTES: usize = 256 << 10;
const CODE_BYTES: u64 = 248_320 * 2048;
const EXPECTED: &str = "9a15060eb86b3c228595dddd2a1cdf59009e8af869d5339a28497d48dcb8bafb";

/// The configured path and authenticated chunk digests for the fixed loader.
#[derive(Debug)]
pub(super) struct HeadSidecar {
    path: PathBuf,
    hashes: Box<[[u8; 32]]>,
}

fn failure(what: impl Display) -> EngineError {
    EngineError::Runtime(format!("INT8 output head: {what}"))
}

impl HeadSidecar {
    #[allow(
        clippy::disallowed_methods,
        reason = "blocking preflight on the startup caller before the frame chain opens the asynchronous upload handle"
    )]
    pub(super) fn scan_path(path: &Path) -> Result<Self, EngineError> {
        let mut file = File::open(path).map_err(failure)?;
        verify_extent(file.metadata().map_err(failure)?.len())?;
        let Scan { digest, hashes } = scan(&mut file, CODE_BYTES, INT8_HEAD_BYTES)?;
        if format!("{digest:x}") != EXPECTED {
            return Err(failure("planar SHA-256 differs from the frozen pack"));
        }
        Ok(Self {
            path: path.to_owned(),
            hashes,
        })
    }

    /// Validate the original BF16 source descriptor before calculating admission.
    pub(super) fn check_source(&self, tensors: &[FlashTensor]) -> Result<(), EngineError> {
        let mut entries = tensors.iter().filter(|tensor| tensor.name == "text/output_head");
        let Some(head) = entries.next() else {
            return Err(failure("missing BF16 source head"));
        };
        if entries.next().is_some()
            || head.group != ComponentGroup::OutputHead
            || head.shape != [248_320, 2048]
            || head.bytes != CODE_BYTES * 2
            || head.dtype != TensorDataType::Bf16
            || head.format != WeightFormat::Bf16
            || head.layout != WeightLayout::ContiguousLeV1
            || head.crc32 != 2_238_813_732
        {
            return Err(failure("incompatible BF16 source head"));
        }
        Ok(())
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn hashes(&self) -> &[[u8; 32]] {
        &self.hashes
    }
}

/// Accepts only the configured extent on both the scanned and the reopened file.
pub(super) fn verify_extent(length: u64) -> Result<(), EngineError> {
    if length != INT8_HEAD_BYTES {
        return Err(failure("wrong planar byte length"));
    }
    Ok(())
}

struct Scan {
    digest: Output<Sha256>,
    hashes: Box<[[u8; 32]]>,
}

/// Validates the representation and returns a bounded fingerprint of each staging read.
/// Upload rechecks those fingerprints, so later writes through a different descriptor cannot
/// change the bytes that reach the selected device head.
fn scan(mut input: impl Read, code_bytes: u64, total_bytes: u64) -> Result<Scan, EngineError> {
    if !code_bytes.is_multiple_of(HEAD_PIECE_BYTES as u64)
        || code_bytes > total_bytes
        || !(total_bytes - code_bytes).is_multiple_of(4)
    {
        return Err(failure("unsupported planar boundaries"));
    }
    let mut hash = Sha256::new();
    let mut offset = 0;
    let mut buffer = vec![0u8; HEAD_PIECE_BYTES];
    let mut fingerprints = Vec::with_capacity(total_bytes.div_ceil(HEAD_PIECE_BYTES as u64) as usize);
    while offset < total_bytes {
        let bytes = (total_bytes - offset).min(HEAD_PIECE_BYTES as u64) as usize;
        let data = &mut buffer[..bytes];
        input.read_exact(data).map_err(failure)?;
        if offset < code_bytes {
            if data.contains(&128) {
                return Err(failure("INT8 code -128 is outside the frozen recipe"));
            }
        } else {
            for &word in data.as_chunks::<4>().0 {
                let value = f32::from_le_bytes(word);
                if !value.is_finite() || value <= 0.0 {
                    return Err(failure("nonfinite or nonpositive row scale"));
                }
            }
        }
        hash.update(&*data);
        fingerprints.push(Sha256::digest(data).into());
        offset += bytes as u64;
    }
    let mut extra = [0];
    if input.read(&mut extra).map_err(failure)? != 0 {
        return Err(failure("unexpected planar trailing bytes"));
    }
    Ok(Scan {
        digest: hash.finalize(),
        hashes: fingerprints.into_boxed_slice(),
    })
}

#[cfg(test)]
#[path = "../../tests/unit/flash/head_sidecar.rs"]
mod tests;
