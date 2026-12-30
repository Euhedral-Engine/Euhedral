//! Where the fixed objects of a Flash-Next plan live, and what the upload reads for them.
//!
//! The plan names a storage class for each object of the artifact ([`FlashPlan::objects`], in table order). This
//! module turns it into places: an offset in the device weight arena for each resident object, an offset in the pinned
//! host arena for each object kernels read in place, and the file range of each n-gram table, which is read where it
//! lies. [`FixedLayout::pieces`] cuts what the arenas receive into the upload's pieces
//! ([`crate::residency::loader`]), and [`FixedLayout::resolve`] names every object by the address it has once the load
//! has ended ([`FixedWeights`]). The shared expert's down projections are widened to the width the block kernels read
//! ([`padding`]).
//!
//! A plan that stages fixed objects through a ring, or pins the n-gram tables, is refused with the object's name: the
//! upload serves the plans of a device that holds the fixed objects.

use std::collections::HashMap;

use euhedral_inference_cuda::DevicePtr;
use euhedral_inference_edrl::{ComponentGroup, FlashTensor, WeightFormat, WeightLayout};

use super::moe::ops::{nvfp4_bytes, nvfp4_pad_k};
use super::{FlashError, ops};
use crate::residency::loader::{self, Piece};
use euhedral_inference_cuda::shapes::Launch;
use euhedral_inference_model::flash::buffers::{Expansion, Weight};
use euhedral_inference_model::flash::sequence::Op;
use euhedral_inference_model::formats::flash_nvfp4::{Nvfp4Device, Nvfp4Weight};
use euhedral_inference_model::residency::budget::HOST_ALIGNMENT;
use euhedral_inference_model::residency::flash::{FlashPlan, INT8_HEAD_BYTES, StorageClass};
use euhedral_inference_model::residency::placement::{ARENA_ALIGNMENT, Placement, PlacementSource, Tier};

const OP: &str = "flash weights";

/// Where one object is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    /// `offset` bytes into the device weight arena.
    Device { offset: u64 },
    /// `offset` bytes into the pinned host arena, which kernels read in place.
    Host { offset: u64 },
    /// In the artifact file, `bytes` at `offset`; nothing is uploaded.
    File { offset: u64, bytes: u64 },
}

/// The homes of a plan's fixed objects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FixedLayout {
    placements: Vec<Placement>,
    homes: Vec<Home>,
    device_bytes: u64,
    host_bytes: u64,
    int8_head: Option<u64>,
}

impl FixedLayout {
    /// The homes of `plan`'s objects over the artifact's `tensors`. Offsets follow table order, each rounded up to the
    /// device allocation alignment (device) or to the file system block (host). Refuses a plan that is not over these
    /// tensors, and an object the upload does not serve: staged through a ring, cached, or an n-gram table that is
    /// not read from the file. An object the plan defers has no home.
    pub fn of(plan: &FlashPlan, tensors: &[FlashTensor]) -> Result<FixedLayout, FlashError> {
        Self::with_head(plan, tensors, false)
    }

    /// Layout over the unchanged artifact table plus the separately validated planar INT8 sidecar.
    pub fn with_head(plan: &FlashPlan, tensors: &[FlashTensor], int8_head: bool) -> Result<Self, FlashError> {
        if plan.objects.len() != tensors.len() {
            return Err(FlashError::refused(
                OP,
                format!(
                    "the plan places {} objects and the artifact has {} tensors",
                    plan.objects.len(),
                    tensors.len()
                ),
            ));
        }
        let (mut placements, mut homes) = (Vec::new(), Vec::new());
        let (mut device_bytes, mut host_bytes) = (0u64, 0u64);
        let mut head_offset = None;
        for (index, (object, tensor)) in plan.objects.iter().zip(tensors).enumerate() {
            if int8_head && tensor.name == "text/output_head" {
                if head_offset.is_some()
                    || object.name != tensor.name
                    || object.bytes != INT8_HEAD_BYTES
                    || object.storage != StorageClass::DeviceResident
                    || tensor.group != ComponentGroup::OutputHead
                    || tensor.shape != [248_320, 2048]
                    || tensor.bytes != 1_017_118_720
                    || tensor.format != WeightFormat::Bf16
                    || tensor.layout != WeightLayout::ContiguousLeV1
                    || tensor.crc32 != 2_238_813_732
                {
                    return Err(FlashError::refused(
                        OP,
                        "invalid INT8 head binding or nonresident placement",
                    ));
                }
                head_offset = Some(device_bytes);
                device_bytes = device_bytes
                    .checked_add(INT8_HEAD_BYTES)
                    .ok_or_else(|| FlashError::refused(OP, "INT8 head arena overflow"))?;
                continue;
            }
            if object.name != tensor.name || object.bytes != tensor.bytes {
                return Err(FlashError::refused(
                    OP,
                    format!(
                        "object {index} of the plan is {} of {} bytes, the artifact's is {} of {} bytes",
                        object.name, object.bytes, tensor.name, tensor.bytes
                    ),
                ));
            }
            let (home, tier, offset) = match object.storage {
                StorageClass::Deferred => continue,
                StorageClass::DeviceResident => {
                    let offset = device_bytes;
                    device_bytes = take(device_bytes, tensor, ARENA_ALIGNMENT)?;
                    (Home::Device { offset }, Tier::Device, offset)
                }
                StorageClass::HostMapped => {
                    let offset = host_bytes;
                    host_bytes = take(host_bytes, tensor, HOST_ALIGNMENT)?;
                    (Home::Host { offset }, Tier::Host { offset }, 0)
                }
                StorageClass::FileMapped if object.group == ComponentGroup::Ngram => (
                    Home::File {
                        offset: tensor.offset,
                        bytes: tensor.bytes,
                    },
                    Tier::Disk,
                    0,
                ),
                other => {
                    return Err(FlashError::refused(
                        OP,
                        format!(
                            "{} is placed as {other:?}, which the upload does not serve (fixed weights stay on the \
                             device unless the embedding or BF16 output head is mapped in pinned host memory, and \
                             n-gram tables stay in the file)",
                            tensor.name
                        ),
                    ));
                }
            };
            homes.push(home);
            placements.push(Placement {
                name: tensor.name.clone(),
                source: PlacementSource::Object,
                shape: tensor.shape.clone(),
                dtype: tensor.dtype,
                format: tensor.format,
                layout: tensor.layout,
                file_offset: tensor.offset,
                bytes: tensor.bytes,
                offset,
                tier,
            });
        }
        if int8_head && head_offset.is_none() {
            return Err(FlashError::refused(OP, "INT8 head is missing"));
        }
        Ok(FixedLayout {
            placements,
            homes,
            device_bytes,
            host_bytes,
            int8_head: head_offset,
        })
    }

    /// The objects that have a home, in table order. A piece's `placement` indexes this list.
    pub fn placements(&self) -> &[Placement] {
        &self.placements
    }

    /// Where the object `name` is; None for a deferred or unknown name.
    pub fn home(&self, name: &str) -> Option<Home> {
        self.placements
            .iter()
            .position(|placement| placement.name == name)
            .map(|index| self.homes[index])
    }

    /// The size of the device weight arena.
    pub fn device_bytes(&self) -> u64 {
        self.device_bytes
    }

    /// The size of the pinned host arena; 0 when nothing is read in place.
    pub fn host_bytes(&self) -> u64 {
        self.host_bytes
    }

    /// The reads that fill the arenas: each object of the device and host homes whole, or in the regions its format
    /// validates, cut to at most `piece_bytes` (at least 1), in file order. The n-gram tables have none.
    pub fn pieces(&self, piece_bytes: u64) -> Vec<Piece> {
        loader::pieces_of(&self.placements, piece_bytes.max(1))
    }

    /// The raw sidecar binding, deliberately absent from the original artifact's placements.
    /// Pieces and source-file index for the fixed loader. The optional sidecar is file 1.
    pub(super) fn upload_pieces(
        &self,
        piece_bytes: u64,
        head: Option<&super::head_sidecar::HeadSidecar>,
    ) -> Result<(Vec<Piece>, Vec<usize>), FlashError> {
        let mut pieces = self.pieces(piece_bytes);
        let Some(base) = self.int8_head else {
            if head.is_some() {
                return Err(FlashError::refused(OP, "INT8 head file has no planned placement"));
            }
            return Ok((pieces, Vec::new()));
        };
        let head = head.ok_or_else(|| FlashError::refused(OP, "planned INT8 head file is missing"))?;
        let chunk = super::head_sidecar::HEAD_PIECE_BYTES as u64;
        if piece_bytes < chunk || head.hashes().len() as u64 != INT8_HEAD_BYTES.div_ceil(chunk) {
            return Err(FlashError::refused(
                OP,
                "INT8 head requires its authenticated staging geometry",
            ));
        }
        let placement = self.placements.len();
        let mut file_of = vec![0; placement];
        file_of.push(1);
        let mut offset = 0;
        for &digest in head.hashes() {
            let len = (INT8_HEAD_BYTES - offset).min(chunk) as usize;
            pieces.push(Piece {
                file_offset: offset,
                len,
                placement,
                target: loader::Target::Device {
                    arena_offset: base + offset,
                },
                check: loader::Check::HeadSha256(digest),
            });
            offset += len as u64;
        }
        Ok((pieces, file_of))
    }

    /// Names every object by where it is once the arenas are loaded: `device` is the start of the device arena and
    /// `host` the address kernels read the host arena at. Refuses a host object with no host arena.
    pub fn resolve(&self, device: DevicePtr, host: Option<DevicePtr>) -> Result<FixedWeights, FlashError> {
        let mut by_name = HashMap::with_capacity(self.placements.len());
        let mut files = HashMap::new();
        for (placement, home) in self.placements.iter().zip(&self.homes) {
            let address = match *home {
                Home::Device { offset } => device.offset(offset),
                Home::Host { offset } => host
                    .ok_or_else(|| {
                        FlashError::refused(
                            OP,
                            format!(
                                "{} is read in place from host memory and there is no host arena",
                                placement.name
                            ),
                        )
                    })?
                    .offset(offset),
                Home::File { offset, bytes } => {
                    files.insert(placement.name.clone(), (offset, bytes));
                    continue;
                }
            };
            by_name.insert(
                placement.name.clone(),
                Weight {
                    address,
                    bytes: placement.bytes,
                },
            );
        }
        let formats = self
            .placements
            .iter()
            .map(|placement| (placement.name.clone(), (placement.format, placement.layout)))
            .collect();
        Ok(FixedWeights {
            by_name,
            files,
            formats,
            int8_head: self.int8_head.map(|offset| Weight {
                address: device.offset(offset),
                bytes: INT8_HEAD_BYTES,
            }),
        })
    }
}

/// `used` plus the tensor's bytes, rounded up to `alignment`.
fn take(used: u64, tensor: &FlashTensor, alignment: u64) -> Result<u64, FlashError> {
    used.checked_add(tensor.bytes)
        .map(|end| end.next_multiple_of(alignment))
        .ok_or_else(|| FlashError::refused(OP, format!("{} overflows the arena's 64-bit size", tensor.name)))
}

/// The fixed objects by name, at the addresses the load gave them.
#[derive(Clone, Debug)]
pub struct FixedWeights {
    by_name: HashMap<String, Weight>,
    files: HashMap<String, (u64, u64)>,
    formats: HashMap<String, (WeightFormat, WeightLayout)>,
    int8_head: Option<Weight>,
}

impl FixedWeights {
    /// Weights with no objects: every lookup refuses.
    #[cfg(test)]
    pub(crate) fn empty() -> Self {
        Self {
            by_name: HashMap::new(),
            files: HashMap::new(),
            formats: HashMap::new(),
            int8_head: None,
        }
    }

    pub(super) fn output_head(&self) -> Result<super::head::HeadWeights, FlashError> {
        use super::head::HeadWeights;
        match self.int8_head {
            Some(weight) => Ok(HeadWeights::Int8(weight)),
            None => self.weight("text/output_head").map(HeadWeights::Bf16),
        }
    }

    /// The object `name`. Refuses a name the plan did not place on the device or in host memory, naming it.
    pub fn weight(&self, name: &str) -> Result<Weight, FlashError> {
        self.by_name
            .get(name)
            .copied()
            .ok_or_else(|| FlashError::refused(OP, format!("{name} is not a loaded weight of this plan")))
    }

    /// Resolves a fixed projection using its admitted tensor format.
    pub fn linear(&self, name: &str) -> Result<FixedLinear, FlashError> {
        let weight = self.weight(name)?;
        match self.formats.get(name) {
            Some((WeightFormat::Bf16, WeightLayout::ContiguousLeV1)) => Ok(FixedLinear::Bf16(weight)),
            Some((WeightFormat::Nvfp4, layout @ (WeightLayout::RowSplitK128V1 | WeightLayout::RowSplitK128Sd4V1))) => {
                Ok(FixedLinear::Nvfp4(Nvfp4Weight {
                    weight,
                    sd4: *layout == WeightLayout::RowSplitK128Sd4V1,
                }))
            }
            format => Err(FlashError::refused(
                OP,
                format!("{name} has unsupported projection format {format:?}"),
            )),
        }
    }

    /// The file range `(offset, bytes)` of the n-gram table `name`.
    pub fn file_range(&self, name: &str) -> Result<(u64, u64), FlashError> {
        self.files
            .get(name)
            .copied()
            .ok_or_else(|| FlashError::refused(OP, format!("{name} is not an object read from the file")))
    }
}

/// A fixed projection bound to its device arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixedLinear {
    Bf16(Weight),
    Nvfp4(Nvfp4Weight),
}

impl FixedLinear {
    pub fn expansion_bytes(self, device: &Nvfp4Device, rows: u32, k: u32, n: u32) -> u64 {
        match self {
            Self::Bf16(_) => 0,
            Self::Nvfp4(_) => device.expansion_bytes(rows, k, n),
        }
    }

    #[allow(clippy::too_many_arguments, reason = "the operands of one linear")]
    pub fn project(
        self,
        device: &Nvfp4Device,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        k: u32,
        n: u32,
        expansion: Expansion,
        exact: bool,
    ) -> Result<Op<'static>, FlashError> {
        self.project_for_rows(
            device,
            input,
            output,
            rows,
            k,
            n,
            expansion,
            exact,
            ops::Bf16Rows::Ordinary,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the operands and row geometry of one projection"
    )]
    pub(super) fn project_for_rows(
        self,
        device: &Nvfp4Device,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        k: u32,
        n: u32,
        expansion: Expansion,
        exact: bool,
        geometry: ops::Bf16Rows,
    ) -> Result<Op<'static>, FlashError> {
        match self {
            Self::Bf16(weight) => Ok(Op::Launch(ops::linear_bf16_for_rows(
                input,
                weight.address,
                output,
                rows,
                k,
                n,
                exact,
                geometry,
            )?)),
            Self::Nvfp4(weight) => device.linear(input, weight, output, rows, k, n, expansion),
        }
    }
}

/// The text layers' tensor name prefix.
pub fn layer_prefix(layer: u32) -> String {
    format!("text/layers/{layer}/")
}

/// One shared down projection to widen: the layer, the tensor, and where the widened copy goes in the padding region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PadJob {
    pub layer: u32,
    pub source: Weight,
    pub target_offset: u64,
    pub target_bytes: u64,
}

/// The shared down projections to widen from `width` to `padded` values (`hidden` rows each) and the bytes of the
/// region the copies go to: one job for each of the `layers` whose tensor is a plain NVFP4 tensor of `hidden` by
/// `width`. None when the width needs no padding.
pub fn padding(weights: &FixedWeights, layers: u32, hidden: u32, width: u32, padded: u32) -> (Vec<PadJob>, u64) {
    if padded == width {
        return (Vec::new(), 0);
    }
    let (plain, target_bytes) = (nvfp4_bytes(hidden, width), nvfp4_bytes(hidden, padded));
    let (mut jobs, mut total) = (Vec::new(), 0u64);
    for layer in 0..layers {
        let name = format!("{}moe/shared_expert/down_proj", layer_prefix(layer));
        let Ok(FixedLinear::Nvfp4(Nvfp4Weight {
            weight: source,
            sd4: false,
        })) = weights.linear(&name)
        else {
            continue;
        };
        if source.bytes != plain {
            continue;
        }
        jobs.push(PadJob {
            layer,
            source,
            target_offset: total,
            target_bytes,
        });
        total += target_bytes.next_multiple_of(ARENA_ALIGNMENT);
    }
    (jobs, total)
}

/// The launches that widen `jobs` into the region at `target` (`MoeOps.nvfp4PadK`), in order. Refuses a width the
/// kernel cannot take.
pub fn pad_launches(
    jobs: &[PadJob],
    target: DevicePtr,
    hidden: u32,
    width: u32,
    padded: u32,
) -> Result<Vec<Launch>, FlashError> {
    jobs.iter()
        .map(|job| {
            nvfp4_pad_k(
                job.source.address,
                target.offset(job.target_offset),
                hidden,
                width,
                padded,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
