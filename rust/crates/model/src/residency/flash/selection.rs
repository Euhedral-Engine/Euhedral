//! Which fixed objects leave the device when the minimum expert cache needs the room (`Priority`, `select`).
//!
//! A byte of any fixed weight is read on every token, so each byte moved to the host costs the same bus time: the order
//! follows the device-residency priority, and within a rank the plan moves the fewest and smallest tensors. Routers,
//! norms and every object of at most [`SMALL_BYTES`] never leave: they are tiny and read first in each layer. The
//! output head is the one big matrix read in place from mapped host memory instead of staged, since a staging slot
//! would have to hold all of it.

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use euhedral_inference_edrl::ComponentGroup;

/// Objects of at most this many bytes are always device resident.
pub const SMALL_BYTES: u64 = 4 << 20;

/// The groups in the order they leave the device: index 0 first.
const OFFLOAD_ORDER: [ComponentGroup; 6] = [
    ComponentGroup::FixedText,
    ComponentGroup::OutputHead,
    ComponentGroup::SharedExpert,
    ComponentGroup::Qsa,
    ComponentGroup::Gdn,
    ComponentGroup::HyperConnection,
];

/// The rank at which an object of `group` and `bytes` may leave the device (0 first), or `None` when it never does.
pub fn offload_rank(group: ComponentGroup, bytes: u64) -> Option<usize> {
    if bytes <= SMALL_BYTES {
        return None;
    }
    OFFLOAD_ORDER.iter().position(|candidate| *candidate == group)
}

/// Whether an object of `group` that leaves the device is read in place (mapped) rather than staged.
pub fn read_in_place(group: ComponentGroup) -> bool {
    group == ComponentGroup::OutputHead
}

/// An object that may leave the device. It holds bytes: an object of none frees nothing, so none is built.
#[derive(Clone, Copy, Debug)]
pub struct Movable<'a> {
    pub name: &'a str,
    bytes: NonZeroU64,
    pub rank: usize,
    /// Read in place from pinned host memory once moved, instead of staged.
    pub mapped: bool,
}

impl<'a> Movable<'a> {
    /// The object, or `None` for one of no bytes.
    pub fn new(name: &'a str, bytes: u64, rank: usize, mapped: bool) -> Option<Movable<'a>> {
        Some(Movable {
            name,
            bytes: NonZeroU64::new(bytes)?,
            rank,
            mapped,
        })
    }

    pub fn bytes(&self) -> u64 {
        self.bytes.get()
    }
}

/// The objects chosen to leave the device, with the sums the plan needs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    /// Indices into the movable objects given, in the order they were taken.
    pub taken: Vec<usize>,
    pub staged_bytes: u64,
    /// The largest staged object: what a staging slot must hold.
    pub staged_max: u64,
    pub mapped_bytes: u64,
}

/// `name` with the layer index of its first `/layers/<n>/` replaced by `*`: the family a per-layer object belongs to.
fn family(name: &str) -> String {
    const MARK: &str = "/layers/";
    let Some(at) = name.find(MARK) else {
        return name.to_owned();
    };
    let digits = name[at + MARK.len()..].bytes().take_while(u8::is_ascii_digit).count();
    let after = at + MARK.len() + digits;
    if digits == 0 || name.as_bytes().get(after) != Some(&b'/') {
        return name.to_owned();
    }
    format!("{}*{}", &name[..at + MARK.len()], &name[after..])
}

/// At least `bytes` of `movable` objects (or all of them), in rank order. Within a rank, whole families (the same
/// object in every layer) go smallest tensor first, and the last family takes layers spread evenly, so that transfers
/// interleave with resident work and the staging ring holds the smallest possible tensor.
pub fn select(movable: &[Movable<'_>], bytes: u64) -> Selection {
    let mut selection = Selection::default();
    if bytes == 0 {
        return selection;
    }
    let mut ranks: BTreeMap<usize, BTreeMap<String, Vec<usize>>> = BTreeMap::new();
    for (index, object) in movable.iter().enumerate() {
        ranks
            .entry(object.rank)
            .or_default()
            .entry(family(object.name))
            .or_default()
            .push(index);
    }
    let mut remaining = bytes;
    for families in ranks.into_values() {
        let mut ordered: Vec<(String, Vec<usize>)> = families.into_iter().collect();
        // The map's order is the name's: a stable sort by size leaves equal sizes in name order.
        ordered.sort_by_key(|(_, members)| movable[members[0]].bytes());
        for (_, members) in ordered {
            let family_bytes: u64 = members.iter().map(|index| movable[*index].bytes()).sum();
            let take: Vec<usize> = if family_bytes <= remaining {
                members
            } else {
                let size = movable[members[0]].bytes.get();
                let count = members.len().min(remaining.div_ceil(size) as usize);
                (0..count).map(|slot| members[slot * members.len() / count]).collect()
            };
            for index in take {
                let object = &movable[index];
                selection.taken.push(index);
                remaining = remaining.saturating_sub(object.bytes());
                if object.mapped {
                    selection.mapped_bytes += object.bytes();
                } else {
                    selection.staged_bytes += object.bytes();
                    selection.staged_max = selection.staged_max.max(object.bytes());
                }
            }
            if remaining == 0 {
                return selection;
            }
        }
    }
    selection
}

#[cfg(test)]
#[path = "../../../tests/unit/residency/flash/selection.rs"]
mod tests;
