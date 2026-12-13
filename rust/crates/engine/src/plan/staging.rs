//! The staged form of a view: each use of a weight that is held in host memory reads a slot of the staging ring, and
//! a transfer of its own fills the slot first.
//!
//! The uses of a view are numbered in the order of its stage list. Use `u` reads slot `u mod slots`. Its transfer is
//! listed once the slot is free: after the stage that read the slot for use `u - slots`, or at the start for the first
//! `slots` uses. A transfer has no dependency of its own. The slot is a storage ([`super::hazards`]), so the transfer
//! follows the last stage that read the slot, in this view and, through the edges a quantum adds when it starts, in
//! the quantum before; and the stage that reads the weight follows the transfer, which it also lists as a dependency.
//!
//! The first transfers are listed after the view's first stage, which stays the root a quantum enters through.
//!
//! A weight held on disk is staged the same way; its transfer copies from the disk window, not the host arena. The
//! window has a whole multiple of the ring's slots, and the `k`th disk use of staging slot `s` in a view reads window
//! slot `s + slots * (k mod (window / slots))`: the read of one use of a slot runs while the copy of the last one is
//! not done, and slots of the window are shared by no two staging slots.

use std::sync::Arc;

use euhedral_inference_cuda::{DevicePtr, HostWeightsArena};

use super::PlanBuildError;
use super::builder::{Make, Node};
use crate::residency::disk::DiskUse;
use crate::stages::transfer::DiskTier;
use euhedral_inference_model::weights::{Residence, WeightRef};

/// The device slots every staged weight is copied into before it is read: `slots` slots of `slot_bytes` bytes each,
/// one after the other from `base`. A slot starts on an address the weights' formats may read from (the ring's
/// geometry aligns `slot_bytes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingRing {
    pub base: DevicePtr,
    pub slots: usize,
    pub slot_bytes: u64,
}

impl StagingRing {
    /// The address of slot `index`.
    pub fn slot(&self, index: usize) -> DevicePtr {
        debug_assert!(index < self.slots, "slot {index} of {}", self.slots);
        self.base.offset(index as u64 * self.slot_bytes)
    }
}

/// Whether the weight is in host memory or on disk, to be copied to a slot before it is read.
fn is_held(weight: &WeightRef) -> bool {
    matches!(weight.residence, Residence::Host { .. } | Residence::Disk { .. })
}

/// The first weight a view reads that is held off the device (in host memory to be staged, or on disk), in name order.
pub(super) fn first_held(nodes: &[Node]) -> Option<String> {
    nodes
        .iter()
        .flat_map(|node| node.make.weights())
        .filter(|weight| matches!(weight.residence, Residence::Host { .. } | Residence::Disk { .. }))
        .map(|weight| weight.name.clone())
        .min()
}

/// `nodes` with each use of a staged weight reading a slot of `ring`, and the transfers that fill the slots; `None`
/// when no node reads a staged weight, which leaves the view as it is.
pub(super) fn staged(
    nodes: &[Node],
    arena: Option<&Arc<HostWeightsArena>>,
    ring: &StagingRing,
    disk: Option<&Arc<DiskTier>>,
) -> Result<Option<Vec<Node>>, PlanBuildError> {
    // The node of each use, in order.
    let mut uses: Vec<usize> = Vec::new();
    for (index, node) in nodes.iter().enumerate() {
        let weights = node.make.weights();
        for weight in &weights {
            if matches!(weight.residence, Residence::Disk { .. }) && disk.is_none() {
                return Err(PlanBuildError::NoDiskWindow {
                    name: weight.name.clone(),
                });
            }
        }
        let held = weights.iter().filter(|weight| is_held(weight)).count();
        if held == 0 {
            continue;
        }
        // Only a projection read through one pointer is staged; the first stage, the root of the view, reads none.
        match &node.make {
            Make::Linear { .. } if held == 1 && index > 0 => {
                if ring.slots == 0 {
                    return Err(PlanBuildError::NoSlots {
                        name: weights
                            .iter()
                            .find(|weight| is_held(weight))
                            .map(|weight| weight.name.clone())
                            .unwrap_or_default(),
                    });
                }
                uses.push(index);
            }
            _ => {
                let name = weights.iter().find(|weight| is_held(weight));
                return Err(PlanBuildError::NotStageable {
                    name: name.map(|weight| weight.name.clone()).unwrap_or_default(),
                });
            }
        }
    }
    if uses.is_empty() {
        return Ok(None);
    }
    if let Some(tier) = disk {
        let window = tier.geometry().slots;
        if window < ring.slots || !window.is_multiple_of(ring.slots) {
            return Err(PlanBuildError::WindowSlots {
                window,
                staging: ring.slots,
            });
        }
    }
    let total = uses.len();
    let mut result: Vec<Node> = Vec::with_capacity(nodes.len() + total);
    let mut remap: Vec<usize> = Vec::with_capacity(nodes.len());
    let mut transfer_of: Vec<usize> = vec![0; total];
    let mut next_use = 0;
    // How many disk uses each staging slot has had, and the view's disk uses so far.
    let mut disk_uses_of: Vec<usize> = vec![0; ring.slots];
    let mut disk_use = 0;
    let mut emit = |result: &mut Vec<Node>, use_index: usize| -> Result<usize, PlanBuildError> {
        let Make::Linear { weight, .. } = &nodes[uses[use_index]].make else {
            unreachable!("a staged use is a linear");
        };
        if weight.bytes > ring.slot_bytes {
            return Err(PlanBuildError::WeightTooLarge {
                name: weight.name.clone(),
                bytes: weight.bytes,
                slot_bytes: ring.slot_bytes,
            });
        }
        let slot = use_index % ring.slots;
        let make = match weight.residence {
            Residence::Host { offset } => Make::Transfer {
                name: weight.name.clone(),
                source: arena.cloned(),
                offset,
                bytes: weight.bytes,
                slot,
                destination: ring.slot(slot),
            },
            Residence::Disk { file_offset } => {
                let Some(tier) = disk else {
                    return Err(PlanBuildError::NoDiskWindow {
                        name: weight.name.clone(),
                    });
                };
                let window = tier.geometry();
                let window_slot = slot + ring.slots * (disk_uses_of[slot] % (window.slots / ring.slots));
                let use_ = DiskUse {
                    name: weight.name.clone(),
                    file_offset,
                    bytes: weight.bytes,
                    slot: window_slot,
                };
                if use_.bytes == 0 || use_.read_bytes() > window.slot_bytes {
                    return Err(PlanBuildError::ReadTooLarge {
                        name: weight.name.clone(),
                        bytes: use_.read_bytes(),
                        slot_bytes: window.slot_bytes,
                    });
                }
                disk_uses_of[slot] += 1;
                disk_use += 1;
                Make::DiskTransfer {
                    tier: Arc::clone(tier),
                    use_,
                    use_index: disk_use - 1,
                    slot,
                    destination: ring.slot(slot),
                }
            }
            _ => unreachable!("a staged use is held in host memory or on disk"),
        };
        let id = result.len();
        result.push(Node { make, deps: Vec::new() });
        Ok(id)
    };
    for (index, node) in nodes.iter().enumerate() {
        let mut deps: Vec<usize> = node.deps.iter().map(|&dependency| remap[dependency]).collect();
        let make = if uses.get(next_use) == Some(&index) {
            let use_index = next_use;
            next_use += 1;
            let Make::Linear {
                weight,
                input,
                output,
                rows,
                swiglu,
            } = &node.make
            else {
                unreachable!("a staged use is a linear");
            };
            deps.push(transfer_of[use_index]);
            Make::Staged {
                slot: use_index % ring.slots,
                inner: Box::new(Make::Linear {
                    weight: WeightRef {
                        ptr: ring.slot(use_index % ring.slots),
                        ..weight.clone()
                    },
                    input: *input,
                    output: *output,
                    rows: *rows,
                    swiglu: *swiglu,
                }),
            }
        } else {
            node.make.clone()
        };
        remap.push(result.len());
        result.push(Node { make, deps });
        if index == 0 {
            for (use_index, transfer) in transfer_of.iter_mut().enumerate().take(ring.slots) {
                *transfer = emit(&mut result, use_index)?;
            }
        }
        // The slot of this node's use is free again: the transfer of the use `slots` later may be listed.
        if let Some(use_index) = next_use.checked_sub(1)
            && uses[use_index] == index
            && use_index + ring.slots < total
        {
            transfer_of[use_index + ring.slots] = emit(&mut result, use_index + ring.slots)?;
        }
    }
    Ok(Some(result))
}

#[cfg(test)]
#[path = "../../tests/unit/plan/staging.rs"]
mod tests;
