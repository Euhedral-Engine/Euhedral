//! The ordering edges that a single stream used to provide implicitly.
//!
//! Stages run on different lanes, so a lane's order no longer puts a write after the reads and writes of the same
//! storage before it. For every storage, each reader is ordered after the last writer, and each writer after the last
//! writer and every reader since it. The expansion scratch is one more storage per region that each of its stages
//! writes, so the stages of one region take it one after another. An edge that the dependencies already imply
//! transitively is not added.

use crate::plan::buffers::{Access, ring_storage, scratch_storage, slot_storage, storage_count};

/// A set of node indices.
#[derive(Clone, Debug)]
struct Bits {
    words: Vec<u64>,
}

impl Bits {
    fn new(len: usize) -> Bits {
        Bits {
            words: vec![0; len.div_ceil(64)],
        }
    }

    fn set(&mut self, index: usize) {
        self.words[index / 64] |= 1 << (index % 64);
    }

    fn get(&self, index: usize) -> bool {
        self.words[index / 64] >> (index % 64) & 1 == 1
    }

    fn or(&mut self, other: &Bits) {
        for (word, other) in self.words.iter_mut().zip(&other.words) {
            *word |= other;
        }
    }
}

/// The edges of each node: its dependencies, then the producers the storage hazards add (latest first).
///
/// `deps[node]` lists nodes before `node`; `access[node]` what it touches. `regions` is the number of scratch
/// regions and `slots` the number of staging slots, each a storage: a transfer that fills a slot follows the slot's
/// last reader, and a reader follows the transfer.
pub(crate) fn with_hazards(access: &[Access], deps: &[Vec<usize>], regions: usize, slots: usize) -> Vec<Vec<usize>> {
    let count = access.len();
    let storages = storage_count(regions, slots);
    let ring = |slot: usize| ring_storage(regions, slot);
    let mut last_writer: Vec<Option<usize>> = vec![None; storages];
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); storages];
    let mut ancestors: Vec<Bits> = Vec::with_capacity(count);
    let mut ordered: Vec<Vec<usize>> = Vec::with_capacity(count);
    for (node, touched) in access.iter().enumerate() {
        let mut edges: Vec<usize> = Vec::new();
        let mut reach = Bits::new(count);
        for &dependency in &deps[node] {
            if !edges.contains(&dependency) {
                edges.push(dependency);
            }
            reach.or(&ancestors[dependency]);
            reach.set(dependency);
        }
        let mut required: Vec<usize> = Vec::new();
        let reads = touched
            .reads
            .iter()
            .copied()
            .filter_map(slot_storage)
            .chain(touched.slot_read.map(ring));
        let writes = touched
            .writes
            .iter()
            .copied()
            .filter_map(slot_storage)
            .chain(touched.slot_write.map(ring));
        for storage in reads.clone() {
            if let Some(writer) = last_writer[storage] {
                required.push(writer);
            }
        }
        for storage in writes.clone() {
            if let Some(writer) = last_writer[storage] {
                required.push(writer);
            }
            required.extend_from_slice(&readers[storage]);
        }
        if let Some(region) = touched.scratch
            && let Some(writer) = last_writer[scratch_storage(region)]
        {
            required.push(writer);
        }
        // Latest first: an earlier requirement is often already an ancestor of a later one.
        required.sort_unstable();
        required.dedup();
        for &producer in required.iter().rev() {
            if producer == node || reach.get(producer) {
                continue;
            }
            edges.push(producer);
            reach.or(&ancestors[producer]);
            reach.set(producer);
        }
        ancestors.push(reach);
        ordered.push(edges);
        for storage in reads {
            readers[storage].push(node);
        }
        for storage in writes {
            last_writer[storage] = Some(node);
            readers[storage].clear();
        }
        if let Some(region) = touched.scratch {
            last_writer[scratch_storage(region)] = Some(node);
        }
    }
    ordered
}

#[cfg(test)]
#[path = "../../tests/unit/plan/hazards.rs"]
mod tests;
