//! The merge of several artifacts' tensor tables: a base table in which chosen objects, with their trellis companions,
//! are taken from other artifacts' tables.

use std::collections::{HashMap, HashSet};
use std::iter;
use std::path::Path;

use crate::error::EdrlError;
use crate::format::{TrellisCompanions, WeightFormat, companion_name, trellis_logical};
use crate::table::{TensorEntry, TensorTable};

/// Objects to take from one artifact in place of the base's.
#[derive(Clone, Copy, Debug)]
pub struct TableReplacement<'a> {
    /// The artifact file `table` was read from; it names the artifact in a refusal.
    pub source: &'a Path,
    /// The tensor table of that artifact.
    pub table: &'a TensorTable,
    /// The objects to take: each is replaced in the merge, with its companions, by the entry of `table` of that name.
    pub objects: &'a [String],
}

/// The merged table and which artifact each of its entries comes from.
#[derive(Debug)]
pub struct ComposedTable {
    pub table: TensorTable,
    /// For an entry taken from a replacement, the index of that replacement in the argument of [`compose_tables`] plus
    /// one. An entry that stays the base's has no mark.
    pub source_of: HashMap<String, usize>,
}

/// The shape of `entry` as the object it stores: the logical `[n, k]` of a trellis payload, the stored shape of any
/// other format.
fn logical_shape(entry: &TensorEntry) -> Vec<u64> {
    match (entry.format(), trellis_logical(entry.shape())) {
        (WeightFormat::Trellis, Some((n, k))) => vec![n, k],
        _ => entry.shape().to_vec(),
    }
}

/// The table of `base` in which each object named by a replacement, and its trellis companions, is replaced by the
/// entry of that replacement's table (and its companions there, if it has any). The result keeps the base's order: an
/// object's entries stand where the base's object stood.
///
/// Refuses, naming the object: a companion (an object ends in no companion suffix), an object the base does not hold, one the replacement's table does not hold, one whose
/// logical shape differs between the two tables (both shapes are named), and one named by more than one replacement or
/// twice. A merged table that is not a valid table (a name twice) is refused. Pure: reads only its arguments.
pub fn compose_tables(base: &TensorTable, replacements: &[TableReplacement<'_>]) -> Result<ComposedTable, EdrlError> {
    let mut chosen: HashMap<&str, usize> = HashMap::new();
    for (index, replacement) in replacements.iter().enumerate() {
        for name in replacement.objects {
            let name = name.as_str();
            if TrellisCompanions::SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
                return Err(EdrlError::invalid(format!(
                    "'{name}' is a companion: name its object, which brings its companions"
                )));
            }
            let Some(mine) = base.get(name) else {
                return Err(EdrlError::invalid(format!("unknown object '{name}'")));
            };
            let Some(theirs) = replacement.table.get(name) else {
                return Err(EdrlError::invalid(format!(
                    "{} has no object '{name}'",
                    replacement.source.display()
                )));
            };
            let (want, have) = (logical_shape(mine), logical_shape(theirs));
            if want != have {
                return Err(EdrlError::invalid(format!(
                    "'{name}' has shape {have:?} in {} and {want:?} in the base",
                    replacement.source.display()
                )));
            }
            if chosen.insert(name, index).is_some() {
                return Err(EdrlError::invalid(format!(
                    "'{name}' is taken from more than one source"
                )));
            }
        }
    }
    let replaced: HashSet<String> = chosen
        .keys()
        .flat_map(|name| TrellisCompanions::SUFFIXES.map(|suffix| companion_name(name, suffix)))
        .collect();
    let mut entries = Vec::with_capacity(base.len());
    let mut source_of = HashMap::new();
    for entry in base.entries() {
        let name = entry.name();
        if let Some(&index) = chosen.get(name) {
            let table = replacements[index].table;
            let taken = iter::once(name.to_string())
                .chain(TrellisCompanions::SUFFIXES.map(|suffix| companion_name(name, suffix)))
                .filter_map(|wanted| table.get(&wanted));
            for taken in taken {
                source_of.insert(taken.name().to_string(), index + 1);
                entries.push(taken.clone());
            }
        } else if !replaced.contains(name) {
            entries.push(entry.clone());
        }
    }
    let table = TensorTable::from_entries(entries)?;
    Ok(ComposedTable { table, source_of })
}
