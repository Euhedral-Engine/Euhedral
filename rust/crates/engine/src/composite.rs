//! Weights whose objects come from several artifacts: a base artifact, and for some of its quantized projections an
//! artifact each, taken whole with their companions. The model is loaded from the composite table, each payload read
//! from the file its entry belongs to, so a candidate mix of quantizations runs without a file written for it.

use std::collections::HashMap;
use std::path::PathBuf;

use euhedral_inference_edrl::{
    ComposedTable, TableReplacement, TensorEntry, TensorTable, WeightFormat, compose_tables,
};

use crate::error::EngineError;
use euhedral_inference_model::config::MAX_VERIFIED;
use euhedral_inference_model::config::Speculation;
use euhedral_inference_model::error::PlanError;
use euhedral_inference_model::residency::placement::{Placement, Tier};
use euhedral_inference_model::weights::is_companion;
use euhedral_inference_model::weights::trellis_logical;

/// The objects the choosable projections are named under.
const CHOOSABLE_PREFIX: &str = "text/layers/";

/// Objects taken from one artifact in place of the base's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replacement {
    /// The artifact file the objects (and their companions) are read from.
    pub source: PathBuf,
    /// The quantized linear objects of `text/layers/*` to take from it.
    pub objects: Vec<String>,
}

/// The replacements of a base artifact (`model.artifact`). The default has none, and the model loads from the base
/// alone.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Composite {
    pub replacements: Vec<Replacement>,
    /// The MTP draft depth of the composite. A base that is one quantization becomes a mixed model when it takes an
    /// object of another, and a mixed model must store its depth, so the composite gives it. `None` keeps the base's.
    pub draft_depth: Option<u8>,
}

impl Composite {
    /// Whether the model loads from the base alone.
    pub fn is_empty(&self) -> bool {
        self.draft_depth.is_none() && !self.has_objects()
    }

    /// Whether any object comes from a source.
    pub(crate) fn has_objects(&self) -> bool {
        self.replacements
            .iter()
            .any(|replacement| !replacement.objects.is_empty())
    }
}

fn invalid(why: String) -> EngineError {
    EngineError::Plan(PlanError::Inventory(why))
}

/// Whether `entry` stores a quantized linear object, in any of the quantized formats.
fn is_quantized_linear(entry: &TensorEntry) -> bool {
    match (entry.format(), entry.shape()) {
        (WeightFormat::Trellis, shape) => trellis_logical(shape).is_some(),
        (WeightFormat::Nvfp4 | WeightFormat::Q3G64Fp16 | WeightFormat::Q4G64Fp16 | WeightFormat::Q5G64Fp16, [_, _]) => {
            true
        }
        _ => false,
    }
}

/// The MTP draft depth the composite model runs with: the composite's when it gives one, else the `stored` depth of
/// the base. A depth outside `1..=MAX_VERIFIED` (the most drafts one verification checks), or one for a model with
/// no MTP layer and draft head in `table`, is refused.
pub(crate) fn composed_depth(
    stored: Option<u8>,
    table: &TensorTable,
    composite: &Composite,
) -> Result<Option<u8>, EngineError> {
    let Some(depth) = composite.draft_depth else {
        return Ok(stored);
    };
    if !(1..=MAX_VERIFIED).contains(&usize::from(depth)) {
        return Err(invalid(format!(
            "the composite's draft depth {depth} is outside 1 to {MAX_VERIFIED}"
        )));
    }
    let has = |prefix: &str| table.entries().iter().any(|entry| entry.name().starts_with(prefix));
    if !(has("mtp/") && has("text/draft_head")) {
        return Err(invalid(format!(
            "the composite's draft depth {depth} needs a model with an MTP layer and a draft head, and this one \
             has none"
        )));
    }
    Ok(Some(depth))
}

/// Refuses a composite that gives an MTP draft depth to a model that drafts with DFlash2: the depth would be
/// ignored.
pub(crate) fn refuse_depth_for_dflash2(speculation: Speculation, composite: &Composite) -> Result<(), EngineError> {
    match (composite.draft_depth, speculation) {
        (Some(depth), Speculation::Dflash2) => Err(invalid(format!(
            "the composite's draft depth {depth} is an MTP setting, and this model drafts with DFlash2; remove it or \
             set speculation.mode to mtp"
        ))),
        _ => Ok(()),
    }
}

/// Refuses a plan that holds an object a replacement supplies on the disk tier, which reads the base's file only.
pub(crate) fn refuse_replaced_on_disk(
    placements: &[Placement],
    source_of: &HashMap<String, usize>,
) -> Result<(), EngineError> {
    match placements
        .iter()
        .find(|placement| placement.tier == Tier::Disk && source_of.contains_key(&placement.name))
    {
        Some(placement) => Err(invalid(format!(
            "'{}' comes from another artifact and the plan leaves it in the artifact file, which is read from the \
             base alone; raise the device or host budget so the plan keeps it in memory",
            placement.name
        ))),
        None => Ok(()),
    }
}

/// The composite table: the base's entries in its order, each chosen object (with its companions) replaced by the
/// source's, whose tables are `sources`, one per replacement. Refuses an object that is not a quantized projection of
/// `text/layers/`, and what [`compose_tables`] refuses.
pub(crate) fn compose(
    base: &TensorTable,
    composite: &Composite,
    sources: &[TensorTable],
) -> Result<ComposedTable, EngineError> {
    if sources.len() != composite.replacements.len() {
        return Err(invalid(format!(
            "{} source tables for {} replacements",
            sources.len(),
            composite.replacements.len()
        )));
    }
    for (replacement, table) in composite.replacements.iter().zip(sources) {
        for name in &replacement.objects {
            if !name.starts_with(CHOOSABLE_PREFIX) || is_companion(name) {
                return Err(invalid(format!(
                    "'{name}' is not a projection a composite can take from a source"
                )));
            }
            // An object either table lacks is refused by the merge.
            if let (Some(mine), Some(theirs)) = (base.get(name), table.get(name))
                && !(is_quantized_linear(mine) && is_quantized_linear(theirs))
            {
                return Err(invalid(format!("'{name}' is not a quantized linear object")));
            }
        }
    }
    let replacements: Vec<TableReplacement<'_>> = composite
        .replacements
        .iter()
        .zip(sources)
        .map(|(replacement, table)| TableReplacement {
            source: &replacement.source,
            table,
            objects: &replacement.objects,
        })
        .collect();
    compose_tables(base, &replacements).map_err(|error| invalid(error.to_string()))
}

#[cfg(test)]
#[path = "../tests/unit/composite.rs"]
mod tests;
