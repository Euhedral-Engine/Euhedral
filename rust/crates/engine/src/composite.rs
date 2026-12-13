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
mod tests {
    use euhedral_inference_edrl::{TensorDataType, WeightLayout};

    use super::*;
    use euhedral_inference_model::residency::placement::PlacementSource;

    const OBJECT: &str = "text/layers/0/mlp/down";
    const OTHER: &str = "text/layers/1/mlp/down";

    fn nvfp4(name: &str, offset: u64) -> TensorEntry {
        TensorEntry::new(
            name,
            vec![64, 128],
            TensorDataType::Uint8,
            WeightFormat::Nvfp4,
            WeightLayout::RowSplitK128V1,
            offset,
            100,
        )
    }

    fn norm(offset: u64) -> TensorEntry {
        TensorEntry::new(
            "text/final_norm",
            vec![64],
            TensorDataType::Bf16,
            WeightFormat::Bf16,
            WeightLayout::ContiguousLeV1,
            offset,
            128,
        )
    }

    fn table(entries: impl IntoIterator<Item = TensorEntry>) -> TensorTable {
        TensorTable::from_entries(entries.into_iter().collect()).unwrap()
    }

    fn take(objects: &[&str]) -> Composite {
        Composite {
            replacements: vec![Replacement {
                source: PathBuf::from("source.edrl"),
                objects: objects.iter().map(ToString::to_string).collect(),
            }],
            draft_depth: None,
        }
    }

    fn refusal(base: &TensorTable, composite: &Composite, source: TensorTable) -> String {
        compose(base, composite, &[source]).unwrap_err().to_string()
    }

    #[test]
    fn only_quantized_projections_of_the_layers_can_be_taken() {
        let base = table([nvfp4(OBJECT, 4096), norm(8192), nvfp4("mtp/layer/mlp/down", 12288)]);
        let source = || table([nvfp4(OBJECT, 0), norm(0), nvfp4("mtp/layer/mlp/down", 0)]);
        for name in ["text/final_norm", "mtp/layer/mlp/down", "text/layers/0/mlp/down.suh"] {
            assert!(refusal(&base, &take(&[name]), source()).contains(name), "{name}");
        }
        let layer_norm = TensorEntry::new(
            "text/layers/0/input_norm",
            vec![64],
            TensorDataType::Bf16,
            WeightFormat::Bf16,
            WeightLayout::ContiguousLeV1,
            0,
            128,
        );
        let base = table([layer_norm.clone()]);
        assert!(refusal(&base, &take(&["text/layers/0/input_norm"]), table([layer_norm])).contains("not a quantized"));
    }

    #[test]
    fn a_composite_without_objects_or_a_depth_is_empty() {
        assert!(Composite::default().is_empty());
        assert!(take(&[]).is_empty());
        assert!(!take(&[OBJECT]).is_empty());
        let depth_only = Composite {
            draft_depth: Some(3),
            ..take(&[])
        };
        assert!(!depth_only.is_empty());
        assert!(!depth_only.has_objects());
    }

    fn entry_named(name: &str) -> TensorEntry {
        TensorEntry::new(
            name,
            vec![64],
            TensorDataType::Bf16,
            WeightFormat::Bf16,
            WeightLayout::ContiguousLeV1,
            0,
            128,
        )
    }

    #[test]
    fn the_composites_depth_replaces_the_bases_and_is_checked() {
        let with_mtp = table([entry_named("mtp/fc"), entry_named("text/draft_head"), norm(4096)]);
        let without = table([norm(0)]);
        let depth = |depth: Option<u8>| Composite {
            draft_depth: depth,
            ..take(&[OBJECT])
        };
        assert_eq!(composed_depth(Some(2), &with_mtp, &depth(None)).unwrap(), Some(2));
        assert_eq!(composed_depth(None, &without, &depth(None)).unwrap(), None);
        assert_eq!(composed_depth(Some(2), &with_mtp, &depth(Some(4))).unwrap(), Some(4));
        assert_eq!(composed_depth(None, &with_mtp, &depth(Some(1))).unwrap(), Some(1));
        assert_eq!(
            composed_depth(None, &with_mtp, &depth(Some(MAX_VERIFIED as u8))).unwrap(),
            Some(7)
        );
        let zero = composed_depth(None, &with_mtp, &depth(Some(0)))
            .unwrap_err()
            .to_string();
        assert!(zero.contains("depth 0"), "{zero}");
        let over = composed_depth(None, &with_mtp, &depth(Some(MAX_VERIFIED as u8 + 1)))
            .unwrap_err()
            .to_string();
        assert!(over.contains("outside"), "{over}");
        let none = composed_depth(None, &without, &depth(Some(3))).unwrap_err().to_string();
        assert!(none.contains("MTP"), "{none}");
        let half = table([entry_named("mtp/fc"), norm(4096)]);
        assert!(composed_depth(None, &half, &depth(Some(3))).is_err());
        let head_only = table([entry_named("text/draft_head"), norm(4096)]);
        assert!(composed_depth(None, &head_only, &depth(Some(3))).is_err());
    }

    #[test]
    fn a_composite_depth_is_refused_when_the_model_drafts_with_dflash2() {
        let with = Composite {
            draft_depth: Some(3),
            ..Composite::default()
        };
        let refusal = refuse_depth_for_dflash2(Speculation::Dflash2, &with)
            .unwrap_err()
            .to_string();
        assert!(
            refusal.contains("draft depth 3") && refusal.contains("DFlash2"),
            "{refusal}"
        );
        refuse_depth_for_dflash2(Speculation::Mtp, &with).unwrap();
        refuse_depth_for_dflash2(Speculation::Dflash2, &Composite::default()).unwrap();
    }

    #[test]
    fn the_group_quantized_formats_are_compared_by_their_stored_features() {
        let group = |name: &str, shape: Vec<u64>| {
            TensorEntry::new(
                name,
                shape,
                TensorDataType::Uint8,
                WeightFormat::Q4G64Fp16,
                WeightLayout::ContiguousLeV1,
                0,
                0,
            )
        };
        let base = table([group(OBJECT, vec![64, 128])]);
        assert!(compose(&base, &take(&[OBJECT]), &[table([group(OBJECT, vec![64, 128])])]).is_ok());
        assert!(refusal(&base, &take(&[OBJECT]), table([group(OBJECT, vec![64, 256])])).contains(OBJECT));
    }

    fn placed(name: &str, tier: Tier) -> Placement {
        Placement {
            name: name.to_string(),
            source: PlacementSource::Object,
            shape: vec![64],
            dtype: TensorDataType::Bf16,
            format: WeightFormat::Bf16,
            layout: WeightLayout::ContiguousLeV1,
            file_offset: 0,
            bytes: 128,
            offset: 0,
            tier,
        }
    }

    #[test]
    fn a_replaced_object_on_the_disk_tier_is_refused_by_name_and_other_objects_are_not() {
        let source_of = HashMap::from([(OBJECT.to_string(), 1)]);
        let plan = [
            placed(OTHER, Tier::Disk),
            placed("text/final_norm", Tier::Device),
            placed(OBJECT, Tier::Host { offset: 0 }),
        ];
        assert!(refuse_replaced_on_disk(&plan, &source_of).is_ok());
        let plan = [placed(OTHER, Tier::Disk), placed(OBJECT, Tier::Disk)];
        let refused = refuse_replaced_on_disk(&plan, &source_of).unwrap_err().to_string();
        assert!(refused.contains(OBJECT) && !refused.contains(OTHER), "{refused}");
        assert!(refuse_replaced_on_disk(&plan, &HashMap::new()).is_ok());
    }
}
