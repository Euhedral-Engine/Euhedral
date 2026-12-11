//! The merge of tensor tables: the objects a replacement names, with their companions, come from its table, in the
//! base's order, and what cannot be merged is refused by name.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test file: a failed unwrap is the failure"
)]

use std::path::Path;

use euhedral_inference_edrl::{
    ComposedTable, TableReplacement, TensorDataType, TensorEntry, TensorTable, WeightFormat, WeightLayout,
    companion_name, compose_tables,
};

const OBJECT: &str = "text/layers/0/mlp/down";
const OTHER: &str = "text/layers/1/mlp/down";

fn nvfp4(name: &str, shape: Vec<u64>, offset: u64) -> TensorEntry {
    TensorEntry::new(
        name,
        shape,
        TensorDataType::Uint8,
        WeightFormat::Nvfp4,
        WeightLayout::RowSplitK128V1,
        offset,
        100,
    )
}

/// A trellis object of 128 input and 64 output features, with its three companions.
fn trellis(name: &str, offset: u64) -> [TensorEntry; 4] {
    let companion = |suffix: &str, dtype, format| {
        TensorEntry::new(
            companion_name(name, suffix),
            vec![1, 64],
            dtype,
            format,
            WeightLayout::ContiguousLeV1,
            offset + 10,
            8,
        )
    };
    [
        TensorEntry::new(
            name,
            vec![8, 4, 48],
            TensorDataType::Uint8,
            WeightFormat::Trellis,
            WeightLayout::TrellisTile16V1,
            offset,
            10,
        ),
        companion(".suh", TensorDataType::Fp16, WeightFormat::Fp16),
        companion(".svh", TensorDataType::Fp16, WeightFormat::Fp16),
        companion(".segments", TensorDataType::Int32, WeightFormat::I32),
    ]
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

fn objects(names: &[&str]) -> Vec<String> {
    names.iter().map(ToString::to_string).collect()
}

fn names(composed: &ComposedTable) -> Vec<&str> {
    composed.table.entries().iter().map(TensorEntry::name).collect()
}

fn taking<'a>(source: &'a Path, table: &'a TensorTable, objects: &'a [String]) -> TableReplacement<'a> {
    TableReplacement { source, table, objects }
}

/// The refusal of taking `chosen` from `source` into `base`.
fn refusal(base: &TensorTable, source: TensorTable, chosen: &[&str]) -> String {
    let chosen = objects(chosen);
    compose_tables(base, &[taking(Path::new("source.edrl"), &source, &chosen)])
        .unwrap_err()
        .to_string()
}

#[test]
fn a_chosen_object_and_its_companions_come_from_the_source_in_the_base_order() {
    let base = table([
        nvfp4(OBJECT, vec![64, 128], 4096),
        norm(8192),
        nvfp4(OTHER, vec![64, 128], 12288),
    ]);
    let source = table(trellis(OBJECT, 0).into_iter().chain([norm(900)]));
    let chosen = objects(&[OBJECT]);
    let composed = compose_tables(&base, &[taking(Path::new("source.edrl"), &source, &chosen)]).unwrap();
    assert_eq!(
        names(&composed),
        [
            OBJECT,
            "text/layers/0/mlp/down.suh",
            "text/layers/0/mlp/down.svh",
            "text/layers/0/mlp/down.segments",
            "text/final_norm",
            OTHER,
        ]
    );
    let taken = composed.table.get(OBJECT).unwrap();
    assert_eq!((taken.format(), taken.offset()), (WeightFormat::Trellis, 0));
    assert_eq!(
        composed.table.get("text/final_norm").unwrap().offset(),
        8192,
        "the base's norm stays"
    );
    assert_eq!(composed.table.get(OTHER).unwrap().offset(), 12288);
    let mut marked: Vec<(&str, usize)> = composed
        .source_of
        .iter()
        .map(|(name, index)| (name.as_str(), *index))
        .collect();
    marked.sort_unstable();
    assert_eq!(
        marked,
        [
            (OBJECT, 1),
            ("text/layers/0/mlp/down.segments", 1),
            ("text/layers/0/mlp/down.suh", 1),
            ("text/layers/0/mlp/down.svh", 1),
        ]
    );
}

#[test]
fn the_companions_of_a_replaced_object_are_dropped_when_the_source_has_none() {
    let base = table(trellis(OBJECT, 0).into_iter().chain([norm(8192)]));
    let source = table([nvfp4(OBJECT, vec![64, 128], 4096)]);
    let chosen = objects(&[OBJECT]);
    let composed = compose_tables(&base, &[taking(Path::new("source.edrl"), &source, &chosen)]).unwrap();
    assert_eq!(names(&composed), [OBJECT, "text/final_norm"]);
    assert_eq!(composed.table.get(OBJECT).unwrap().format(), WeightFormat::Nvfp4);
}

#[test]
fn each_source_marks_its_own_objects() {
    let base = table([nvfp4(OBJECT, vec![64, 128], 4096), nvfp4(OTHER, vec![64, 128], 8192)]);
    let (first, second) = (
        table([nvfp4(OBJECT, vec![64, 128], 1)]),
        table([nvfp4(OTHER, vec![64, 128], 2)]),
    );
    let (first_objects, second_objects) = (objects(&[OBJECT]), objects(&[OTHER]));
    let composed = compose_tables(
        &base,
        &[
            taking(Path::new("a.edrl"), &first, &first_objects),
            taking(Path::new("b.edrl"), &second, &second_objects),
        ],
    )
    .unwrap();
    assert_eq!(composed.source_of.get(OBJECT), Some(&1));
    assert_eq!(composed.source_of.get(OTHER), Some(&2));
    assert_eq!(composed.table.get(OBJECT).unwrap().offset(), 1);
    assert_eq!(composed.table.get(OTHER).unwrap().offset(), 2);
}

#[test]
fn an_object_the_base_keeps_is_left_unmarked() {
    let base = table([nvfp4(OBJECT, vec![64, 128], 4096), nvfp4(OTHER, vec![64, 128], 8192)]);
    let source = table([nvfp4(OBJECT, vec![64, 128], 1)]);
    let chosen = objects(&[OBJECT]);
    let composed = compose_tables(&base, &[taking(Path::new("source.edrl"), &source, &chosen)]).unwrap();
    assert!(!composed.source_of.contains_key(OTHER));
}

#[test]
fn no_replacement_leaves_the_base_as_it_is() {
    let base = table([nvfp4(OBJECT, vec![64, 128], 4096), norm(8192)]);
    let composed = compose_tables(&base, &[]).unwrap();
    assert_eq!(names(&composed), [OBJECT, "text/final_norm"]);
    assert!(composed.source_of.is_empty());
}

#[test]
fn a_source_of_another_shape_is_refused_naming_the_object_and_both_shapes() {
    let base = table([nvfp4(OBJECT, vec![64, 128], 4096)]);
    let wide = table([nvfp4(OBJECT, vec![64, 256], 0)]);
    let message = refusal(&base, wide, &[OBJECT]);
    assert!(
        message.contains(OBJECT) && message.contains("[64, 256]") && message.contains("[64, 128]"),
        "{message}"
    );
}

#[test]
fn a_trellis_source_is_compared_by_its_logical_shape() {
    let base = table([nvfp4(OBJECT, vec![64, 128], 4096)]);
    let mut other_features = trellis(OBJECT, 0);
    // 64 input and 64 output features.
    other_features[0] = TensorEntry::new(
        OBJECT,
        vec![4, 4, 48],
        TensorDataType::Uint8,
        WeightFormat::Trellis,
        WeightLayout::TrellisTile16V1,
        0,
        10,
    );
    let message = refusal(&base, table(other_features), &[OBJECT]);
    assert!(
        message.contains(OBJECT) && message.contains("[64, 64]") && message.contains("[64, 128]"),
        "{message}"
    );
}

#[test]
fn an_unknown_object_and_one_the_source_lacks_are_refused_by_name() {
    let base = table([nvfp4(OBJECT, vec![64, 128], 4096)]);
    let unknown = refusal(&base, table([nvfp4(OTHER, vec![64, 128], 0)]), &[OTHER]);
    assert!(
        unknown.contains("unknown object") && unknown.contains(OTHER),
        "{unknown}"
    );
    let lacking = refusal(&base, table([nvfp4(OTHER, vec![64, 128], 0)]), &[OBJECT]);
    assert!(
        lacking.contains("source.edrl has no object") && lacking.contains(OBJECT),
        "{lacking}"
    );
}

#[test]
fn an_object_named_twice_or_by_two_sources_is_refused() {
    let base = table([nvfp4(OBJECT, vec![64, 128], 4096)]);
    let twice = refusal(&base, table([nvfp4(OBJECT, vec![64, 128], 0)]), &[OBJECT, OBJECT]);
    assert!(twice.contains("more than one") && twice.contains(OBJECT), "{twice}");
    let (first, second) = (
        table([nvfp4(OBJECT, vec![64, 128], 0)]),
        table([nvfp4(OBJECT, vec![64, 128], 1)]),
    );
    let chosen = objects(&[OBJECT]);
    let refused = compose_tables(
        &base,
        &[
            taking(Path::new("a.edrl"), &first, &chosen),
            taking(Path::new("b.edrl"), &second, &chosen),
        ],
    )
    .unwrap_err()
    .to_string();
    assert!(refused.contains("more than one"), "{refused}");
}

#[test]
fn a_companion_cannot_be_taken_on_its_own() {
    let base = table(trellis(OBJECT, 0));
    let companion = format!("{OBJECT}.suh");
    let message = refusal(&base, table(trellis(OBJECT, 100)), &[&companion]);
    assert!(
        message.contains("companion") && message.contains(&companion),
        "{message}"
    );
}
