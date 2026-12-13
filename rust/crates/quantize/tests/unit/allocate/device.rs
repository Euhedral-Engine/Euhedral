use euhedral_inference_settings::load_for_tool;

use super::*;

fn device(sources: &[(QuantOption, &str)]) -> Device {
    Device {
        settings: load_for_tool(&[], &|_| None).unwrap(),
        library: PathBuf::from("library"),
        base: QuantOption::Trellis3_0,
        sources: sources
            .iter()
            .map(|(option, path)| (*option, PathBuf::from(path)))
            .collect(),
        references: Vec::new(),
        batch: 1,
        rows: 1,
        draft_depth: Some(4),
        chunks: 1,
    }
}

fn allocation(choices: &[(&str, QuantOption)]) -> Allocation {
    Allocation::new(
        choices
            .iter()
            .map(|(object, option)| ((*object).to_owned(), *option))
            .collect(),
    )
}

#[test]
fn a_composite_replaces_only_what_leaves_the_base_each_from_its_own_source() {
    let device = device(&[
        (QuantOption::Trellis3_0, "base.edrl"),
        (QuantOption::Nvfp4, "nvfp4.edrl"),
    ]);
    let composite = device
        .composite(&allocation(&[
            ("a", QuantOption::Nvfp4),
            ("b", QuantOption::Trellis3_0),
            ("c", QuantOption::Nvfp4),
        ]))
        .unwrap();
    assert_eq!(composite.draft_depth, Some(4));
    assert_eq!(
        composite.replacements.len(),
        1,
        "the base's own objects are not replaced"
    );
    assert_eq!(composite.replacements[0].source, PathBuf::from("nvfp4.edrl"));
    assert_eq!(composite.replacements[0].objects, ["a", "c"]);
    let pure = device
        .composite(&allocation(&[("a", QuantOption::Trellis3_0)]))
        .unwrap();
    assert!(pure.replacements.is_empty());
}

#[test]
fn an_object_on_an_option_without_a_source_is_refused_naming_both() {
    let device = device(&[(QuantOption::Trellis3_0, "base.edrl")]);
    let refusal = device
        .composite(&allocation(&[("layer/3/down", QuantOption::Nvfp4)]))
        .err()
        .unwrap();
    assert!(
        refusal.contains("layer/3/down") && refusal.contains("nvfp4"),
        "{refusal}"
    );
}
