use super::*;

const KINDS: [ProjectionKind; 10] = [
    ProjectionKind::GdnQueryKey,
    ProjectionKind::GdnValueZ,
    ProjectionKind::GdnOutput,
    ProjectionKind::GdnA,
    ProjectionKind::GdnB,
    ProjectionKind::AttentionQueryKey,
    ProjectionKind::AttentionGateValue,
    ProjectionKind::AttentionOutput,
    ProjectionKind::MlpGateUp,
    ProjectionKind::MlpDown,
];

fn selected(mask: &str, layer: u32) -> Vec<ProjectionKind> {
    let mask = SingleTermMask::parse(mask).unwrap();
    KINDS.into_iter().filter(|kind| mask.selects(*kind, layer)).collect()
}

#[test]
fn the_default_and_none_select_nothing() {
    assert!(SingleTermMask::default().is_empty());
    assert_eq!(SingleTermMask::parse("none").unwrap(), SingleTermMask::default());
    assert_eq!(selected("none", 3), []);
    assert!(!SingleTermMask::default().selects(ProjectionKind::MlpDown, 0));
}

#[test]
fn a_mask_selects_exactly_the_kinds_and_layers_it_names() {
    use ProjectionKind::*;
    assert_eq!(selected("down", 3), [MlpDown]);
    assert_eq!(selected("gate_up+down", 0), [MlpGateUp, MlpDown]);
    assert_eq!(selected("mlp@22-63", 22), [MlpGateUp, MlpDown]);
    assert_eq!(selected("mlp@22-63", 63), [MlpGateUp, MlpDown]);
    assert_eq!(selected("mlp@22-63", 21), []);
    assert_eq!(selected("mlp@22-63", 64), []);
    assert_eq!(selected("gdn", 0), [GdnQueryKey, GdnValueZ, GdnOutput]);
    assert_eq!(
        selected("attn", 0),
        [AttentionQueryKey, AttentionGateValue, AttentionOutput]
    );
    assert_eq!(selected("gdn_ab", 0), [GdnA, GdnB]);
    assert_eq!(selected("all", 0), KINDS);
    assert_eq!(selected("all@43-63", 42), []);
    assert_eq!(selected("all@43-63", 43), KINDS);
    assert_eq!(selected("down@4-6", 7), []);
    assert_eq!(selected("down@0-1;gate_up@5-5", 5), [MlpGateUp]);
    assert_eq!(selected("down@0-1;gate_up@5-5", 1), [MlpDown]);
    assert_eq!(selected(" gate_up + down @ 2 - 3 ", 3), [MlpGateUp, MlpDown]);
}

#[test]
fn a_mask_that_cannot_be_read_is_refused_with_the_part_at_fault() {
    for (text, part) in [
        ("dwon", "`dwon`"),
        ("down+", "is not a projection kind"),
        ("down@3", "`3`"),
        ("down@a-b", "`a-b`"),
        ("down@5-2", "ends before it starts"),
        ("down@", "not a layer range"),
        ("down@+1-3", "`+1-3`"),
        ("down@1-+3", "`1-+3`"),
        ("down@-1-3", "`-1-3`"),
        ("down;", "empty clause"),
        (";down", "empty clause"),
        ("down;;gate_up", "empty clause"),
        ("", "empty clause"),
    ] {
        let why = SingleTermMask::parse(text).unwrap_err();
        assert!(why.contains(part), "{text}: {why}");
    }
}

#[test]
fn a_mask_is_checked_against_the_layer_count_and_the_linears_the_artifact_has() {
    use ProjectionKind::*;
    let linears: Vec<_> = (0..64)
        .flat_map(|layer| [(MlpGateUp, layer), (MlpDown, layer)])
        .collect();
    let mask = SingleTermMask::parse("mlp@22-63").unwrap();
    assert!(mask.validate(64, &linears).is_ok());
    let why = mask.validate(48, &linears).unwrap_err();
    assert!(
        why.contains("`mlp@22-63`") && why.contains("layer 63") && why.contains("48 layers"),
        "{why}"
    );
    let why = mask.validate(64, &[(MlpDown, 3), (GdnA, 30)]).unwrap_err();
    assert!(
        why.contains("`mlp@22-63`") && why.contains("selects none") && why.contains("2 NVFP4"),
        "{why}"
    );
    let why = mask.validate(64, &[]).unwrap_err();
    assert!(why.contains("selects none") && why.contains("0 NVFP4"), "{why}");
    let why = SingleTermMask::parse("down;gdn_ab")
        .unwrap()
        .validate(64, &linears)
        .unwrap_err();
    assert!(why.contains("the clause `gdn_ab`"), "{why}");
    assert!(
        SingleTermMask::parse("down")
            .unwrap()
            .validate(1, &[(MlpDown, 0)])
            .is_ok()
    );
    let why = SingleTermMask::parse("down@0-4294967295")
        .unwrap()
        .validate(64, &linears)
        .unwrap_err();
    assert!(why.contains("layer 4294967295") && why.contains("64 layers"), "{why}");
    assert!(SingleTermMask::default().validate(0, &[]).is_ok());
}
