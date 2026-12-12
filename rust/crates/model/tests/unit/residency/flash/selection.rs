use super::*;

const MIB: u64 = 1 << 20;

fn object(name: &str, mib: u64, rank: usize) -> Movable<'_> {
    Movable {
        name,
        bytes: mib * MIB,
        rank,
        mapped: false,
    }
}

fn names<'a>(movable: &[Movable<'a>], selection: &Selection) -> Vec<&'a str> {
    selection.taken.iter().map(|index| movable[*index].name).collect()
}

#[test]
fn small_objects_and_unranked_groups_never_leave_and_the_rest_leave_in_the_documented_order() {
    assert_eq!(offload_rank(ComponentGroup::Gdn, SMALL_BYTES), None);
    assert_eq!(offload_rank(ComponentGroup::Router, 100 * MIB), None);
    assert_eq!(offload_rank(ComponentGroup::TokenEmbedding, 100 * MIB), None);
    assert_eq!(offload_rank(ComponentGroup::Mtp, 100 * MIB), None);
    let ranks: Vec<_> = [
        ComponentGroup::FixedText,
        ComponentGroup::OutputHead,
        ComponentGroup::SharedExpert,
        ComponentGroup::Qsa,
        ComponentGroup::Gdn,
        ComponentGroup::HyperConnection,
    ]
    .iter()
    .map(|group| offload_rank(*group, SMALL_BYTES + 1))
    .collect();
    assert_eq!(ranks, (0..6).map(Some).collect::<Vec<_>>());
    assert!(read_in_place(ComponentGroup::OutputHead));
    assert!(!read_in_place(ComponentGroup::Gdn));
}

#[test]
fn nothing_is_selected_for_zero_bytes() {
    let movable = [object("a", 8, 0)];
    assert_eq!(select(&movable, 0), Selection::default());
}

#[test]
fn a_lower_rank_leaves_first_and_a_smaller_family_before_a_larger_one_in_its_rank() {
    let movable = [
        object("text/layers/0/big", 10, 1),
        object("text/layers/1/big", 10, 1),
        object("text/layers/0/small", 6, 1),
        object("text/layers/1/small", 6, 1),
        object("text/head", 20, 0),
    ];
    // Rank 0 first (20 MiB), then the 6 MiB family whole (12 MiB): 32 MiB asked, 32 taken.
    let selection = select(&movable, 32 * MIB);
    assert_eq!(
        names(&movable, &selection),
        ["text/head", "text/layers/0/small", "text/layers/1/small"]
    );
    assert_eq!(selection.staged_bytes, 32 * MIB);
    assert_eq!(selection.staged_max, 20 * MIB);
}

#[test]
fn the_last_family_gives_layers_spread_evenly_not_the_first_ones() {
    let owned: Vec<String> = (0..8).map(|layer| format!("text/layers/{layer}/proj")).collect();
    let movable: Vec<Movable<'_>> = owned.iter().map(|name| object(name, 5, 0)).collect();
    // 12 MiB asked of 5 MiB layers: three of eight, at layers 0, 2 and 5.
    let selection = select(&movable, 12 * MIB);
    assert_eq!(selection.taken, [0, 2, 5]);
}

#[test]
fn objects_read_in_place_count_as_mapped_and_need_no_staging_slot() {
    let movable = [Movable {
        name: "text/output_head",
        bytes: 30 * MIB,
        rank: 1,
        mapped: true,
    }];
    let selection = select(&movable, MIB);
    assert_eq!(
        (selection.mapped_bytes, selection.staged_bytes, selection.staged_max),
        (30 * MIB, 0, 0)
    );
}

#[test]
fn asking_for_more_than_there_is_takes_everything() {
    let movable = [object("a", 5, 0), object("b", 7, 3)];
    let selection = select(&movable, 1 << 40);
    assert_eq!(selection.taken.len(), 2);
    assert_eq!(selection.staged_bytes, 12 * MIB);
}

#[test]
fn only_the_layer_segment_of_a_name_is_the_family() {
    assert_eq!(family("text/layers/12/gdn/qkv"), "text/layers/*/gdn/qkv");
    assert_eq!(family("text/layers/x/gdn"), "text/layers/x/gdn");
    assert_eq!(family("text/output_head"), "text/output_head");
}

#[test]
fn a_family_whose_first_object_is_empty_is_still_selected_without_dividing_by_its_size() {
    let movable = [object("a/layers/0/w", 0, 0), object("a/layers/1/w", 8, 0)];
    let selection = select(&movable, MIB);
    assert_eq!(names(&movable, &selection), ["a/layers/0/w", "a/layers/1/w"]);
}
