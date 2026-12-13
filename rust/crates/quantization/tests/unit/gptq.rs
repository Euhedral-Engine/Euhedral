use std::rc::Rc;

use super::*;
use crate::memory::fake::{FakePool, acquire, claim_of, counts};
use crate::memory::warm;

fn nvfp4() -> Format {
    Format {
        name: "NVFP4".to_string(),
        layout: String::new(),
        group: 16,
        qmin: 0,
        qmax: 0,
        nvfp4: true,
        sd4: false,
    }
}

fn sd4() -> Format {
    Format { sd4: true, ..nvfp4() }
}

fn q3() -> Format {
    Format {
        name: "Q3G64_F16S".to_string(),
        layout: String::new(),
        group: 64,
        qmin: -4,
        qmax: 3,
        nvfp4: false,
        sd4: false,
    }
}

fn object(rows: u64, k: u64, format: Format) -> ObjectShape {
    ObjectShape { rows, k, format }
}

/// 8 rows of 4096: factor 2 x 16K and 4K; scales 4K; its slice 64K of codes, 4K of scales, 4 x 16K, and a dead
/// buffer of 4K, 8K or 16K. Needs 4K: 2, 8K: 1, 16K: 5, 64K: 1.
fn a() -> ObjectShape {
    object(8, 4096, nvfp4())
}

/// 1 row of 4096: its slice 8K of codes, 4K of scales. Needs 4K: 2, 8K: 2, 16K: 5.
fn c() -> ObjectShape {
    object(1, 4096, nvfp4())
}

/// 8 rows of 8192: factor 2 x 32K and 4K; its slice 128K of codes, 4K of scales, 4 x 32K, and a dead buffer of 4K
/// to 32K. Needs 4K: 2, 8K: 1, 16K: 1, 32K: 5, 128K: 1.
fn d() -> ObjectShape {
    object(8, 8192, nvfp4())
}

const K4: usize = 4096;
const K8: usize = 8192;
const K16: usize = 16_384;
const K32: usize = 32_768;
const K64: usize = 65_536;
const K128: usize = 131_072;

#[test]
fn an_object_stages_its_factor_its_scales_and_its_slices_with_every_dead_column_class() {
    let needs = lane_staging(&[vec![object(100, 4096, nvfp4())]], 1, 16384).unwrap();
    // Factor: 16384, 16384 and 12 bytes; scales: 4; the slice of 100 rows: 819200, 25600, four of 16384 and a dead
    // buffer of 4K, 8K or 16K.
    assert_eq!(
        counts(&needs),
        vec![(K4, 1), (K8, 1), (K16, 5), (K32, 1), (1_048_576, 1)]
    );
}

#[test]
fn an_object_of_several_slices_stages_the_whole_slice_and_the_last_one() {
    let whole = lane_staging(&[vec![object(8, 4096, nvfp4())]], 1, 8).unwrap();
    let sliced = lane_staging(&[vec![object(20, 4096, nvfp4())]], 1, 8).unwrap();
    // Slices of 8, 8 and 4 rows: the 8 rows' staging, and the tail's 4 rows of codes, one class below.
    let mut expected: Vec<usize> = whole.buffers().chain([K32]).collect();
    expected.sort_unstable();
    assert_eq!(sliced.buffers().collect::<Vec<_>>(), expected);
}

#[test]
fn the_lanes_of_one_layer_hold_the_largest_counts_of_its_objects_together() {
    let needs = lane_staging(&[vec![a(), c(), d()]], 2, 8).unwrap();
    // 4K: 2 + 2; 8K: 2 (c) + 1; 16K: 5 + 5; 32K: 5 (d alone); 64K: 1 (a); 128K: 1 (d).
    assert_eq!(
        counts(&needs),
        vec![(K4, 4), (K8, 3), (K16, 10), (K32, 5), (K64, 1), (K128, 1)]
    );
}

#[test]
fn layers_rounded_one_after_another_need_the_most_any_one_layer_needs() {
    let needs = lane_staging(&[vec![a(), c()], vec![d(), d()]], 2, 8).unwrap();
    // The first layer: 4K 4, 8K 3, 16K 10, 64K 1; the second: 4K 4, 8K 2, 16K 2, 32K 10, 128K 2.
    assert_eq!(
        counts(&needs),
        vec![(K4, 4), (K8, 3), (K16, 10), (K32, 10), (K64, 1), (K128, 2)]
    );
}

#[test]
fn lanes_beyond_a_group_objects_hold_nothing_more() {
    let alone = lane_staging(&[vec![a()]], 3, 8).unwrap();
    assert_eq!(counts(&alone), vec![(K4, 2), (K8, 1), (K16, 5), (K64, 1)]);
    assert_eq!(lane_staging(&[vec![a(), d()]], 0, 8).unwrap(), StagingNeeds::new());
    assert_eq!(lane_staging(&[], 3, 8).unwrap(), StagingNeeds::new());
}

#[test]
fn a_class_only_a_head_in_another_format_takes_is_needed() {
    let alone = lane_staging(&[vec![object(8, 4096, q3())]], 3, 8).unwrap();
    assert_eq!(counts(&alone), vec![(K4, 2), (K8, 1), (K16, 5), (K64, 1)]);
    let with_head = lane_staging(&[vec![object(8, 4096, q3())], vec![d()]], 3, 8).unwrap();
    assert_eq!(
        counts(&with_head),
        vec![(K4, 2), (K8, 1), (K16, 5), (K32, 5), (K64, 1), (K128, 1)]
    );
}

#[test]
fn a_slice_of_no_rows_an_object_too_large_to_stage_and_a_format_of_empty_groups_are_refused() {
    assert!(matches!(lane_staging(&[vec![a()]], 3, 0), Err(MemoryError::Refused(_))));
    assert!(matches!(
        lane_staging(&[vec![object(8, u64::MAX / 4, nvfp4())]], 3, 8),
        Err(MemoryError::Refused(_))
    ));
    let mut format = nvfp4();
    format.group = 0;
    assert!(matches!(
        lane_staging(&[vec![object(8, 4096, format)]], 3, 8),
        Err(MemoryError::Refused(_))
    ));
}

/// Every staging `object` holds in one of its steps: the factor, the tensor scales and each slice, with no dead
/// column or with a dead buffer of each class.
fn held_steps(object: &ObjectShape, slice_rows: u64) -> Vec<Vec<u64>> {
    let k = object.k;
    let mut steps = vec![factor_staging(k).to_vec()];
    if object.format.nvfp4 {
        steps.push(scales_staging(k, object.format.sd4));
    }
    let mut first = 0;
    while first < object.rows {
        let n = (object.rows - first).min(slice_rows);
        for dead in [0, 1, k / 4, k / 2, k] {
            steps.push(round_staging(n, k, &object.format, dead));
        }
        first += n;
    }
    steps
}

/// Calls `hold` with each holding up to `lanes` lanes make at once, each lane at one step of a different object.
fn each_holding(objects: &[Vec<Vec<u64>>], lanes: usize, held: &mut Vec<u64>, hold: &mut impl FnMut(&[u64])) {
    let Some((first, rest)) = objects.split_first().filter(|_| lanes > 0) else {
        return hold(held);
    };
    for step in first {
        let at = held.len();
        held.extend(step);
        each_holding(rest, lanes - 1, held, hold);
        held.truncate(at);
    }
    each_holding(rest, lanes, held, hold);
}

#[test]
fn after_the_warm_every_holding_of_the_lanes_takes_its_buffers_from_the_pool() {
    let (lanes, slice_rows) = (3, 8);
    let groups = vec![
        vec![a(), object(20, 4096, nvfp4()), c(), d()],
        vec![object(20, 4096, q3()), object(8, 8192, q3())],
        vec![object(12, 8192, sd4())],
    ];
    let needs = lane_staging(&groups, lanes, slice_rows).unwrap();
    let (_planner, mut claim) = claim_of(needs.bytes());
    let pool = Rc::new(FakePool::default());
    warm(&needs, &mut claim, |class| acquire(&pool, class)).unwrap();
    let warmed = pool.allocated.borrow().len();

    for group in &groups {
        let steps: Vec<_> = group.iter().map(|object| held_steps(object, slice_rows)).collect();
        each_holding(&steps, lanes, &mut Vec::new(), &mut |held| {
            let loans: Vec<_> = held
                .iter()
                .map(|bytes| acquire(&pool, PinnedPool::class_bytes(*bytes as usize).unwrap()).unwrap())
                .collect();
            assert_eq!(pool.allocated.borrow().len(), warmed, "a holding allocated: {held:?}");
            drop(loans);
        });
    }
}
