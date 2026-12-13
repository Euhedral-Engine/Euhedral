use super::*;

#[test]
fn a_chain_of_single_links_on_one_lane_is_one_unit_and_a_fan_out_or_a_join_is_not() {
    // 0 -> 1 -> 2, then 2 fans out to 3 and 4, which 5 joins, then 5 -> 6.
    let edges = [vec![], vec![0], vec![1], vec![2], vec![2], vec![3, 4], vec![5]];
    let lanes = [0, 0, 0, 0, 1, 0, 0];
    assert_eq!(
        fused_units(&edges, &lanes, &[false; 7]),
        vec![vec![0, 1, 2], vec![3], vec![4], vec![5, 6]]
    );
}

#[test]
fn a_stage_that_ends_a_unit_is_the_last_of_it() {
    let edges = [vec![], vec![0], vec![1], vec![2]];
    assert_eq!(
        fused_units(&edges, &[0; 4], &[false, true, false, false]),
        vec![vec![0, 1], vec![2, 3]]
    );
}

#[test]
fn an_edge_another_predecessor_already_follows_does_not_keep_a_stage_from_its_chain() {
    // 2 also follows 0 directly, as a layer's residual add follows the stream it adds to.
    let edges = [vec![], vec![0], vec![0, 1], vec![2]];
    assert_eq!(fused_units(&edges, &[0, 0, 0, 0], &[false; 4]), vec![vec![0, 1, 2, 3]]);
}

#[test]
fn a_link_to_another_lane_is_not_fused() {
    let edges = [vec![], vec![0], vec![1]];
    assert_eq!(fused_units(&edges, &[0, 0, 1], &[false; 3]), vec![vec![0, 1], vec![2]]);
}

#[test]
fn a_chain_is_one_wide_and_a_fan_out_is_as_wide_as_its_branches() {
    assert_eq!(fan_out_width(&[vec![], vec![0], vec![1], vec![2]]), 1);
    // 0 feeds 1, 2 and 3, which 4 joins.
    assert_eq!(fan_out_width(&[vec![], vec![0], vec![0], vec![0], vec![1, 2, 3]]), 3);
    // Two independent chains of two.
    assert_eq!(fan_out_width(&[vec![], vec![0], vec![], vec![2]]), 2);
    assert_eq!(fan_out_width(&[]), 0);
}

#[test]
fn width_counts_stages_that_a_longer_path_leaves_unordered() {
    // 0 -> 1 -> 2 -> 4 and 0 -> 3 -> 4: 3 runs beside 1 and 2.
    assert_eq!(fan_out_width(&[vec![], vec![0], vec![1], vec![0], vec![2, 3]]), 2);
    // A diamond of diamonds stays as wide as one diamond.
    let edges = [vec![], vec![0], vec![0], vec![1, 2], vec![3], vec![3], vec![4, 5]];
    assert_eq!(fan_out_width(&edges), 2);
}

#[test]
fn the_width_equals_a_brute_force_antichain_on_random_graphs() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..60 {
        let count = 2 + (next() % 11) as usize;
        let edges: Vec<Vec<usize>> = (0..count)
            .map(|node| (0..node).filter(|_| next() % 4 == 0).collect())
            .collect();
        // Reachability by repeated closure.
        let mut related = vec![vec![false; count]; count];
        for (node, predecessors) in edges.iter().enumerate() {
            for &predecessor in predecessors {
                related[predecessor][node] = true;
            }
        }
        for through in 0..count {
            for from in 0..count {
                for to in 0..count {
                    if related[from][through] && related[through][to] {
                        related[from][to] = true;
                    }
                }
            }
        }
        let mut best = 0;
        for subset in 0u32..1 << count {
            let members: Vec<usize> = (0..count).filter(|index| subset >> index & 1 == 1).collect();
            let independent = members
                .iter()
                .all(|&a| members.iter().all(|&b| a == b || !related[a][b]));
            if independent {
                best = best.max(members.len());
            }
        }
        assert_eq!(fan_out_width(&edges), best, "{edges:?}");
    }
}

#[test]
fn the_critical_successor_continues_the_lane_and_the_other_branches_are_left_to_take_lanes() {
    // 0 feeds 1, 2 and 3; 5 joins 4, 2 and 3. 1 -> 4 -> 5 is the longest path from 0.
    let edges = [vec![], vec![0], vec![0], vec![0], vec![1], vec![4, 2, 3]];
    let path = path_predecessors(&edges);
    assert_eq!(
        path[1],
        Some(0),
        "the successor with the longest path continues the root's lane"
    );
    assert_eq!(path[2], None);
    assert_eq!(path[3], None);
    assert_eq!(path[4], Some(1));
    assert_eq!(path[5], Some(4));
}

#[test]
fn of_equal_heights_the_first_listed_and_into_a_join_the_last_visited() {
    // 0 feeds 1 and 2 (equal heights): the first listed, 1, continues. 3 joins 1 and 2: both name it critical, and the
    // one visited last continues it.
    let edges = [vec![], vec![0], vec![0], vec![1, 2]];
    let path = path_predecessors(&edges);
    assert_eq!(path[1], Some(0));
    assert_eq!(path[2], None);
    assert_eq!(
        path[3],
        Some(2),
        "the join continues the last visited of the predecessors that name it"
    );
}

#[test]
fn chains_take_distinct_lanes_beside_each_other_and_reuse_a_lane_once_ordered() {
    // 0 feeds 1, 2 and 3; 5 joins 4, 2 and 3. 1 -> 4 -> 5 is the critical chain.
    let edges = [vec![], vec![0], vec![0], vec![0], vec![1], vec![4, 2, 3]];
    assert_eq!(chain_lanes(&edges, fan_out_width(&edges)), vec![0, 0, 1, 2, 0, 0]);
    // Two diamonds in a row: the join 3 continues branch 2's lane, which 4 follows; 5 is a branch beside 4 and
    // takes lane 0, the lane of the chain 0, 1 that ended before it.
    let edges = [vec![], vec![0], vec![0], vec![1, 2], vec![3], vec![3], vec![4, 5]];
    assert_eq!(chain_lanes(&edges, fan_out_width(&edges)), vec![0, 0, 1, 1, 1, 0, 0]);
    assert_eq!(chain_lanes(&[vec![], vec![0], vec![1]], 1), vec![0, 0, 0]);
}

#[test]
fn roots_after_the_first_take_lanes_of_their_own() {
    // Two unordered roots, each with one stage after it, and a join.
    let edges = [vec![], vec![], vec![0], vec![1], vec![2, 3]];
    let lanes = chain_lanes(&edges, fan_out_width(&edges));
    assert_eq!(lanes[0], 0);
    assert_ne!(lanes[0], lanes[1]);
    assert_eq!(lanes[2], lanes[0]);
    assert_eq!(lanes[3], lanes[1]);
}
