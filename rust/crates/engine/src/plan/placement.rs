//! Lane placement: how many lanes the plan's graphs need, and where the path policy puts each stage.
//!
//! A graph of a chain needs one lane; a fan-out needs as many as the stages that can run at once. So the lane count is
//! the width of the widest graph: the most stages no edge orders, which is the size of a largest antichain (Dilworth:
//! the stage count less a largest matching of the ordering). RustEE's `StageGraph` continues a stage on the lane of its
//! path predecessor (`StageGraph.markPaths`: the critical chain of a graph keeps one lane) and, left alone, puts every
//! other branch of a fan-out on a random allowed lane. The plan therefore fixes the lane of each chain of
//! continuations ([`chain_lanes`]) and allows each stage only that lane; [`path_predecessors`] is the rule that forms
//! the chains.

use std::collections::VecDeque;

/// A set of node indices as words.
fn words(len: usize) -> usize {
    len.div_ceil(64)
}

/// below[node]: the nodes before `node` by any chain of `edges`, as a bit set.
fn ordering(edges: &[Vec<usize>]) -> Vec<Vec<u64>> {
    let count = edges.len();
    let mut below: Vec<Vec<u64>> = Vec::with_capacity(count);
    for (node, predecessors) in edges.iter().enumerate() {
        let mut reach = vec![0u64; words(count)];
        for &predecessor in predecessors {
            debug_assert!(predecessor < node, "edges point to earlier nodes");
            for (word, other) in reach.iter_mut().zip(&below[predecessor]) {
                *word |= other;
            }
            reach[predecessor / 64] |= 1 << (predecessor % 64);
        }
        below.push(reach);
    }
    below
}

/// The most stages of a graph that no chain of `edges` orders, where `edges[node]` lists the nodes before `node`
/// (every one a smaller index).
pub(crate) fn fan_out_width(edges: &[Vec<usize>]) -> usize {
    let count = edges.len();
    if count == 0 {
        return 0;
    }
    let below = ordering(edges);
    // The ordering as a bipartite graph: a node on the left matches a node on the right that comes after it.
    let mut after: Vec<Vec<u32>> = vec![Vec::new(); count];
    for (node, reach) in below.iter().enumerate() {
        for (word_index, &word) in reach.iter().enumerate() {
            let mut word = word;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                after[word_index * 64 + bit].push(node as u32);
            }
        }
    }
    count - maximum_matching(&after, count)
}

/// Hopcroft-Karp over `adjacency` (left node to right nodes), both sides of `count` nodes.
fn maximum_matching(adjacency: &[Vec<u32>], count: usize) -> usize {
    const FREE: u32 = u32::MAX;
    let mut left_match = vec![FREE; count];
    let mut right_match = vec![FREE; count];
    let mut distance = vec![0u32; count];
    let mut matched = 0;
    loop {
        // Breadth-first layers from the free left nodes.
        let mut queue: Vec<u32> = Vec::new();
        for left in 0..count {
            if left_match[left] == FREE {
                distance[left] = 0;
                queue.push(left as u32);
            } else {
                distance[left] = FREE;
            }
        }
        let mut found = false;
        let mut head = 0;
        while head < queue.len() {
            let left = queue[head] as usize;
            head += 1;
            for &right in &adjacency[left] {
                let next = right_match[right as usize];
                if next == FREE {
                    found = true;
                } else if distance[next as usize] == FREE {
                    distance[next as usize] = distance[left] + 1;
                    queue.push(next);
                }
            }
        }
        if !found {
            return matched;
        }
        // Depth-first augmenting paths along the layers, with an explicit stack.
        let mut cursor = vec![0usize; count];
        for start in 0..count {
            if left_match[start] != FREE {
                continue;
            }
            let mut path: Vec<u32> = vec![start as u32];
            while let Some(&left) = path.last() {
                let left = left as usize;
                if cursor[left] == adjacency[left].len() {
                    distance[left] = FREE;
                    path.pop();
                    continue;
                }
                let right = adjacency[left][cursor[left]] as usize;
                cursor[left] += 1;
                let next = right_match[right];
                if next == FREE {
                    // Augment along the path: each left node takes the right node it was exploring.
                    let mut take = right;
                    while let Some(left) = path.pop() {
                        let left = left as usize;
                        let previous = left_match[left];
                        left_match[left] = take as u32;
                        right_match[take] = left as u32;
                        take = previous as usize;
                    }
                    matched += 1;
                    break;
                } else if distance[next as usize] == distance[left] + 1 {
                    path.push(next);
                }
            }
        }
    }
}

/// For each stage, the predecessor whose lane it continues under the path policy (`StageGraph.markPaths`): every
/// stage links to the one successor that continues its longest path to a sink (the first listed on ties), so a
/// graph's critical chain keeps one lane and the other successors of a fan-out are left to take lanes of their own.
/// `edges[node]` lists the nodes before `node`.
pub(crate) fn path_predecessors(edges: &[Vec<usize>]) -> Vec<Option<usize>> {
    let count = edges.len();
    // Successors and predecessors in the order the graph lists them: by ascending index.
    let mut successors: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (node, predecessors) in edges.iter().enumerate() {
        for &predecessor in predecessors {
            successors[predecessor].push(node);
        }
    }
    let mut predecessors_of: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (producer, listed) in successors.iter().enumerate() {
        for &successor in listed {
            predecessors_of[successor].push(producer);
        }
    }
    let mut height = vec![0usize; count];
    let mut pending: Vec<usize> = successors.iter().map(Vec::len).collect();
    let mut ready: VecDeque<usize> = (0..count).filter(|&node| pending[node] == 0).collect();
    let mut path = vec![None; count];
    while let Some(stage) = ready.pop_front() {
        let mut next: Option<usize> = None;
        for &successor in &successors[stage] {
            if next.is_none_or(|current| height[successor] > height[current]) {
                next = Some(successor);
            }
        }
        height[stage] = next.map_or(1, |next| height[next] + 1);
        if let Some(next) = next {
            path[next] = Some(stage);
        }
        for &predecessor in &predecessors_of[stage] {
            pending[predecessor] -= 1;
            if pending[predecessor] == 0 {
                ready.push_back(predecessor);
            }
        }
    }
    path
}

/// The lane of each stage: every chain of lane continuations (a stage and those that continue its lane, by
/// `path_predecessors`) has one lane. A root is on lane 0, the home lane; the other chains go in order of their first
/// stage, each on the lowest of the `width` lanes that holds no chain with a stage the chain's stages run beside (no
/// edge orders them), so the branches of a fan-out never share a lane. When every lane holds such a chain (the greedy
/// order needs more than `width`), the chain takes the lane with the fewest stages it runs beside, the lowest on
/// ties: a lane only serialises stages that could overlap. The result is a function of the graph alone.
pub(crate) fn chain_lanes(edges: &[Vec<usize>], width: usize) -> Vec<u16> {
    let count = edges.len();
    let width = width.max(1);
    let path = path_predecessors(edges);
    let below = ordering(edges);
    let ordered = |a: usize, b: usize| below[a][b / 64] >> (b % 64) & 1 == 1 || below[b][a / 64] >> (a % 64) & 1 == 1;
    // Chains by first stage; a stage continues its path predecessor's chain.
    let mut chain_of = vec![0usize; count];
    let mut chains: Vec<Vec<usize>> = Vec::new();
    for stage in 0..count {
        match path[stage] {
            Some(predecessor) => {
                chain_of[stage] = chain_of[predecessor];
                chains[chain_of[stage]].push(stage);
            }
            None => {
                chain_of[stage] = chains.len();
                chains.push(vec![stage]);
            }
        }
    }
    let beside = |chain: &[usize], other: &[usize]| -> usize {
        chain
            .iter()
            .flat_map(|&a| other.iter().filter(move |&&b| a != b && !ordered(a, b)))
            .count()
    };
    let mut chain_lane: Vec<Option<u16>> = vec![None; chains.len()];
    for (index, chain) in chains.iter().enumerate() {
        // The first root is on the home lane; any other root is placed like the chains of a fan-out.
        if index == 0 && edges[chain[0]].is_empty() {
            chain_lane[index] = Some(0);
            continue;
        }
        let mut best: Option<(usize, u16)> = None;
        for lane in 0..width {
            let crowd: usize = chains
                .iter()
                .zip(&chain_lane)
                .filter(|(_, assigned)| **assigned == Some(lane as u16))
                .map(|(other, _)| beside(chain, other))
                .sum();
            if best.is_none_or(|(least, _)| crowd < least) {
                best = Some((crowd, lane as u16));
            }
            if crowd == 0 {
                break;
            }
        }
        debug_assert!(
            best.is_some_and(|(crowd, _)| crowd == 0),
            "the chain starting at stage {} shares a lane with stages it can overlap: {width} lanes are too few",
            chain[0]
        );
        chain_lane[index] = best.map(|(_, lane)| lane);
    }
    chain_of.iter().map(|&chain| chain_lane[chain].unwrap_or(0)).collect()
}

/// The stages that run in one frame: each is a list of consecutive stages (by index) of which every one but the first
/// has the one before it as its only predecessor that no other predecessor already follows, and which the one before
/// it has as its only such successor, on the same lane. An edge from a stage that another predecessor of the same stage
/// follows orders nothing the other does not (the residual stream's join with the layer's start). Such a stage can only
/// start once the one before it was submitted, and nothing else waits for the one before it, so running them one after
/// the other as one submission changes no ordering and gives no worker a hand-off to make. A stage with several
/// successors or predecessors that nothing else orders (a fan-out, a join), or whose neighbour is on another lane,
/// starts a unit of its own, and so does a stage that follows one of `ends`, which closes its unit. `edges[node]` lists
/// the nodes before `node`; `lanes[node]` is its lane.
pub(crate) fn fused_units(edges: &[Vec<usize>], lanes: &[u16], ends: &[bool]) -> Vec<Vec<usize>> {
    let below = ordering(edges);
    let follows = |later: usize, earlier: usize| below[later][earlier / 64] >> (earlier % 64) & 1 == 1;
    let needed: Vec<Vec<usize>> = edges
        .iter()
        .map(|predecessors| {
            predecessors
                .iter()
                .copied()
                .filter(|&predecessor| {
                    !predecessors
                        .iter()
                        .any(|&other| other != predecessor && follows(other, predecessor))
                })
                .collect()
        })
        .collect();
    let mut successors = vec![0usize; edges.len()];
    for predecessors in &needed {
        for &predecessor in predecessors {
            successors[predecessor] += 1;
        }
    }
    let mut units: Vec<Vec<usize>> = Vec::new();
    let mut unit_of = vec![0usize; edges.len()];
    for (node, predecessors) in needed.iter().enumerate() {
        match predecessors.as_slice() {
            [only] if successors[*only] == 1 && lanes[*only] == lanes[node] && !ends[*only] => {
                unit_of[node] = unit_of[*only];
                units[unit_of[node]].push(node);
            }
            _ => {
                unit_of[node] = units.len();
                units.push(vec![node]);
            }
        }
    }
    units
}

#[cfg(test)]
#[path = "../../tests/unit/plan/placement.rs"]
mod tests;
