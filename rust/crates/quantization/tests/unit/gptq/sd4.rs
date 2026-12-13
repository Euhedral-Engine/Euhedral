use super::*;

/// Costs of a tensor whose blocks all have the nearest code `nearest`: a code costs its distance to it, squared.
fn tensor_at(nearest: &[usize], below: usize) -> (Vec<Vec<f64>>, Vec<f64>, Vec<u64>, usize) {
    let mut costs = vec![vec![0.0; CODES]; CODES];
    let mut energy = vec![0.0; CODES];
    let mut counts = vec![0u64; CODES];
    for &o in nearest {
        counts[o] += 1;
        energy[o] = 1.0e6;
        for (c, cost) in costs[o].iter_mut().enumerate() {
            let distance = c as f64 - o as f64;
            *cost = distance * distance;
        }
    }
    (costs, energy, counts, below)
}

#[test]
fn sixteen_nearest_codes_each_get_their_own_entry() {
    let nearest: Vec<usize> = (0..ENTRIES).map(|i| 40 + 3 * i).collect();
    let (costs, energy, counts, below) = tensor_at(&nearest, 6);
    let table = choose(&costs, &energy, &counts, below);
    let expected: Vec<u8> = nearest.iter().map(|&code| code as u8).collect();
    assert_eq!(table.to_vec(), expected);
}

#[test]
fn a_table_is_ascending_and_a_tensor_without_blocks_gets_the_first_choices() {
    let (costs, energy, counts, below) = tensor_at(&[10, 50, 90], 6);
    let table = choose(&costs, &energy, &counts, below);
    assert!(table.windows(2).all(|pair| pair[0] <= pair[1]));
    for code in [10u8, 50, 90] {
        assert!(table.contains(&code), "{code} missing from {table:?}");
    }
    let (costs, energy, counts, below) = tensor_at(&[], 6);
    let table = choose(&costs, &energy, &counts, below);
    assert!(table.windows(2).all(|pair| pair[0] <= pair[1]));
}

#[test]
fn a_scale_far_below_the_nearest_code_is_never_chosen_for_it() {
    // One nearest code, 60: with `below` 6 only codes from 54 up may serve it.
    let (mut costs, energy, counts, below) = tensor_at(&[60], 6);
    // Make the forbidden codes look free: the bound must still keep them out.
    for cost in &mut costs[60][..54] {
        *cost = 0.0;
    }
    let table = choose(&costs, &energy, &counts, below);
    assert!(table.contains(&60), "{table:?}");
}

#[test]
fn a_code_too_far_above_costs_the_energy() {
    let (costs, energy, counts, below) = tensor_at(&[10], 6);
    let bounded = bounds(&costs, &energy, &counts, below);
    assert_eq!(bounded[10][10 + ABOVE], costs[10][10 + ABOVE]);
    assert_eq!(bounded[10][10 + ABOVE + 1], energy[10]);
    assert_eq!(bounded[10][3], f64::INFINITY);
    assert_eq!(bounded[10][4], costs[10][4]);
    assert_eq!(bounded[11][0], 0.0, "a nearest code without blocks costs nothing");
}

#[test]
fn the_program_reaches_the_least_cost_over_every_table_of_a_small_tensor() {
    // Three nearest codes and four entries' worth of freedom would be 127^16 tables; instead check optimality
    // against the best of the tables built from the nearest codes themselves, which cannot be beaten.
    let nearest = [20usize, 70, 100];
    let (costs, energy, counts, below) = tensor_at(&nearest, 6);
    let table = choose(&costs, &energy, &counts, below);
    let total = |entries: &[u8]| -> f64 {
        let bounded = bounds(&costs, &energy, &counts, below);
        nearest
            .iter()
            .map(|&o| {
                entries
                    .iter()
                    .map(|&c| bounded[o][usize::from(c)])
                    .fold(f64::INFINITY, f64::min)
            })
            .sum()
    };
    assert_eq!(total(&table), 0.0, "{table:?}");
}
