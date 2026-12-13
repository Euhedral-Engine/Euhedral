use super::*;

#[test]
fn the_signs_follow_the_generator_one_bit_at_a_time() {
    let mut random = SplittableRandom::new(0);
    let drawn: Vec<bool> = {
        let mut again = SplittableRandom::new(0);
        (0..40).map(|_| again.next_boolean()).collect()
    };
    let signs = signs(&mut random, 40);
    for (sign, bit) in signs.iter().zip(&drawn) {
        assert_eq!(*sign, if *bit { 1.0 } else { -1.0 });
    }
    assert!(
        signs.contains(&1.0) && signs.contains(&-1.0),
        "a fair generator gives both"
    );
}

#[test]
fn the_input_signs_are_drawn_before_the_output_signs() {
    let mut random = SplittableRandom::new(7);
    let first = signs(&mut random, 128);
    let second = signs(&mut random, 64);
    let mut together = SplittableRandom::new(7);
    let all = signs(&mut together, 192);
    assert_eq!(&all[..128], &first[..]);
    assert_eq!(&all[128..], &second[..]);
}

#[test]
fn the_diagonal_wraps_and_the_extremes_are_the_hottest_and_coldest_tiles() {
    let (tiles_k, tiles_n) = (8usize, 4usize);
    let energy: Vec<f32> = (0..tiles_k * tiles_n).map(|i| ((i * 7) % 32) as f32).collect();
    let samples = sample_tiles(tiles_k, tiles_n, &energy);
    assert_eq!(samples.count(), sample_count(tiles_k, tiles_n));
    // eight diagonal rows of three, then 8 high and 8 low (a grid of 32 tiles holds at most 16 of each)
    assert_eq!(samples.count(), 8 * 3 + 2 * 8);
    for i in 0..8usize {
        for j in 0..3usize {
            assert_eq!(samples.tile_k[i * 3 + j], (i % tiles_k) as i32);
            assert_eq!(samples.tile_n[i * 3 + j], ((i + j) % tiles_n) as i32);
        }
    }
    let tile_energy = |at: usize| energy[samples.tile_k[at] as usize * tiles_n + samples.tile_n[at] as usize];
    assert_eq!(tile_energy(24), 31.0, "the hottest tile comes first");
    assert_eq!(tile_energy(24 + 8), 0.0, "then the coldest");
    for i in 1..8 {
        assert!(tile_energy(24 + i) <= tile_energy(24 + i - 1), "hottest first");
        assert!(tile_energy(24 + 8 + i) >= tile_energy(24 + 8 + i - 1), "coldest first");
    }
}

#[test]
fn equal_energies_are_taken_in_tile_order() {
    let samples = sample_tiles(8, 8, &[1.0; 64]);
    let at = 8 * 3;
    // the coldest are the first tiles, the hottest the last ones, each tie broken by index
    assert_eq!((samples.tile_k[at], samples.tile_n[at]), (7, 7));
    let low = at + 8;
    assert_eq!((samples.tile_k[low], samples.tile_n[low]), (0, 0));
    assert_eq!((samples.tile_k[low + 1], samples.tile_n[low + 1]), (0, 1));
}

#[test]
fn a_tiny_grid_cannot_sample_more_extremes_than_half_its_tiles() {
    // 8 x 8 weights is four tiles: the extremes are capped at (4 + 1) / 2
    assert_eq!(sample_count(2, 2), 2 * 3 + 2 * 2);
}

#[test]
fn a_tie_between_candidates_takes_the_first() {
    assert_eq!(smallest(&[3.0, 1.0, 1.0, 2.0]), 1);
}

#[test]
fn the_parabola_moves_the_scale_toward_the_lower_neighbour_and_never_past_half_a_step() {
    let fine = fine_scales(1.0);
    assert!((fine[2] - 1.0).abs() < 1e-12 && (fine[0] - 0.85).abs() < 1e-12);
    // a symmetric dip stays put
    assert_eq!(refined_scale(&fine, &[4.0, 1.0, 0.0, 1.0, 4.0]), 1.0);
    // a lower right neighbour moves it up
    let up = refined_scale(&fine, &[4.0, 3.0, 0.0, 0.5, 4.0]);
    assert!(up > 1.0 && up <= (1.0 + 0.5 * FINE_STEP) as f32 + 1e-6, "{up}");
    // the best at an end is not refined
    assert_eq!(refined_scale(&fine, &[0.0, 1.0, 2.0, 3.0, 4.0]), fine[0] as f32);
    // a flat parabola is not refined and the result is never below a hundredth
    assert_eq!(refined_scale(&fine_scales(0.0), &[2.0, 2.0, 1.0, 2.0, 2.0]), 0.01);
}
