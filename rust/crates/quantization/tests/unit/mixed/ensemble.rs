use std::collections::BTreeMap;

use super::*;
use crate::mixed::option::QuantOption;
use crate::mixed::synthetic::{OPTIONS, Synthetic};

/// Allocations that vary only in the first half of the layers (`varied`) or only in the rest; the other half stays
/// on NVFP4.
fn front(world: &Synthetic, random: &mut Random, varied: bool) -> Allocation {
    let mut choices = BTreeMap::new();
    for object in &world.objects {
        let layer: usize = object.split('/').nth(2).unwrap().parse().unwrap();
        let first = layer < world.layers / 2;
        let option = if first == varied {
            OPTIONS[random.next_int_bounded(OPTIONS.len() as i32).unwrap() as usize]
        } else {
            QuantOption::Nvfp4
        };
        choices.insert(object.clone(), option);
    }
    Allocation::new(choices)
}

fn measured(world: &Synthetic, count: usize, seed: i64, front_only: bool) -> Vec<Measured> {
    let mut random = Random::new(seed);
    (0..count)
        .map(|_| {
            let allocation = if front_only {
                front(world, &mut random, true)
            } else {
                world.random(&mut random, &OPTIONS).unwrap()
            };
            world.measured(allocation, 1).unwrap()
        })
        .collect()
}

#[test]
fn the_spread_is_larger_off_the_training_distribution() {
    let world = Synthetic::new(16, 4, 1.2, 3.0, 3);
    let mut random = Random::new(1);
    let data: Vec<Measured> = (0..80)
        .map(|_| world.measured(front(&world, &mut random, true), 1).unwrap())
        .collect();
    let ensemble = Ensemble::fit_banded(&data, 8, 42, 1e-3, &world.priors, 4).unwrap();
    let (mut inside, mut outside) = (0.0, 0.0);
    for _ in 0..30 {
        inside += ensemble.spread(&front(&world, &mut random, true)).unwrap();
        outside += ensemble.spread(&front(&world, &mut random, false)).unwrap();
    }
    assert!(outside > 1.5 * inside, "inside {inside} outside {outside}");
}

#[test]
fn the_mean_tracks_the_truth_and_the_held_out_error_is_small() {
    let world = Synthetic::new(16, 4, 1.2, 3.0, 3);
    let data = measured(&world, 300, 2, false);
    let unseen = measured(&world, 30, 12, false);
    let ensemble = Ensemble::fit_banded(&data, 6, 7, 1e-6, &world.priors, 4).unwrap();
    let held_out = ensemble.held_out_error(&unseen).unwrap();
    assert!(held_out < 0.05, "held-out {held_out}");
    assert_eq!(ensemble.held_out_error(&[]).unwrap(), 0.0);
}

#[test]
fn the_same_seed_gives_the_same_ensemble_and_another_a_different_one() {
    let world = Synthetic::new(8, 4, 1.2, 3.0, 3);
    let data = measured(&world, 60, 2, false);
    let probe = world.random(&mut Random::new(9), &OPTIONS).unwrap();
    let mean = |seed| {
        Ensemble::fit_banded(&data, 4, seed, 1e-3, &world.priors, 4)
            .unwrap()
            .mean(&probe)
            .unwrap()
    };
    assert_eq!(mean(5), mean(5));
    assert_ne!(mean(5), mean(6));
}

#[test]
fn members_fitted_in_any_order_give_the_sequential_ensemble() {
    let world = Synthetic::new(8, 4, 1.2, 3.0, 3);
    let data = measured(&world, 60, 3, false);
    let sequential = Ensemble::fit_banded(&data, 5, 11, 1e-3, &world.priors, 4).unwrap();
    let fits = Ensemble::member_fits(data.len(), 5, 11).unwrap();
    // The members finish in the reverse of the order they were drawn in.
    let mut done: Vec<(usize, FidelityModel)> = fits
        .iter()
        .enumerate()
        .rev()
        .map(|(at, fit)| (at, fit.fit(&data, 1e-3, &world.priors, 4).unwrap()))
        .collect();
    done.sort_by_key(|(at, _)| *at);
    let by_members = Ensemble::from_members(done.into_iter().map(|(_, model)| model).collect()).unwrap();
    assert_eq!(sequential.members().len(), by_members.members().len());
    for probe in 0..10 {
        let allocation = world.random(&mut Random::new(probe), &OPTIONS).unwrap();
        assert_eq!(
            sequential.mean(&allocation).unwrap(),
            by_members.mean(&allocation).unwrap()
        );
        assert_eq!(
            sequential.spread(&allocation).unwrap(),
            by_members.spread(&allocation).unwrap()
        );
    }
}

#[test]
fn the_mean_soft_gradient_is_the_mean_of_the_members_and_a_member_is_required() {
    let world = Synthetic::new(4, 2, 1.2, 3.0, 3);
    let data = measured(&world, 30, 3, false);
    let ensemble = Ensemble::fit_banded(&data, 3, 1, 1e-3, &world.priors, 2).unwrap();
    let (objects, options) = (ensemble.layout().objects().len(), ensemble.layout().options().len());
    let p = vec![vec![1.0 / options as f64; options]; objects];
    let gradient = ensemble.gradient(&p).unwrap();
    let first = ensemble.members()[0].gradient(&p).unwrap();
    let mut mean = 0.0;
    for member in ensemble.members() {
        mean += member.gradient(&p).unwrap()[2][1] / 3.0;
    }
    let single = first[2][1];
    assert!((gradient[2][1] - mean).abs() <= 1e-15 * mean.abs().max(1.0));
    assert_ne!(gradient[2][1], single);
    assert!(Ensemble::member_fits(10, 0, 1).is_err());
    // A member fitted to other data than it was drawn for, and a held-out KL that is not a number.
    let fits = Ensemble::member_fits(data.len(), 2, 1).unwrap();
    assert!(fits[0].fit(&data[1..], 1e-3, &world.priors, 2).is_err());
    let mut unseen = measured(&world, 3, 5, false);
    unseen[1].kl = f64::NAN;
    assert!(ensemble.held_out_error(&unseen).is_err());
    assert!(Ensemble::from_members(Vec::new()).is_err());
}
