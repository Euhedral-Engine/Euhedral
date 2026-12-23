use std::collections::BTreeMap;

use super::*;
use crate::mixed::synthetic::{FAMILIES, OPTIONS, Synthetic, measurement};

fn data(world: &Synthetic, count: usize, seed: i64) -> Vec<Measured> {
    let mut random = Random::new(seed);
    (0..count)
        .map(|_| {
            let allocation = world.random(&mut random, &OPTIONS).unwrap();
            world.measured(allocation, 1).unwrap()
        })
        .collect()
}

fn uniform(world: &Synthetic, option: QuantOption) -> Allocation {
    Allocation::new(world.objects.iter().map(|name| (name.clone(), option)).collect())
}

#[test]
fn the_law_of_synthetic_data_is_recovered() {
    let world = Synthetic::new(16, 4, 1.2, 3.0, 7);
    let model = FidelityModel::fit(&data(&world, 400, 1), 1e-9, &world.priors, 4).unwrap();
    // Noise-free data lands on the grid point of the true bend.
    assert_eq!(model.gamma(), 1.2);
    let mut random = Random::new(99);
    for i in 0..40 {
        let allocation = world.random(&mut random, &OPTIONS).unwrap();
        let truth = world.truth(&allocation).unwrap();
        let predicted = model.predict(&allocation).unwrap();
        assert!(
            (predicted - truth).abs() <= 1e-4 * truth,
            "prediction {i}: {predicted} for {truth}"
        );
    }
}

#[test]
fn the_weights_of_a_purely_linear_law_are_recovered() {
    let world = Synthetic::new(16, 4, 1.0, 1.0, 11);
    let model = FidelityModel::fit(&data(&world, 400, 2), 1e-9, &world.priors, 4).unwrap();
    assert_eq!(model.gamma(), 1.0);
    for (family, name) in FAMILIES.iter().enumerate() {
        let at = model.families().iter().position(|known| known == name).unwrap();
        for (band, &truth) in world.weight[family].iter().enumerate().take(4) {
            let estimated = model.effective_weight(at, band);
            assert!(
                (estimated - truth).abs() <= 1e-3 * truth,
                "{family}/{band}: {estimated} for {truth}"
            );
        }
    }
}

fn soft(objects: usize, options: usize, seed: i64) -> Vec<Vec<f64>> {
    let mut random = Random::new(seed);
    (0..objects)
        .map(|_| {
            let row: Vec<f64> = (0..options).map(|_| 0.1 + random.next_double()).collect();
            let sum: f64 = row.iter().sum();
            row.iter().map(|value| value / sum).collect()
        })
        .collect()
}

#[test]
fn the_soft_gradient_matches_finite_differences() {
    let world = Synthetic::new(8, 4, 1.3, 2.0, 5);
    // A perturbed prior gives the pair and adjacent-band weights values, so every term is differentiated.
    let model = FidelityModel::fit_perturbed(&data(&world, 120, 3), 1e-3, &world.priors, 4, 11, 0.5).unwrap();
    let mut p = soft(world.objects.len(), model.options().len(), 4);
    let gradient = model.gradient(&p).unwrap();
    let step = 1e-6;
    for i in (0..p.len()).step_by(3) {
        for k in 0..model.options().len() {
            let kept = p[i][k];
            p[i][k] = kept + step;
            let up = model.predict_soft(&p).unwrap();
            p[i][k] = kept - step;
            let down = model.predict_soft(&p).unwrap();
            p[i][k] = kept;
            let numeric = (up - down) / (2.0 * step);
            let allowed = 1e-6 * numeric.abs().max(1.0) + 1e-9;
            assert!(
                (numeric - gradient[i][k]).abs() <= allowed,
                "{i}/{k}: {numeric} against {}",
                gradient[i][k]
            );
        }
    }
}

#[test]
fn a_hard_allocation_is_the_soft_one_of_its_indicators() {
    let world = Synthetic::new(8, 4, 1.1, 2.0, 5);
    let model = FidelityModel::fit(&data(&world, 100, 3), 1e-3, &world.priors, 4).unwrap();
    let allocation = world.random(&mut Random::new(8), &OPTIONS).unwrap();
    let mut p = vec![vec![0.0; model.options().len()]; model.objects().len()];
    for (row, object) in p.iter_mut().zip(model.objects()) {
        let option = allocation.choices()[object];
        row[model.options().iter().position(|known| *known == option).unwrap()] = 1.0;
    }
    let hard = model.predict(&allocation).unwrap();
    assert!((hard - model.predict_soft(&p).unwrap()).abs() <= 1e-12);
}

#[test]
fn predictions_grow_with_the_prior_errors() {
    let world = Synthetic::new(8, 4, 1.1, 2.0, 5);
    let model = FidelityModel::fit(&data(&world, 150, 3), 1e-3, &world.priors, 4).unwrap();
    let best = model.predict(&uniform(&world, QuantOption::Trellis4_0)).unwrap();
    let worst = model.predict(&uniform(&world, QuantOption::Trellis2_5)).unwrap();
    assert!(best < worst);
}

#[test]
fn few_noisy_measurements_never_give_an_allocation_a_near_zero_prediction() {
    // An unconstrained fit gives some allocations a non-positive linear part (a predicted KL of nothing, with no
    // gradient), which an optimizer would then seek out.
    let world = Synthetic::new(16, 4, 1.0, 1.0, 13);
    let mut random = Random::new(5);
    let measured: Vec<Measured> = (0..12)
        .map(|_| {
            let allocation = world.random(&mut random, &OPTIONS).unwrap();
            let noisy = world.truth(&allocation).unwrap() * (0.5 * random.next_gaussian()).exp();
            measurement(allocation, noisy, 1, "noisy")
        })
        .collect();
    let model = FidelityModel::fit(&measured, 1e-6, &world.priors, 4).unwrap();
    for family in 0..FAMILIES.len() {
        for band in 0..4 {
            assert!(model.weight(family, band) >= 0.0, "weight {family}/{band}");
        }
    }
    let least = measured.iter().map(|m| m.kl).fold(f64::INFINITY, f64::min);
    let mut other = Random::new(17);
    for i in 0..200 {
        let predicted = model.predict(&world.random(&mut other, &OPTIONS).unwrap()).unwrap();
        assert!(predicted > 1e-3 * least, "prediction {i} = {predicted}");
    }
}

#[test]
fn without_measurements_every_object_weighs_the_same() {
    let world = Synthetic::new(4, 2, 1.1, 2.0, 5);
    let model = FidelityModel::fit(&[], 1e-3, &world.priors, 2).unwrap();
    assert_eq!((model.gamma(), model.scale()), (1.0, 1.0));
    for family in 0..FAMILIES.len() {
        assert_eq!(model.weight(family, 1), 1.0);
    }
}

#[test]
fn what_the_model_cannot_take_is_refused_with_the_reason() {
    let world = Synthetic::new(4, 2, 1.1, 2.0, 5);
    let measured = data(&world, 20, 1);
    let fit = |data: &[Measured], bands| FidelityModel::fit(data, 1e-3, &world.priors, bands);
    assert!(fit(&measured, 0).unwrap_err().to_string().contains("band"));
    for ridge in [f64::NAN, f64::INFINITY] {
        let refused = FidelityModel::fit(&measured, ridge, &world.priors, 2);
        assert!(refused.unwrap_err().to_string().contains("ridge"));
    }
    let mut infinite = measured.clone();
    infinite[3].kl = f64::NAN;
    assert!(fit(&infinite, 2).unwrap_err().to_string().contains("finite"));
    let mut partial = BTreeMap::new();
    partial.insert(world.objects[0].clone(), QuantOption::Nvfp4);
    let short = vec![measurement(Allocation::new(partial), 0.1, 1, "partial")];
    assert!(fit(&short, 2).unwrap_err().to_string().contains(&world.objects[1]));
    let elsewhere = Priors::parse(r#"{"objects": {"mtp/fc": {"nvfp4": 0.1}}}"#).unwrap();
    let error = FidelityModel::fit(&[], 1e-3, &elsewhere, 2).unwrap_err();
    assert!(error.to_string().contains("mtp/fc"));
    let model = fit(&measured, 2).unwrap();
    assert!(model.predict_soft(&[vec![1.0]]).is_err());
    assert!(model.gradient(&[]).is_err());
    let two_options: Vec<QuantOption> = world.priors.options().into_iter().take(2).collect();
    let narrow = world.priors.restrict(&world.objects, &two_options).unwrap();
    let narrowed = FidelityModel::fit(&[], 1e-3, &narrow, 2).unwrap();
    let outside = uniform(&world, QuantOption::Trellis4_0);
    assert!(
        narrowed
            .predict(&outside)
            .unwrap_err()
            .to_string()
            .contains("trellis-4.0")
    );
}
